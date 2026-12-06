// ECCL process group and collectives with dedicated non-blocking communication
// stream, compute/comm event handoff, BF16/FP16 support and point-to-point ops.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <dlfcn.h>

#include "DType.h"
#include "Exception.h"
#include "distributed/ECCLUtils.hpp"
#include "gcu/gcu_context.h"

namespace {

using tensorplay::gcu::eccl::dtype_size;

// ---- vendor communication library ------------------------------------------

namespace vendor {

using Comm = void*;

struct UniqueId {
    char internal[128];
};

// Public ABI values of the communication library.
constexpr int kSuccess = 0;
constexpr int kRedSum = 0;
constexpr int kRedAvg = 4;
constexpr int kDtInt32 = 2;
constexpr int kDtInt64 = 4;
constexpr int kDtFloat16 = 6;
constexpr int kDtFloat32 = 7;
constexpr int kDtFloat64 = 8;
constexpr int kDtBfloat16 = 9;

using GetUniqueIdFn = int (*)(UniqueId*);
using CommInitRankFn = int (*)(Comm*, int, UniqueId, int);
using CommDestroyFn = int (*)(Comm);
using AllReduceFn = int (*)(const void*, void*, size_t, int, int, Comm, void*);
using BroadcastFn = int (*)(const void*, void*, size_t, int, int, Comm, void*);
using AllGatherFn = int (*)(const void*, void*, size_t, int, Comm, void*);
using ReduceScatterFn = int (*)(const void*, void*, size_t, int, int, Comm, void*);
using SendFn = int (*)(const void*, size_t, int, int, Comm, void*);
using RecvFn = int (*)(void*, size_t, int, int, Comm, void*);
using GroupStartFn = int (*)();
using GroupEndFn = int (*)();
using ErrorStringFn = const char* (*)(int);

struct Api {
    void* handle = nullptr;
    GetUniqueIdFn get_unique_id = nullptr;
    CommInitRankFn comm_init_rank = nullptr;
    CommDestroyFn comm_destroy = nullptr;
    AllReduceFn all_reduce = nullptr;
    BroadcastFn broadcast = nullptr;
    AllGatherFn all_gather = nullptr;
    ReduceScatterFn reduce_scatter = nullptr;
    SendFn send = nullptr;
    RecvFn recv = nullptr;
    GroupStartFn group_start = nullptr;
    GroupEndFn group_end = nullptr;
    ErrorStringFn error_string = nullptr;

    bool loaded() const { return handle != nullptr; }
};

Api load() {
    Api api;
    const char* configured = std::getenv("TP_GCU_ECCL_LIB");
    void* handle = dlopen(configured != nullptr ? configured : "libeccl.so",
                          RTLD_NOW | RTLD_GLOBAL);
    if (handle == nullptr) return api;
    api.handle = handle;
    api.get_unique_id = reinterpret_cast<GetUniqueIdFn>(dlsym(handle, "ecclGetUniqueId"));
    api.comm_init_rank = reinterpret_cast<CommInitRankFn>(dlsym(handle, "ecclCommInitRank"));
    api.comm_destroy = reinterpret_cast<CommDestroyFn>(dlsym(handle, "ecclCommDestroy"));
    api.all_reduce = reinterpret_cast<AllReduceFn>(dlsym(handle, "ecclAllReduce"));
    api.broadcast = reinterpret_cast<BroadcastFn>(dlsym(handle, "ecclBroadcast"));
    api.all_gather = reinterpret_cast<AllGatherFn>(dlsym(handle, "ecclAllGather"));
    api.reduce_scatter = reinterpret_cast<ReduceScatterFn>(dlsym(handle, "ecclReduceScatter"));
    api.send = reinterpret_cast<SendFn>(dlsym(handle, "ecclSend"));
    api.recv = reinterpret_cast<RecvFn>(dlsym(handle, "ecclRecv"));
    api.group_start = reinterpret_cast<GroupStartFn>(dlsym(handle, "ecclGroupStart"));
    api.group_end = reinterpret_cast<GroupEndFn>(dlsym(handle, "ecclGroupEnd"));
    api.error_string = reinterpret_cast<ErrorStringFn>(dlsym(handle, "ecclGetErrorString"));
    if (api.get_unique_id == nullptr || api.comm_init_rank == nullptr ||
        api.comm_destroy == nullptr || api.all_reduce == nullptr ||
        api.broadcast == nullptr || api.all_gather == nullptr) {
        dlclose(handle);
        return Api{};
    }
    return api;
}

Api& api() {
    static Api instance = load();
    return instance;
}

int data_type(int code) {
    switch (code) {
        case 1: return kDtFloat64;
        case 2: return kDtFloat16;
        case 3: return kDtBfloat16;
        case 4: return kDtInt32;
        case 5: return kDtInt64;
        default: return kDtFloat32;
    }
}

void check_status(int status, const char* what) {
    if (status == kSuccess) return;
    const Api& library = api();
    const char* message = library.error_string != nullptr
                              ? library.error_string(status)
                              : "unknown error";
    TP_THROW(RuntimeError, "gcu: ", what, " failed: ", message);
}

} // namespace vendor

// ---- group state ------------------------------------------------------------

struct Group {
    int rank = 0;
    int size = 1;
    int device = 0;
    std::vector<void*> peers;
    vendor::Comm comm = nullptr;
    gcu_sdk::Stream comm_stream = nullptr;
    gcu_sdk::Event launch_event = nullptr;
    gcu_sdk::Event done_event = nullptr;
};

Group* make_group(int rank, int size, int device, vendor::Comm comm) {
    auto* g = new Group();
    g->rank = rank;
    g->size = size;
    g->device = device >= 0 ? device : gcu_sdk::current_device();
    g->comm = comm;
    g->comm_stream = gcu_sdk::create_stream(g->device, 0);
    g->launch_event = gcu_sdk::create_event(g->device, /*enable_timing=*/false);
    g->done_event = gcu_sdk::create_event(g->device, /*enable_timing=*/false);
    return g;
}

// Hand off work from the caller's active compute stream to the group's
// dedicated non-blocking communication stream via events. When async_op is
// false, the compute stream waits for done_event on-device without stalling
// the host CPU.
template <typename Launch>
void run_on_comm_stream(Group* group, int device, bool async_op, Launch&& launch) {
    const int dev = device >= 0 ? device : group->device;
    const int previous = gcu_sdk::current_device();
    if (dev >= 0 && dev != previous) gcu_sdk::set_device(dev);

    gcu_sdk::Stream compute_stream = gcu_sdk::current_stream(dev);
    gcu_sdk::Stream comm_stream = group->comm_stream;

    if (group->launch_event != nullptr) {
        gcu_sdk::record_event_on_stream(group->launch_event, compute_stream, dev);
        gcu_sdk::stream_wait_event(comm_stream, group->launch_event, dev);
    }

    launch(static_cast<void*>(comm_stream));

    if (group->done_event != nullptr) {
        gcu_sdk::record_event_on_stream(group->done_event, comm_stream, dev);
        if (!async_op) {
            gcu_sdk::stream_wait_event(compute_stream, group->done_event, dev);
        }
    } else if (!async_op) {
        gcu_sdk::sync_stream(comm_stream, dev);
    }

    if (dev >= 0 && dev != previous) gcu_sdk::set_device(previous);
}

void reduce_one(uint8_t* dst, const uint8_t* src, size_t bytes, int code) {
    switch (code) {
        case 0: {
            float a, b;
            std::memcpy(&a, dst, sizeof(a));
            std::memcpy(&b, src, sizeof(b));
            a += b;
            std::memcpy(dst, &a, sizeof(a));
            break;
        }
        case 1: {
            double a, b;
            std::memcpy(&a, dst, sizeof(a));
            std::memcpy(&b, src, sizeof(b));
            a += b;
            std::memcpy(dst, &a, sizeof(a));
            break;
        }
        case 2: {
            tensorplay::Half a, b;
            std::memcpy(&a, dst, sizeof(a));
            std::memcpy(&b, src, sizeof(b));
            tensorplay::Half sum(static_cast<float>(a) + static_cast<float>(b));
            std::memcpy(dst, &sum, sizeof(sum));
            break;
        }
        case 3: {
            tensorplay::BFloat16 a, b;
            std::memcpy(&a, dst, sizeof(a));
            std::memcpy(&b, src, sizeof(b));
            tensorplay::BFloat16 sum(static_cast<float>(a) + static_cast<float>(b));
            std::memcpy(dst, &sum, sizeof(sum));
            break;
        }
        case 4: {
            int32_t a, b;
            std::memcpy(&a, dst, sizeof(a));
            std::memcpy(&b, src, sizeof(b));
            a += b;
            std::memcpy(dst, &a, sizeof(a));
            break;
        }
        case 5: {
            int64_t a, b;
            std::memcpy(&a, dst, sizeof(a));
            std::memcpy(&b, src, sizeof(b));
            a += b;
            std::memcpy(dst, &a, sizeof(a));
            break;
        }
        default:
            for (size_t i = 0; i < bytes; ++i) dst[i] = static_cast<uint8_t>(dst[i] + src[i]);
    }
}

void divide_one(uint8_t* slot, double divisor, int code) {
    switch (code) {
        case 0: {
            float v;
            std::memcpy(&v, slot, sizeof(v));
            v = static_cast<float>(v / divisor);
            std::memcpy(slot, &v, sizeof(v));
            break;
        }
        case 1: {
            double v;
            std::memcpy(&v, slot, sizeof(v));
            v /= divisor;
            std::memcpy(slot, &v, sizeof(v));
            break;
        }
        case 2: {
            tensorplay::Half v;
            std::memcpy(&v, slot, sizeof(v));
            tensorplay::Half out(static_cast<float>(static_cast<float>(v) / divisor));
            std::memcpy(slot, &out, sizeof(out));
            break;
        }
        case 3: {
            tensorplay::BFloat16 v;
            std::memcpy(&v, slot, sizeof(v));
            tensorplay::BFloat16 out(static_cast<float>(static_cast<float>(v) / divisor));
            std::memcpy(slot, &out, sizeof(out));
            break;
        }
        case 4: {
            int32_t v;
            std::memcpy(&v, slot, sizeof(v));
            v = static_cast<int32_t>(v / divisor);
            std::memcpy(slot, &v, sizeof(v));
            break;
        }
        case 5: {
            int64_t v;
            std::memcpy(&v, slot, sizeof(v));
            v = static_cast<int64_t>(v / divisor);
            std::memcpy(slot, &v, sizeof(v));
            break;
        }
        default:
            break;
    }
}

void local_allreduce(Group* group, void* data, int count, int dtype, int average) {
    if (group->size == 1 || group->peers.empty() || count <= 0) return;
    const size_t width = dtype_size(dtype);
    const size_t bytes = static_cast<size_t>(count) * width;
    std::vector<uint8_t> snapshot(group->peers.size() * bytes);
    for (size_t peer = 0; peer < group->peers.size(); ++peer) {
        if (group->peers[peer] != nullptr) {
            gcu_sdk::copy(snapshot.data() + peer * bytes, group->peers[peer], bytes,
                          gcu_sdk::CopyKind::DeviceToHost);
        }
    }
    std::vector<uint8_t> reduced(bytes);
    std::memcpy(reduced.data(), snapshot.data(), bytes);
    for (size_t peer = 1; peer < group->peers.size(); ++peer) {
        for (size_t element = 0; element < static_cast<size_t>(count); ++element) {
            reduce_one(reduced.data() + element * width,
                       snapshot.data() + peer * bytes + element * width, width, dtype);
        }
    }
    if (average != 0) {
        const double divisor = static_cast<double>(group->peers.size());
        for (size_t element = 0; element < static_cast<size_t>(count); ++element) {
            divide_one(reduced.data() + element * width, divisor, dtype);
        }
    }
    gcu_sdk::copy(data, reduced.data(), bytes, gcu_sdk::CopyKind::HostToDevice);
}

} // namespace

extern "C" {

int tp_gcu_dist_available() { return vendor::api().loaded() ? 1 : 0; }

int tp_gcu_eccl_unique_id(unsigned char* out, int length) {
    const vendor::Api& library = vendor::api();
    if (!library.loaded() || out == nullptr ||
        length < static_cast<int>(sizeof(vendor::UniqueId))) {
        return 0;
    }
    vendor::UniqueId id{};
    if (library.get_unique_id(&id) != vendor::kSuccess) return 0;
    std::memcpy(out, &id, sizeof(id));
    return 1;
}

void* tp_gcu_group_create(void*, int rank, int size) {
    return static_cast<void*>(make_group(rank, size, gcu_sdk::current_device(), nullptr));
}

// Bootstrap a communicator from an id produced by tp_gcu_eccl_unique_id.
void* tp_gcu_group_create_eccl(const unsigned char* unique_id, int rank, int size,
                               int device) {
    const vendor::Api& library = vendor::api();
    if (!library.loaded() || unique_id == nullptr || size <= 0 || rank < 0 ||
        rank >= size) {
        return nullptr;
    }
    vendor::UniqueId id{};
    std::memcpy(&id, unique_id, sizeof(id));
    gcu_sdk::initialize();
    const int previous = gcu_sdk::current_device();
    if (device < 0) device = previous;
    gcu_sdk::set_device(device);
    vendor::Comm comm = nullptr;
    const int status = library.comm_init_rank(&comm, size, id, rank);
    gcu_sdk::set_device(previous);
    if (status != vendor::kSuccess || comm == nullptr) return nullptr;
    return static_cast<void*>(make_group(rank, size, device, comm));
}

void tp_gcu_group_destroy(void* handle) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr) return;
    if (group->comm_stream != nullptr) {
        gcu_sdk::sync_stream(group->comm_stream, group->device);
    }
    if (group->done_event != nullptr) gcu_sdk::destroy_event(group->done_event);
    if (group->launch_event != nullptr) gcu_sdk::destroy_event(group->launch_event);
    if (group->comm_stream != nullptr) gcu_sdk::destroy_stream(group->comm_stream, group->device);
    if (group->comm != nullptr) vendor::api().comm_destroy(group->comm);
    delete group;
}

void* tp_gcu_group_comm_stream(void* handle) {
    Group* group = static_cast<Group*>(handle);
    return group != nullptr ? static_cast<void*>(group->comm_stream) : nullptr;
}

void tp_gcu_group_wait(void* handle, int device) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr || group->done_event == nullptr) return;
    const int dev = device >= 0 ? device : group->device;
    gcu_sdk::stream_wait_event(gcu_sdk::current_stream(dev), group->done_event, dev);
}

void tp_gcu_group_synchronize(void* handle) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr) return;
    if (group->done_event != nullptr) {
        gcu_sdk::sync_event(group->done_event);
    } else if (group->comm_stream != nullptr) {
        gcu_sdk::sync_stream(group->comm_stream, group->device);
    }
}

int tp_gcu_group_query(void* handle) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr || group->done_event == nullptr) return 1;
    return gcu_sdk::query_event(group->done_event) ? 1 : 0;
}

void tp_gcu_group_set_peers(void* handle, void** pointers, int count) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr) return;
    group->peers.assign(pointers, pointers + count);
}

void tp_gcu_group_barrier(void* handle) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr) return;
    if (group->comm != nullptr) {
        const int device = group->device;
        int32_t* flag = static_cast<int32_t*>(gcu_sdk::alloc(sizeof(int32_t), device));
        TP_CHECK(flag != nullptr, "gcu: out of memory for a barrier flag");
        const int32_t zero = 0;
        gcu_sdk::copy(flag, &zero, sizeof(zero), gcu_sdk::CopyKind::HostToDevice);
        run_on_comm_stream(group, device, /*async_op=*/false, [&](void* stream) {
            vendor::check_status(
                vendor::api().all_reduce(flag, flag, 1, vendor::kDtInt32,
                                         vendor::kRedSum, group->comm, stream),
                "barrier");
        });
        gcu_sdk::sync_event(group->done_event);
        gcu_sdk::free(flag, device);
    }
}

void tp_gcu_broadcast_async(void* data, int count, int dtype, int root, int device,
                            void* handle, int async_op) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr) return;
    if (group->comm != nullptr) {
        run_on_comm_stream(group, device, async_op != 0, [&](void* stream) {
            vendor::check_status(
                vendor::api().broadcast(data, data, static_cast<size_t>(count),
                                        vendor::data_type(dtype), root, group->comm,
                                        stream),
                "broadcast");
        });
        return;
    }
    if (group->size == 1) return;
    if (group->rank == root || root < 0 || root >= static_cast<int>(group->peers.size())) return;
    gcu_sdk::copy(data, group->peers[root], static_cast<size_t>(count) * dtype_size(dtype),
                  gcu_sdk::CopyKind::DeviceToDevice);
}

void tp_gcu_broadcast(void* data, int count, int dtype, int root, int device, void* handle) {
    tp_gcu_broadcast_async(data, count, dtype, root, device, handle, 0);
}

void tp_gcu_allreduce_async(void* data, int count, int dtype, int average, int device,
                            void* handle, int async_op) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr) return;
    if (group->comm != nullptr) {
        const int op = average != 0 ? vendor::kRedAvg : vendor::kRedSum;
        run_on_comm_stream(group, device, async_op != 0, [&](void* stream) {
            vendor::check_status(
                vendor::api().all_reduce(data, data, static_cast<size_t>(count),
                                         vendor::data_type(dtype), op, group->comm,
                                         stream),
                "all-reduce");
        });
        return;
    }
    local_allreduce(group, data, count, dtype, average);
}

void tp_gcu_allreduce(void* data, int count, int dtype, int average, int device, void* handle) {
    tp_gcu_allreduce_async(data, count, dtype, average, device, handle, 0);
}

void tp_gcu_allgather_async(void* output, void* input, int count, int dtype, int device,
                            void* handle, int async_op) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr) return;
    if (group->comm != nullptr) {
        run_on_comm_stream(group, device, async_op != 0, [&](void* stream) {
            vendor::check_status(
                vendor::api().all_gather(input, output, static_cast<size_t>(count),
                                         vendor::data_type(dtype), group->comm,
                                         stream),
                "all-gather");
        });
        return;
    }
    if (group->size == 1) {
        if (output != input && count > 0) {
            gcu_sdk::copy(output, input, static_cast<size_t>(count) * dtype_size(dtype),
                          gcu_sdk::CopyKind::DeviceToDevice);
        }
        return;
    }
    const size_t width = dtype_size(dtype);
    const size_t chunk = static_cast<size_t>(count) * width;
    if (group->rank >= 0 && static_cast<size_t>(group->rank) < group->peers.size()) {
        group->peers[group->rank] = input;
    }
    for (size_t rank = 0; rank < group->peers.size() && rank < static_cast<size_t>(group->size); ++rank) {
        gcu_sdk::copy(static_cast<uint8_t*>(output) + rank * chunk, group->peers[rank], chunk,
                      gcu_sdk::CopyKind::DeviceToDevice);
    }
}

void tp_gcu_allgather(void* output, void* input, int count, int dtype, int device, void* handle) {
    tp_gcu_allgather_async(output, input, count, dtype, device, handle, 0);
}

void tp_gcu_reduce_scatter(void* output, void* input, int recv_count, int dtype,
                           int average, int device, void* handle, int async_op) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr) return;
    if (group->comm != nullptr && vendor::api().reduce_scatter != nullptr) {
        const int op = average != 0 ? vendor::kRedAvg : vendor::kRedSum;
        run_on_comm_stream(group, device, async_op != 0, [&](void* stream) {
            vendor::check_status(
                vendor::api().reduce_scatter(input, output, static_cast<size_t>(recv_count),
                                             vendor::data_type(dtype), op, group->comm,
                                             stream),
                "reduce-scatter");
        });
        return;
    }
    const size_t width = dtype_size(dtype);
    const size_t chunk = static_cast<size_t>(recv_count) * width;
    if (group->size == 1) {
        if (output != input && recv_count > 0) {
            gcu_sdk::copy(output, input, chunk, gcu_sdk::CopyKind::DeviceToDevice);
        }
        return;
    }
    if (group->peers.empty() || recv_count <= 0) return;
    const size_t offset = static_cast<size_t>(group->rank) * chunk;
    std::vector<uint8_t> reduced(chunk);
    std::vector<uint8_t> peer_buf(chunk);
    gcu_sdk::copy(reduced.data(), static_cast<const uint8_t*>(group->peers[0]) + offset, chunk,
                  gcu_sdk::CopyKind::DeviceToHost);
    for (size_t peer = 1; peer < group->peers.size(); ++peer) {
        gcu_sdk::copy(peer_buf.data(), static_cast<const uint8_t*>(group->peers[peer]) + offset,
                      chunk, gcu_sdk::CopyKind::DeviceToHost);
        for (size_t e = 0; e < static_cast<size_t>(recv_count); ++e) {
            reduce_one(reduced.data() + e * width, peer_buf.data() + e * width, width, dtype);
        }
    }
    if (average != 0) {
        const double divisor = static_cast<double>(group->peers.size());
        for (size_t e = 0; e < static_cast<size_t>(recv_count); ++e) {
            divide_one(reduced.data() + e * width, divisor, dtype);
        }
    }
    gcu_sdk::copy(output, reduced.data(), chunk, gcu_sdk::CopyKind::HostToDevice);
}

void tp_gcu_send(void* data, int count, int dtype, int peer, int device,
                 void* handle, int async_op) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr) return;
    if (group->comm != nullptr && vendor::api().send != nullptr) {
        run_on_comm_stream(group, device, async_op != 0, [&](void* stream) {
            vendor::check_status(
                vendor::api().send(data, static_cast<size_t>(count),
                                   vendor::data_type(dtype), peer, group->comm, stream),
                "send");
        });
    }
}

void tp_gcu_recv(void* data, int count, int dtype, int peer, int device,
                 void* handle, int async_op) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr) return;
    if (group->comm != nullptr && vendor::api().recv != nullptr) {
        run_on_comm_stream(group, device, async_op != 0, [&](void* stream) {
            vendor::check_status(
                vendor::api().recv(data, static_cast<size_t>(count),
                                   vendor::data_type(dtype), peer, group->comm, stream),
                "recv");
        });
        return;
    }
    if (peer >= 0 && static_cast<size_t>(peer) < group->peers.size() &&
        group->peers[peer] != nullptr && count > 0) {
        gcu_sdk::copy(data, group->peers[peer], static_cast<size_t>(count) * dtype_size(dtype),
                      gcu_sdk::CopyKind::DeviceToDevice);
    }
}

void tp_gcu_group_start() {
    if (vendor::api().group_start != nullptr) {
        vendor::check_status(vendor::api().group_start(), "group-start");
    }
}

void tp_gcu_group_end() {
    if (vendor::api().group_end != nullptr) {
        vendor::check_status(vendor::api().group_end(), "group-end");
    }
}

} // extern "C"
