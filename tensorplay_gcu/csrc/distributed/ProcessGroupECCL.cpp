// ECCL process group and collectives.
//
// The vendor communication library is loaded at run time. A group created from
// a bootstrap id uses its communicator; a group without one keeps the local
// transport, where every participating rank registers its tensor pointer and
// the reduction reads those buffers directly.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <dlfcn.h>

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
using ErrorStringFn = const char* (*)(int);

struct Api {
    void* handle = nullptr;
    GetUniqueIdFn get_unique_id = nullptr;
    CommInitRankFn comm_init_rank = nullptr;
    CommDestroyFn comm_destroy = nullptr;
    AllReduceFn all_reduce = nullptr;
    BroadcastFn broadcast = nullptr;
    AllGatherFn all_gather = nullptr;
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

// Run a collective on the device that owns the communicator, then wait for it
// so the caller observes completed results when the call returns.
template <typename Launch>
void run(int device, Launch&& launch) {
    const int previous = gcu_sdk::current_device();
    if (device >= 0) gcu_sdk::set_device(device);
    launch();
    gcu_sdk::synchronize(device);
    if (device >= 0) gcu_sdk::set_device(previous);
}

} // namespace vendor

// ---- group state ------------------------------------------------------------

struct Group {
    int rank;
    int size;
    std::vector<void*> peers;
    vendor::Comm comm = nullptr;
};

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
        case 1: case 5: {
            int64_t a, b;
            std::memcpy(&a, dst, sizeof(a));
            std::memcpy(&b, src, sizeof(b));
            a += b;
            std::memcpy(dst, &a, sizeof(a));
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
        default:
            for (size_t i = 0; i < bytes; ++i) dst[i] = static_cast<uint8_t>(dst[i] + src[i]);
    }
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
    return static_cast<void*>(new Group{rank, size, {}, nullptr});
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
    return static_cast<void*>(new Group{rank, size, {}, comm});
}

void tp_gcu_group_destroy(void* handle) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr) return;
    if (group->comm != nullptr) vendor::api().comm_destroy(group->comm);
    delete group;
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
        const int device = gcu_sdk::current_device();
        int32_t* flag = static_cast<int32_t*>(gcu_sdk::alloc(sizeof(int32_t), device));
        TP_CHECK(flag != nullptr, "gcu: out of memory for a barrier flag");
        const int32_t zero = 0;
        gcu_sdk::copy(flag, &zero, sizeof(zero), gcu_sdk::CopyKind::HostToDevice);
        vendor::run(device, [&]() {
            vendor::check_status(
                vendor::api().all_reduce(flag, flag, 1, vendor::kDtInt32,
                                         vendor::kRedSum, group->comm, nullptr),
                "barrier");
        });
        gcu_sdk::free(flag, device);
    }
}

void tp_gcu_broadcast(void* data, int count, int dtype, int root, int device, void* handle) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr) return;
    if (group->comm != nullptr) {
        vendor::run(device, [&]() {
            vendor::check_status(
                vendor::api().broadcast(data, data, static_cast<size_t>(count),
                                        vendor::data_type(dtype), root, group->comm,
                                        nullptr),
                "broadcast");
        });
        return;
    }
    if (group->size == 1) return;
    if (group->rank == root || root < 0 || root >= static_cast<int>(group->peers.size())) return;
    std::memcpy(data, group->peers[root], static_cast<size_t>(count) * dtype_size(dtype));
}

void tp_gcu_allreduce(void* data, int count, int dtype, int average, int device, void* handle) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr) return;
    if (group->comm != nullptr) {
        const int op = average != 0 ? vendor::kRedAvg : vendor::kRedSum;
        vendor::run(device, [&]() {
            vendor::check_status(
                vendor::api().all_reduce(data, data, static_cast<size_t>(count),
                                         vendor::data_type(dtype), op, group->comm,
                                         nullptr),
                "all-reduce");
        });
        return;
    }
    if (group->size == 1) return;
    if (group->peers.empty()) return;
    const size_t width = dtype_size(dtype);
    const size_t bytes = static_cast<size_t>(count) * width;
    // Snapshot every peer before writing anything: a later rank must see the
    // values the reduction started from, not buffers an earlier rank updated.
    std::vector<uint8_t> snapshot(group->peers.size() * bytes);
    for (size_t peer = 0; peer < group->peers.size(); ++peer) {
        if (group->peers[peer] != nullptr) {
            std::memcpy(snapshot.data() + peer * bytes, group->peers[peer], bytes);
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
            uint8_t* slot = reduced.data() + element * width;
            if (dtype == 0) {
                float value;
                std::memcpy(&value, slot, sizeof(value));
                value = static_cast<float>(value / divisor);
                std::memcpy(slot, &value, sizeof(value));
            } else if (dtype == 1 || dtype == 5) {
                int64_t value;
                std::memcpy(&value, slot, sizeof(value));
                value = static_cast<int64_t>(value / divisor);
                std::memcpy(slot, &value, sizeof(value));
            } else if (dtype == 4) {
                int32_t value;
                std::memcpy(&value, slot, sizeof(value));
                value = static_cast<int32_t>(value / divisor);
                std::memcpy(slot, &value, sizeof(value));
            }
        }
    }
    std::memcpy(data, reduced.data(), bytes);
}

void tp_gcu_allgather(void* output, void* input, int count, int dtype, int device, void* handle) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr) return;
    if (group->comm != nullptr) {
        vendor::run(device, [&]() {
            vendor::check_status(
                vendor::api().all_gather(input, output, static_cast<size_t>(count),
                                         vendor::data_type(dtype), group->comm,
                                         nullptr),
                "all-gather");
        });
        return;
    }
    if (group->size == 1) {
        if (output != input && count > 0) {
            std::memcpy(output, input, static_cast<size_t>(count) * dtype_size(dtype));
        }
        return;
    }
    const size_t width = dtype_size(dtype);
    const size_t chunk = static_cast<size_t>(count) * width;
    if (group->rank >= 0 && static_cast<size_t>(group->rank) < group->peers.size()) {
        group->peers[group->rank] = input;
    }
    for (size_t rank = 0; rank < group->peers.size() && rank < static_cast<size_t>(group->size); ++rank) {
        std::memcpy(static_cast<uint8_t*>(output) + rank * chunk, group->peers[rank], chunk);
    }
}

} // extern "C"
