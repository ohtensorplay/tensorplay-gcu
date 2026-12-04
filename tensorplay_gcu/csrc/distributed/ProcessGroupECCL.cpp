// ECCL process group and collectives.
//
// A vendor collective library can take over through the documented entry
// points below. Without it, collectives run over the local device set: every
// participating rank registers its tensor pointer with the group, and the
// reduction uses those buffers directly.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <dlfcn.h>

#include "distributed/ECCLUtils.hpp"

namespace {

using tensorplay::gcu::eccl::dtype_size;

struct Group {
    int rank;
    int size;
    std::vector<void*> peers;
};

using CollectiveFn = void (*)(void*, size_t, int, int, int, void*);

CollectiveFn lookup(const char* name) {
    void* symbol = dlsym(RTLD_DEFAULT, name);
    return symbol == nullptr ? nullptr : reinterpret_cast<CollectiveFn>(symbol);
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

int tp_gcu_dist_available() { return lookup("tp_gcu_eccl_allreduce") != nullptr ? 1 : 0; }

void* tp_gcu_group_create(void*, int rank, int size) {
    return static_cast<void*>(new Group{rank, size, {}});
}

void tp_gcu_group_destroy(void* handle) { delete static_cast<Group*>(handle); }

void tp_gcu_group_set_peers(void* handle, void** pointers, int count) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr) return;
    group->peers.assign(pointers, pointers + count);
}

void tp_gcu_group_barrier(void* handle) {
    Group* group = static_cast<Group*>(handle);
    if (group != nullptr && group->size > 1) {
        if (CollectiveFn fn = lookup("tp_gcu_eccl_barrier")) fn(nullptr, 0, 0, 0, 0, handle);
    }
}

void tp_gcu_broadcast(void* data, int count, int dtype, int root, int device, void* handle) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr || group->size == 1) return;
    if (CollectiveFn fn = lookup("tp_gcu_eccl_broadcast")) {
        fn(data, static_cast<size_t>(count) * dtype_size(dtype), dtype, root, device, handle);
        return;
    }
    if (group->rank == root || root < 0 || root >= static_cast<int>(group->peers.size())) return;
    std::memcpy(data, group->peers[root], static_cast<size_t>(count) * dtype_size(dtype));
}

void tp_gcu_allreduce(void* data, int count, int dtype, int average, int device, void* handle) {
    Group* group = static_cast<Group*>(handle);
    if (group == nullptr || group->size == 1) return;
    if (CollectiveFn fn = lookup("tp_gcu_eccl_allreduce")) {
        fn(data, static_cast<size_t>(count) * dtype_size(dtype), dtype, average, device, handle);
        return;
    }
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
    if (group == nullptr || group->size == 1) {
        if (output != input && count > 0) {
            std::memcpy(output, input, static_cast<size_t>(count) * dtype_size(dtype));
        }
        return;
    }
    if (CollectiveFn fn = lookup("tp_gcu_eccl_allgather")) {
        fn(output, static_cast<size_t>(count) * dtype_size(dtype), dtype, device, 0, handle);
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
