// C entry points called from the Python package through ctypes.

#include <cstdint>
#include <cstring>
#include <string>

#include "ops/aot_ops/gcu_ops.h"
#include "ops/op_statistics.h"
#include "ops/register_fallback_ops.h"
#include "gcu/gcu_caching_allocator.h"
#include "gcu/gcu_caching_host_allocator.h"
#include "gcu/gcu_functions.h"
#include "gcu/gcu_context.h"
#include "gcu/gcu_rng.h"

extern "C" {

int tp_gcu_init() {
    gcu_sdk::initialize();
    return tensorplay::gcu::registerGCUFallbacks();
}

int tp_gcu_is_available() { return tensorplay::gcu::device_count() > 0; }

int tp_gcu_device_count() { return tensorplay::gcu::device_count(); }

int tp_gcu_current_device() { return tensorplay::gcu::current_device(); }

void tp_gcu_set_device(int index) { tensorplay::gcu::set_device(index); }

void tp_gcu_synchronize(int index) { tensorplay::gcu::synchronize(index); }

int tp_gcu_can_access_peer(int first, int second) {
    return gcu_sdk::can_access_peer(first, second) ? 1 : 0;
}

void tp_gcu_enable_peer_access(int first, int second) {
    gcu_sdk::enable_peer_access(first, second);
}

const char* tp_gcu_last_error() { return gcu_sdk::error_string(); }

// Device name into `name`; then total memory, major, minor, multiprocessor
// count, max threads per multiprocessor and sip count into `out`.
int tp_gcu_device_properties(int index, char* name, int name_len, int64_t* out) {
    gcu_sdk::initialize();
    gcu_sdk::DeviceProperties props{};
    if (!gcu_sdk::device_properties(index, props)) return 0;
    if (name != nullptr && name_len > 0) {
        std::strncpy(name, props.name, static_cast<size_t>(name_len) - 1);
        name[name_len - 1] = '\0';
    }
    if (out != nullptr) {
        out[0] = props.total_memory;
        out[1] = props.major;
        out[2] = props.minor;
        out[3] = props.multi_processor_count;
        out[4] = props.max_threads_per_multi_processor;
        out[5] = props.sip_count;
    }
    return 1;
}

// allocated, reserved, peak allocated, peak reserved (bytes).
void tp_gcu_memory_stats(int index, int64_t* out) {
    const tensorplay::gcu::MemoryStats stats =
        tensorplay::gcu::CachingAllocator::instance().stats(index);
    out[0] = stats.allocated;
    out[1] = stats.reserved;
    out[2] = stats.peak_allocated;
    out[3] = stats.peak_reserved;
}

void tp_gcu_reset_peak_memory_stats(int index) {
    tensorplay::gcu::CachingAllocator::instance().reset_peak_stats(index);
}

void tp_gcu_empty_cache() {
    tensorplay::gcu::CachingAllocator::instance().empty_cache();
    tensorplay::gcu::CachingHostAllocator::instance().empty_cache();
}

int64_t tp_gcu_op_count() { return tensorplay::gcu::gcuOpCount(); }

const char* tp_gcu_op_dump() {
    static std::string summary;
    summary = tensorplay::gcu::gcuOpDump();
    return summary.c_str();
}

// ---- generator state --------------------------------------------------------

void tp_gcu_manual_seed(int index, uint64_t seed) {
    tensorplay::gcu::device_rng(index).manual_seed(seed);
}

void tp_gcu_seed(int index) { tensorplay::gcu::device_rng(index).seed(); }

uint64_t tp_gcu_initial_seed(int index) {
    return tensorplay::gcu::device_rng(index).initial_seed();
}

void tp_gcu_get_rng_state(int index, uint64_t* out) {
    tensorplay::gcu::device_rng(index).get_state(out);
}

void tp_gcu_set_rng_state(int index, const uint64_t* in) {
    tensorplay::gcu::device_rng(index).set_state(in);
}

} // extern "C"
