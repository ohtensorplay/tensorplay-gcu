// Device-level questions the dispatcher asks the backend.

#include <exception>
#include <utility>

#include "gcu/gcu_caching_allocator.h"
#include "gcu/gcu_caching_host_allocator.h"
#include "gcu/gcu_context.h"
#include "gcu/gcu_functions.h"

#if __has_include("tensorplay/stable/c_api.h")
#include "tensorplay/stable/c_api.h"
#define TP_GCU_USE_STABLE_ABI 1
#else
#include "Allocator.h"
#include "PrivateUse1Hooks.h"
#define TP_GCU_USE_STABLE_ABI 0
#endif

namespace tensorplay {
namespace gcu {

#if TP_GCU_USE_STABLE_ABI

namespace {

int32_t stable_is_available(void*) { return gcu_sdk::device_count() > 0 ? 1 : 0; }
int64_t stable_device_count(void*) { return gcu::device_count(); }
int64_t stable_current_device(void*) { return gcu::current_device(); }

TP_Status stable_set_device(void*, int64_t index) {
    try {
        gcu::set_device(static_cast<int>(index));
        return TP_OK;
    } catch (const std::exception& e) {
        tp_stable_set_error(TP_ERR_RUNTIME, e.what());
        return TP_ERR_RUNTIME;
    } catch (...) {
        tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in gcu::set_device");
        return TP_ERR_UNKNOWN;
    }
}

TP_Status stable_synchronize(void*, int64_t index) {
    try {
        gcu::synchronize(index < 0 ? gcu::current_device() : static_cast<int>(index));
        return TP_OK;
    } catch (const std::exception& e) {
        tp_stable_set_error(TP_ERR_RUNTIME, e.what());
        return TP_ERR_RUNTIME;
    } catch (...) {
        tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in gcu::synchronize");
        return TP_ERR_UNKNOWN;
    }
}

TP_Status stable_copy_bytes(void*, void* destination, TP_Device destination_device,
                            const void* source, TP_Device source_device, size_t nbytes) {
    if (nbytes == 0) return TP_OK;
    try {
        const bool dst_cpu = destination_device.type == TP_DEVICE_CPU;
        const bool src_cpu = source_device.type == TP_DEVICE_CPU;
        gcu_sdk::CopyKind how = gcu_sdk::CopyKind::HostToHost;
        if (!dst_cpu && !src_cpu) {
            if (destination_device.type == source_device.type &&
                destination_device.index == source_device.index) {
                how = gcu_sdk::CopyKind::DeviceToDevice;
            } else {
                gcu_sdk::copy_peer(destination, source, nbytes,
                                   static_cast<int>(destination_device.index),
                                   static_cast<int>(source_device.index));
                return TP_OK;
            }
        } else if (!dst_cpu) {
            how = gcu_sdk::CopyKind::HostToDevice;
        } else if (!src_cpu) {
            how = gcu_sdk::CopyKind::DeviceToHost;
        }
        gcu_sdk::copy(destination, source, nbytes, how);
        return TP_OK;
    } catch (const std::exception& e) {
        tp_stable_set_error(TP_ERR_RUNTIME, e.what());
        return TP_ERR_RUNTIME;
    } catch (...) {
        tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in gcu::copy_bytes");
        return TP_ERR_UNKNOWN;
    }
}

TP_Status stable_memory_info(void*, int64_t index, size_t* out_free, size_t* out_total) {
    try {
        auto info = gcu_sdk::mem_info(static_cast<int>(index));
        if (out_free) *out_free = info.first;
        if (out_total) *out_total = info.second;
        return TP_OK;
    } catch (const std::exception& e) {
        tp_stable_set_error(TP_ERR_RUNTIME, e.what());
        return TP_ERR_RUNTIME;
    } catch (...) {
        tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in gcu::memory_info");
        return TP_ERR_UNKNOWN;
    }
}

int32_t stable_is_pinned_ptr(void*, const void* data) {
    return CachingHostAllocator::instance().is_pinned_ptr(data) ? 1 : 0;
}

const TP_DeviceHooksVTable g_stable_hooks = {
    sizeof(TP_DeviceHooksVTable),
    nullptr,
    &stable_is_available,
    &stable_device_count,
    &stable_current_device,
    &stable_set_device,
    &stable_synchronize,
    &stable_copy_bytes,
    &stable_memory_info,
    &stable_is_pinned_ptr,
    nullptr,
    nullptr,
};

struct GcuStableHooksRegistrar {
    GcuStableHooksRegistrar() {
        (void)tp_stable_register_privateuse1_hooks(&g_stable_hooks);
    }
};

GcuStableHooksRegistrar g_hooks_registrar;

} // namespace

#else

struct GcuHooks final : PrivateUse1HooksInterface {
    bool is_available() const override { return gcu_sdk::device_count() > 0; }

    int64_t device_count() const override { return gcu::device_count(); }

    int64_t current_device() const override { return gcu::current_device(); }

    void set_device(int64_t index) const override { gcu::set_device(static_cast<int>(index)); }

    void synchronize(int64_t index) const override {
        gcu::synchronize(index < 0 ? gcu::current_device() : static_cast<int>(index));
    }

    void copy_bytes(void* destination, const Device& destination_device,
                    const void* source, const Device& source_device,
                    size_t nbytes) const override {
        if (nbytes == 0) return;
        gcu_sdk::CopyKind how = gcu_sdk::CopyKind::HostToHost;
        if (!destination_device.is_cpu() && !source_device.is_cpu()) {
            if (destination_device == source_device) {
                how = gcu_sdk::CopyKind::DeviceToDevice;
            } else {
                gcu_sdk::copy_peer(destination, source, nbytes,
                                   static_cast<int>(destination_device.index()),
                                   static_cast<int>(source_device.index()));
                return;
            }
        } else if (!destination_device.is_cpu()) {
            how = gcu_sdk::CopyKind::HostToDevice;
        } else if (!source_device.is_cpu()) {
            how = gcu_sdk::CopyKind::DeviceToHost;
        }
        gcu_sdk::copy(destination, source, nbytes, how);
    }

    std::pair<size_t, size_t> memory_info(int64_t index) const override {
        return gcu_sdk::mem_info(static_cast<int>(index));
    }

    bool is_pinned_ptr(const void* data) const override {
        return CachingHostAllocator::instance().is_pinned_ptr(data);
    }
};

GcuHooks hooks;
REGISTER_PRIVATEUSE1_HOOKS(&hooks);

#endif

} // namespace gcu
} // namespace tensorplay
