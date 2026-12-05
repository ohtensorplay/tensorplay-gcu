// Device-level questions the dispatcher asks the backend.

#include <utility>

#include "Allocator.h"
#include "gcu/gcu_caching_allocator.h"
#include "gcu/gcu_caching_host_allocator.h"
#include "gcu/gcu_functions.h"
#include "PrivateUse1Hooks.h"
#include "gcu/gcu_context.h"

namespace tensorplay {
namespace gcu {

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

} // namespace gcu
} // namespace tensorplay
