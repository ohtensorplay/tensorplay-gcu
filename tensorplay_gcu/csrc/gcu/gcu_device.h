#pragma once

#include <cstdint>

#include "gcu/gcu_context.h"

namespace tensorplay {
namespace gcu {

inline int64_t getGCUDeviceCount() { return gcu_sdk::device_count(); }

inline int64_t getCurrentGCUDevice() { return gcu_sdk::current_device(); }

inline void setGCUDevice(int64_t index) { gcu_sdk::set_device(static_cast<int>(index)); }

// RAII restoration of the thread's current device.
class GCUDeviceGuard {
public:
    explicit GCUDeviceGuard(int64_t index) : previous_(getCurrentGCUDevice()) {
        if (index >= 0) setGCUDevice(index);
    }
    ~GCUDeviceGuard() { setGCUDevice(previous_); }

    GCUDeviceGuard(const GCUDeviceGuard&) = delete;
    GCUDeviceGuard& operator=(const GCUDeviceGuard&) = delete;

private:
    int64_t previous_;
};

} // namespace gcu
} // namespace tensorplay
