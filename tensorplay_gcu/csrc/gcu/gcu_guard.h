#pragma once

#include "gcu/gcu_device.h"

namespace tensorplay {
namespace gcu {

// Guard used at kernel entry: it binds the device named by the tensor before
// the operator library is called, and restores the previous one afterwards.
class GCUGuard {
public:
    explicit GCUGuard(int64_t index) : device_guard_(index) {}
    GCUGuard(const GCUGuard&) = delete;
    GCUGuard& operator=(const GCUGuard&) = delete;

private:
    GCUDeviceGuard device_guard_;
};

// A guard that skips the switch when the device is already current.
class OptionalGCUGuard {
public:
    explicit OptionalGCUGuard(int64_t index)
        : active_(index >= 0 && index != getCurrentGCUDevice()),
          index_(index), previous_(getCurrentGCUDevice()) {
        if (active_) setGCUDevice(index_);
    }
    ~OptionalGCUGuard() {
        if (active_) setGCUDevice(previous_);
    }

private:
    bool active_;
    int64_t index_;
    int64_t previous_;
};

} // namespace gcu
} // namespace tensorplay
