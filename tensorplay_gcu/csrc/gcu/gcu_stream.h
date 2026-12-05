#pragma once

#include <cstdint>

#include "gcu/gcu_context.h"

namespace tensorplay {
namespace gcu {

// A queue of device work. Owning instances allocate a non-blocking stream and
// destroy it on exit; non-owning views wrap the thread's default or current
// stream without taking ownership.
class GCUStream {
public:
    explicit GCUStream(int device = -1, int priority = 0)
        : device_(device < 0 ? gcu_sdk::current_device() : device),
          handle_(gcu_sdk::create_stream(device_, priority)),
          owns_(true) {}

    GCUStream(int device, gcu_sdk::Stream handle, bool owns)
        : device_(device < 0 ? gcu_sdk::current_device() : device),
          handle_(handle),
          owns_(owns) {}

    ~GCUStream() {
        if (owns_ && handle_ != nullptr) {
            gcu_sdk::destroy_stream(handle_, device_);
        }
    }

    GCUStream(const GCUStream&) = delete;
    GCUStream& operator=(const GCUStream&) = delete;

    gcu_sdk::Stream handle() const { return handle_; }
    int device() const { return device_; }

    void synchronize() const { gcu_sdk::sync_stream(handle_, device_); }
    bool query() const { return gcu_sdk::query_stream(handle_, device_); }

    static GCUStream& getDefaultGCUStream(int device = -1);
    static GCUStream& getCurrentGCUStream(int device = -1);

private:
    void rebind(int device, gcu_sdk::Stream handle) {
        device_ = device;
        handle_ = handle;
        owns_ = false;
    }

    int device_;
    gcu_sdk::Stream handle_;
    bool owns_;
};

} // namespace gcu
} // namespace tensorplay
