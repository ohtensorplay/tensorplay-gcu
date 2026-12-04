#pragma once

#include <cstdint>

#include "gcu/gcu_context.h"

namespace tensorplay {
namespace gcu {

// A queue of device work. The handle is owned by the stream pool and reused
// across calls, so creating a stream is cheap.
class GCUStream {
public:
    explicit GCUStream(int device = -1, int priority = 0)
        : device_(device < 0 ? gcu_sdk::current_device() : device),
          handle_(gcu_sdk::create_stream(device_, priority)) {}

    ~GCUStream() { gcu_sdk::destroy_stream(handle_, device_); }

    GCUStream(const GCUStream&) = delete;
    GCUStream& operator=(const GCUStream&) = delete;

    gcu_sdk::Stream handle() const { return handle_; }
    int device() const { return device_; }

    void synchronize() const { gcu_sdk::sync_stream(handle_, device_); }

    static GCUStream& getDefaultGCUStream(int device = -1);
    static GCUStream& getCurrentGCUStream(int device = -1);

private:
    int device_;
    gcu_sdk::Stream handle_;
};

} // namespace gcu
} // namespace tensorplay
