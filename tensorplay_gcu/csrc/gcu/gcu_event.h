#pragma once

#include "gcu/gcu_context.h"

namespace tensorplay {
namespace gcu {

// Event used for timing and for cross-stream dependencies.
class GCUEvent {
public:
    explicit GCUEvent(int device = -1, bool enable_timing = true)
        : device_(device < 0 ? gcu_sdk::current_device() : device),
          handle_(gcu_sdk::create_event(device_, enable_timing)) {}

    ~GCUEvent() { gcu_sdk::destroy_event(handle_); }

    GCUEvent(const GCUEvent&) = delete;
    GCUEvent& operator=(const GCUEvent&) = delete;

    gcu_sdk::Event handle() const { return handle_; }
    int device() const { return device_; }

    void record() { gcu_sdk::record_event(handle_, device_); }
    void record(gcu_sdk::Stream stream) {
        gcu_sdk::record_event_on_stream(handle_, stream, device_);
    }
    bool query() const { return gcu_sdk::query_event(handle_); }
    void synchronize() { gcu_sdk::sync_event(handle_); }

    static float elapsedTime(GCUEvent& start, GCUEvent& end) {
        end.synchronize();
        return gcu_sdk::elapsed(start.handle_, end.handle_);
    }

private:
    int device_;
    gcu_sdk::Event handle_;
};

} // namespace gcu
} // namespace tensorplay
