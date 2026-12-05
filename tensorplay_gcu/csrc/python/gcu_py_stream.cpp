// C entry points for streams, events, pinned host queries and graph capture.

#include <cstdint>

#include "gcu/gcu_caching_allocator.h"
#include "gcu/gcu_caching_host_allocator.h"
#include "gcu/gcu_context.h"

extern "C" {

void* tp_gcu_stream_create(int device, int priority) {
    return static_cast<void*>(gcu_sdk::create_stream(device, priority));
}

void tp_gcu_stream_destroy(void* stream) {
    gcu_sdk::destroy_stream(static_cast<gcu_sdk::Stream>(stream), 0);
}

void tp_gcu_stream_synchronize(void* stream, int device) {
    gcu_sdk::sync_stream(static_cast<gcu_sdk::Stream>(stream), device);
}

int tp_gcu_stream_query(void* stream, int device) {
    return gcu_sdk::query_stream(static_cast<gcu_sdk::Stream>(stream), device) ? 1 : 0;
}

void tp_gcu_stream_wait_event(void* stream, void* event, int device) {
    gcu_sdk::stream_wait_event(static_cast<gcu_sdk::Stream>(stream),
                               static_cast<gcu_sdk::Event>(event), device);
}

void* tp_gcu_set_current_stream(void* stream, int device) {
    void* previous = static_cast<void*>(gcu_sdk::current_stream(device));
    gcu_sdk::set_current_stream(static_cast<gcu_sdk::Stream>(stream), device);
    return previous;
}

void* tp_gcu_stream_current(int device) {
    return static_cast<void*>(gcu_sdk::current_stream(device));
}

void* tp_gcu_event_create(int device) {
    return static_cast<void*>(gcu_sdk::create_event(device, /*enable_timing=*/true));
}

void* tp_gcu_event_create_with_flags(int device, int enable_timing) {
    return static_cast<void*>(gcu_sdk::create_event(device, enable_timing != 0));
}

void tp_gcu_event_record(void* event, int device) {
    gcu_sdk::record_event(static_cast<gcu_sdk::Event>(event), device);
}

void tp_gcu_event_record_on_stream(void* event, void* stream, int device) {
    gcu_sdk::record_event_on_stream(static_cast<gcu_sdk::Event>(event),
                                    static_cast<gcu_sdk::Stream>(stream), device);
}

int tp_gcu_event_query(void* event) {
    return gcu_sdk::query_event(static_cast<gcu_sdk::Event>(event)) ? 1 : 0;
}

void tp_gcu_event_synchronize(void* event) {
    gcu_sdk::sync_event(static_cast<gcu_sdk::Event>(event));
}

float tp_gcu_event_elapsed(void* start, void* end) {
    return gcu_sdk::elapsed(static_cast<gcu_sdk::Event>(start),
                            static_cast<gcu_sdk::Event>(end));
}

void tp_gcu_event_destroy(void* event) {
    gcu_sdk::destroy_event(static_cast<gcu_sdk::Event>(event));
}

void tp_gcu_record_stream(const void* data_ptr, void* stream, int device) {
    tensorplay::gcu::CachingAllocator::instance().record_stream(
        data_ptr, static_cast<gcu_sdk::Stream>(stream), device);
}

int tp_gcu_is_pinned_ptr(const void* data_ptr) {
    return tensorplay::gcu::CachingHostAllocator::instance().is_pinned_ptr(data_ptr) ? 1 : 0;
}

void* tp_gcu_graph_create() { return static_cast<void*>(gcu_sdk::graph_create()); }

void tp_gcu_graph_begin_capture(int device) { gcu_sdk::graph_begin(device); }

void tp_gcu_graph_end_capture(void* graph) {
    gcu_sdk::graph_end(static_cast<gcu_sdk::Graph>(graph));
}

void tp_gcu_graph_replay(void* graph) {
    gcu_sdk::graph_replay(static_cast<gcu_sdk::Graph>(graph));
}

void tp_gcu_graph_destroy(void* graph) {
    gcu_sdk::graph_destroy(static_cast<gcu_sdk::Graph>(graph));
}

void* tp_gcu_graph_pool_create() { return gcu_sdk::graph_pool_create(); }

int tp_gcu_is_capturing() { return gcu_sdk::is_capturing() ? 1 : 0; }

} // extern "C"
