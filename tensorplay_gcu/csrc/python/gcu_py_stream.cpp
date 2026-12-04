// C entry points for streams, events and graph capture.

#include <cstdint>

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
    return static_cast<void*>(gcu_sdk::create_event(device));
}

void tp_gcu_event_record(void* event, int device) {
    gcu_sdk::record_event(static_cast<gcu_sdk::Event>(event), device);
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
