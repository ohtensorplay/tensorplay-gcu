#pragma once

// Device-runtime adapter.  A build against the installed software stack calls
// the runtime directly; a build without it uses host-side equivalents with
// the same semantics, so every other layer of the backend is compiled and
// exercised unchanged.

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>

#include "Exception.h"

#if defined(TP_GCU_SIMULATION)

namespace gcu_sdk {

struct StreamRecord {
    uint64_t sequence = 0;
};
struct EventRecord {
    uint64_t nanoseconds = 0;
    bool timing = true;
    bool recorded = false;
};
struct GraphRecord {
    uint64_t launches = 0;
    bool capturing = false;
};

using Stream = StreamRecord*;
using Event = EventRecord*;
using Graph = GraphRecord*;

inline constexpr int kMaxDevices = 64;

inline thread_local int tls_device = 0;
inline thread_local Stream tls_streams[kMaxDevices] = {};

inline void initialize() {}

inline int forced_device_count() {
    const char* value = std::getenv("TP_GCU_FORCE_AVAILABLE");
    if (value == nullptr || value[0] != '1') return 0;
    const char* visible = std::getenv("TP_GCU_VISIBLE_DEVICES");
    if (visible != nullptr && visible[0] != '\0') {
        int count = 1;
        for (const char* p = visible; *p != '\0'; ++p) {
            if (*p == ',') ++count;
        }
        return count < kMaxDevices ? count : kMaxDevices;
    }
    const char* configured = std::getenv("TP_GCU_DEVICE_COUNT");
    if (configured != nullptr) {
        int count = std::atoi(configured);
        if (count > 0) return count < kMaxDevices ? count : kMaxDevices;
    }
    return 1;
}

inline int device_count() { return forced_device_count(); }

inline int current_device() { return tls_device; }

inline void set_device(int index) {
    if (index < 0 || index >= device_count()) std::abort();
    tls_device = index;
}

inline void synchronize(int) {}

inline void* alloc(size_t nbytes, int) {
    if (nbytes == 0) return nullptr;
    size_t aligned = ((nbytes + 63) / 64) * 64;
    void* ptr = std::aligned_alloc(64, aligned);
    return ptr;
}

inline void free(void* ptr, int) { std::free(ptr); }

inline void* host_alloc(size_t nbytes) {
    return nbytes == 0 ? nullptr : std::aligned_alloc(64, ((nbytes + 63) / 64) * 64);
}

inline void host_free(void* ptr) { std::free(ptr); }

enum class CopyKind { HostToDevice, DeviceToHost, DeviceToDevice, HostToHost };

inline void copy(void* dst, const void* src, size_t nbytes, CopyKind) {
    if (nbytes != 0) std::memcpy(dst, src, nbytes);
}

inline void copy_async(void* dst, const void* src, size_t nbytes, CopyKind, Stream = nullptr) {
    if (nbytes != 0) std::memcpy(dst, src, nbytes);
}

inline void copy_peer(void* dst, const void* src, size_t nbytes, int, int) {
    if (nbytes != 0) std::memcpy(dst, src, nbytes);
}

inline bool can_access_peer(int first, int second) {
    return first >= 0 && second >= 0 && first < device_count() && second < device_count()
           && first != second;
}

inline void enable_peer_access(int first, int second) {
    (void)first;
    (void)second;
}

inline Stream create_stream(int, int) { return new StreamRecord(); }

inline void destroy_stream(Stream stream, int) { delete stream; }

inline Stream current_stream(int device) {
    const int index = device < 0 ? tls_device : device;
    if (index < 0 || index >= kMaxDevices) return nullptr;
    if (tls_streams[index] == nullptr) tls_streams[index] = new StreamRecord();
    return tls_streams[index];
}

inline void set_current_stream(Stream stream, int device) {
    const int index = device < 0 ? tls_device : device;
    if (index >= 0 && index < kMaxDevices) tls_streams[index] = stream;
}

inline void sync_stream(Stream, int) {}

inline bool query_stream(Stream, int) { return true; }

inline void stream_wait_event(Stream, Event, int) {}

inline Event create_event(int, bool enable_timing = true) {
    Event event = new EventRecord();
    event->timing = enable_timing;
    return event;
}

inline void record_event_on_stream(Event event, Stream, int = -1) {
    if (event == nullptr) return;
    event->nanoseconds = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    event->recorded = true;
}

inline void record_event(Event event, int device) {
    record_event_on_stream(event, current_stream(device), device);
}

inline bool query_event(Event event) { return event != nullptr; }

inline void sync_event(Event) {}

inline float elapsed(Event start, Event end) {
    if (start == nullptr || end == nullptr || !start->timing || !end->timing) return 0.f;
    return static_cast<float>(static_cast<double>(end->nanoseconds - start->nanoseconds) * 1e-6);
}

inline void destroy_event(Event event) { delete event; }

inline Graph graph_create() { return new GraphRecord(); }

inline void graph_begin(int) {
    // The capture window is a thread-local marker; kernels executed in it
    // increment the graph's launch count through graph_note.
}

inline thread_local Graph tls_capturing = nullptr;

inline void graph_note() {
    if (tls_capturing != nullptr) ++tls_capturing->launches;
}

inline bool is_capturing() { return tls_capturing != nullptr; }

inline void graph_end(Graph graph) {
    tls_capturing = nullptr;
    if (graph != nullptr) graph->capturing = true;
}

inline void graph_replay(Graph graph) {
    if (graph != nullptr) ++graph->launches;
}

inline void graph_destroy(Graph graph) { delete graph; }

inline void* graph_pool_create() { return new uint64_t(0); }

inline std::pair<size_t, size_t> mem_info(int) {
    return {size_t(1) << 32, size_t(1) << 32};
}

struct DeviceProperties {
    char name[256];
    int64_t total_memory;
    int major;
    int minor;
    int multi_processor_count;
    int max_threads_per_multi_processor;
    int sip_count;
};

inline bool device_properties(int, DeviceProperties& out) {
    std::memset(&out, 0, sizeof(out));
    std::strncpy(out.name, "GCU (simulated)", sizeof(out.name) - 1);
    out.total_memory = static_cast<int64_t>(size_t(8) << 30);
    out.multi_processor_count = 1;
    out.max_threads_per_multi_processor = 1;
    out.sip_count = 1;
    return true;
}

inline const char* error_string() { return "ok"; }

} // namespace gcu_sdk

#else // vendor runtime

#include <tops_runtime.h>

namespace gcu_sdk {

using Stream = topsStream_t;
using Event = topsEvent_t;
using Graph = struct GraphRecord*;

struct GraphRecord {
    uint64_t launches = 0;
    bool capturing = false;
};

inline constexpr int kMaxDevices = 64;

inline thread_local int tls_device = 0;
inline thread_local Stream tls_streams[kMaxDevices] = {};
inline thread_local Graph tls_capturing = nullptr;

inline void initialize() {
    static std::once_flag once;
    std::call_once(once, []() { topsInit(0); });
}

inline int device_count() {
    int count = 0;
    if (topsGetDeviceCount(&count) != topsSuccess) return 0;
    return count;
}

inline int current_device() {
    int device = 0;
    topsGetDevice(&device);
    return device;
}

inline void set_device(int index) {
    topsSetDevice(index);
    tls_device = index;
}

inline void synchronize(int index) {
    if (index < 0) index = current_device();
    const int previous = current_device();
    set_device(index);
    topsDeviceSynchronize();
    set_device(previous);
}

inline void* alloc(size_t nbytes, int index) {
    if (nbytes == 0) return nullptr;
    if (index >= 0 && index != current_device()) set_device(index);
    void* ptr = nullptr;
    if (topsMalloc(&ptr, nbytes) != topsSuccess) return nullptr;
    return ptr;
}

inline void free(void* ptr, int) {
    if (ptr != nullptr) topsFree(ptr);
}

inline void* host_alloc(size_t nbytes) {
    void* ptr = nullptr;
    if (topsHostMalloc(&ptr, nbytes, topsHostMallocDefault) != topsSuccess) return nullptr;
    return ptr;
}

inline void host_free(void* ptr) {
    if (ptr != nullptr) topsHostFree(ptr);
}

enum class CopyKind { HostToDevice, DeviceToHost, DeviceToDevice, HostToHost };

inline topsMemcpyKind kind(CopyKind value) {
    switch (value) {
        case CopyKind::HostToDevice: return topsMemcpyHostToDevice;
        case CopyKind::DeviceToHost: return topsMemcpyDeviceToHost;
        case CopyKind::DeviceToDevice: return topsMemcpyDeviceToDevice;
        default: return topsMemcpyHostToHost;
    }
}

inline void copy(void* dst, const void* src, size_t nbytes, CopyKind how) {
    if (nbytes != 0) topsMemcpy(dst, src, nbytes, kind(how));
}

inline void copy_async(void* dst, const void* src, size_t nbytes, CopyKind how, Stream stream = nullptr) {
    if (nbytes != 0) topsMemcpyAsync(dst, src, nbytes, kind(how), stream);
}

// Cross-card transfers use a peer copy when the pair allows it, otherwise
// stage through pinned host memory.
inline void copy_peer(void* dst, const void* src, size_t nbytes,
                      int destination, int source) {
    if (nbytes == 0) return;
    int can_access = 0;
    if (topsDeviceCanAccessPeer(&can_access, source, destination) == topsSuccess &&
        can_access != 0) {
        topsMemcpyPeer(dst, destination, src, source, nbytes);
        return;
    }
    void* staged = host_alloc(nbytes);
    TP_CHECK(staged != nullptr, "gcu: out of memory staging a peer copy");
    const int previous = current_device();
    set_device(source);
    topsMemcpy(staged, src, nbytes, topsMemcpyDeviceToHost);
    set_device(destination);
    topsMemcpy(dst, staged, nbytes, topsMemcpyHostToDevice);
    set_device(previous);
    host_free(staged);
}

inline bool can_access_peer(int first, int second) {
    int result = 0;
    if (first < 0 || second < 0 || first == second) return false;
    topsDeviceCanAccessPeer(&result, first, second);
    return result != 0;
}

inline void enable_peer_access(int first, int second) {
    topsDeviceEnablePeerAccess(second, 0);
    (void)first;
}

inline Stream create_stream(int device, int) {
    const int prev = current_device();
    if (device >= 0 && device != prev) set_device(device);
    Stream stream = nullptr;
    topsStreamCreateWithFlags(&stream, topsStreamNonBlocking);
    if (device >= 0 && device != prev) set_device(prev);
    return stream;
}

inline std::pair<std::mutex, std::unordered_map<Stream, topsEvent_t>>& stream_query_state() {
    static std::pair<std::mutex, std::unordered_map<Stream, topsEvent_t>> state;
    return state;
}

inline void clear_stream_query_event(Stream stream) {
    auto& [mu, map] = stream_query_state();
    std::lock_guard<std::mutex> lock(mu);
    auto it = map.find(stream);
    if (it != map.end()) {
        if (it->second != nullptr) topsEventDestroy(it->second);
        map.erase(it);
    }
}

inline void destroy_stream(Stream stream, int) {
    if (stream != nullptr) {
        clear_stream_query_event(stream);
        topsStreamDestroy(stream);
    }
}

inline Stream current_stream(int device) {
    const int index = device < 0 ? current_device() : device;
    if (index < 0 || index >= kMaxDevices) return nullptr;
    return tls_streams[index];
}

inline void set_current_stream(Stream stream, int device) {
    const int index = device < 0 ? current_device() : device;
    if (index >= 0 && index < kMaxDevices) tls_streams[index] = stream;
}

inline void sync_stream(Stream stream, int device) {
    const int prev = current_device();
    if (device >= 0 && device != prev) set_device(device);
    topsStreamSynchronize(stream);
    clear_stream_query_event(stream);
    if (device >= 0 && device != prev) set_device(prev);
}

inline bool query_stream(Stream stream, int device) {
    const int prev = current_device();
    if (device >= 0 && device != prev) set_device(device);
    const topsError_t err = topsStreamQuery(stream);
    if (err == topsSuccess) {
        clear_stream_query_event(stream);
        if (device >= 0 && device != prev) set_device(prev);
        return true;
    }
    if (err != topsErrorNotSupported) {
        if (device >= 0 && device != prev) set_device(prev);
        return false;
    }
    // GCU300 runtime returns topsErrorNotSupported on topsStreamQuery; fall back
    // to a non-timing probe event on the target stream.
    auto& [mu, map] = stream_query_state();
    topsEvent_t evt = nullptr;
    bool newly_armed = false;
    {
        std::lock_guard<std::mutex> lock(mu);
        auto it = map.find(stream);
        if (it != map.end()) {
            evt = it->second;
        } else {
            if (topsEventCreateWithFlags(&evt, topsEventDisableTiming) == topsSuccess &&
                evt != nullptr && topsEventRecord(evt, stream) == topsSuccess) {
                map.emplace(stream, evt);
                newly_armed = true;
            } else {
                if (evt != nullptr) topsEventDestroy(evt);
                evt = nullptr;
            }
        }
    }
    bool ready = false;
    if (evt != nullptr) {
        if (topsEventQuery(evt) == topsSuccess) {
            ready = true;
        } else if (newly_armed) {
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
            for (int i = 0; std::chrono::steady_clock::now() < deadline; ++i) {
                if (topsEventQuery(evt) == topsSuccess) {
                    ready = true;
                    break;
                }
                if (i < 16) {
                    std::this_thread::yield();
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
            }
        }
        if (ready) {
            std::lock_guard<std::mutex> lock(mu);
            auto it = map.find(stream);
            if (it != map.end() && it->second == evt) {
                topsEventDestroy(evt);
                map.erase(it);
            }
        }
    }
    if (device >= 0 && device != prev) set_device(prev);
    return ready;
}

inline void stream_wait_event(Stream stream, Event event, int) {
    if (event != nullptr) topsStreamWaitEvent(stream, event, 0);
}

inline Event create_event(int device, bool enable_timing = true) {
    const int prev = current_device();
    if (device >= 0 && device != prev) set_device(device);
    Event event = nullptr;
    const unsigned int flags = enable_timing ? topsEventDefault : topsEventDisableTiming;
    topsEventCreateWithFlags(&event, flags);
    if (device >= 0 && device != prev) set_device(prev);
    return event;
}

inline void record_event_on_stream(Event event, Stream stream, int device = -1) {
    if (event == nullptr) return;
    const int prev = current_device();
    if (device >= 0 && device != prev) set_device(device);
    topsEventRecord(event, stream);
    if (device >= 0 && device != prev) set_device(prev);
}

inline void record_event(Event event, int device) {
    if (event == nullptr) return;
    const int resolved = device < 0 ? current_device() : device;
    record_event_on_stream(event, current_stream(resolved), resolved);
}

inline bool query_event(Event event) {
    if (event == nullptr) return false;
    return topsEventQuery(event) == topsSuccess;
}

inline void sync_event(Event event) {
    if (event != nullptr) topsEventSynchronize(event);
}

inline float elapsed(Event start, Event end) {
    float ms = 0.f;
    if (start != nullptr && end != nullptr) {
        topsEventSynchronize(end);
        topsEventElapsedTime(&ms, start, end);
    }
    return ms;
}

inline void destroy_event(Event event) {
    if (event != nullptr) topsEventDestroy(event);
}

inline Graph graph_create() { return new GraphRecord(); }

inline void graph_begin(int) {}

inline void graph_note() {
    if (tls_capturing != nullptr) ++tls_capturing->launches;
}

inline bool is_capturing() { return tls_capturing != nullptr; }

inline void graph_end(Graph graph) {
    tls_capturing = nullptr;
    if (graph != nullptr) graph->capturing = true;
}

inline void graph_replay(Graph graph) {
    if (graph != nullptr) ++graph->launches;
}

inline void graph_destroy(Graph graph) { delete graph; }

inline void* graph_pool_create() { return new uint64_t(0); }

inline std::pair<size_t, size_t> mem_info(int index) {
    size_t free_bytes = 0, total_bytes = 0;
    if (index >= 0 && index != current_device()) set_device(index);
    topsMemGetInfo(&free_bytes, &total_bytes);
    return {free_bytes, total_bytes};
}

struct DeviceProperties {
    char name[256];
    int64_t total_memory;
    int major;
    int minor;
    int multi_processor_count;
    int max_threads_per_multi_processor;
    int sip_count;
};

inline bool device_properties(int index, DeviceProperties& out) {
    if (index < 0) index = current_device();
    if (index < 0 || index >= kMaxDevices || index >= device_count()) return false;
    static std::mutex cache_mutex;
    static bool cached[kMaxDevices] = {};
    static DeviceProperties cache[kMaxDevices] = {};
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        if (cached[index]) {
            out = cache[index];
            return true;
        }
    }
    topsDeviceProp_t prop{};
    if (topsGetDeviceProperties(&prop, index) != topsSuccess) return false;
    DeviceProperties parsed{};
    std::strncpy(parsed.name, prop.name, sizeof(parsed.name) - 1);
    parsed.total_memory = static_cast<int64_t>(prop.totalGlobalMem);
    parsed.major = prop.major;
    parsed.minor = prop.minor;
    parsed.multi_processor_count = prop.multiProcessorCount;
    parsed.max_threads_per_multi_processor = prop.maxThreadsPerMultiProcessor;
    parsed.sip_count = prop.sipCount;
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        cache[index] = parsed;
        cached[index] = true;
    }
    out = parsed;
    return true;
}

inline const char* error_string() { return topsGetErrorString(topsGetLastError()); }

} // namespace gcu_sdk

#endif

// A single note taken for every device operation: it feeds both graph
// capture and the profiler's activity collector.
namespace tensorplay {
namespace gcu {
void record_launch();
}
} // namespace tensorplay

inline void note_device_launch() { tensorplay::gcu::record_launch(); }
