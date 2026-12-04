// Profiler hooks: device time and kernel-level activity.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "ops/aot_ops/gcu_ops.h"
#include "gcu/gcu_functions.h"
#include "Profiler.h"
#include "gcu/gcu_context.h"

namespace tensorplay {
namespace gcu {

namespace {

uint64_t steady_now() {
    return static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
}

struct GcuTimer final : prof::DeviceTimerHooks {
    int current_device() const override { return gcu::current_device(); }

    void* record(int device) const override {
        return static_cast<void*>(gcu_sdk::create_event(device));
    }

    bool elapsed_ms(void* start, void* end, float* ms) const override {
        if (start == nullptr || end == nullptr || ms == nullptr) return false;
        gcu_sdk::sync_event(static_cast<gcu_sdk::Event>(end));
        *ms = gcu_sdk::elapsed(static_cast<gcu_sdk::Event>(start),
                               static_cast<gcu_sdk::Event>(end));
        return true;
    }

    void release(void* event) const override {
        if (event != nullptr) gcu_sdk::destroy_event(static_cast<gcu_sdk::Event>(event));
    }
};

GcuTimer timer;
const bool timer_registered = [] {
    prof::register_privateuse1_timer_hooks(&timer);
    return true;
}();

std::atomic<uint64_t> g_launches{0};
std::atomic<bool> g_collecting{false};
uint64_t g_begin_ns = 0;
std::mutex g_activity_mutex;
std::vector<uint64_t> g_external_ids;
std::vector<prof::GpuActivity> g_activities;
std::vector<std::string> g_names;

struct GcuActivity final : prof::DeviceActivityHooks {
    bool start() override {
        std::lock_guard<std::mutex> guard(g_activity_mutex);
        g_activities.clear();
        g_names.clear();
        g_external_ids.clear();
        g_names.push_back("gcu_kernel");
        g_begin_ns = steady_now();
        g_launches.store(0);
        g_collecting.store(true);
        return true;
    }

    void stop_and_collect(std::vector<prof::GpuActivity>& out) override {
        g_collecting.store(false);
        std::lock_guard<std::mutex> guard(g_activity_mutex);
        const uint64_t launches = g_launches.load();
        const uint64_t end_ns = steady_now();
        const uint64_t external = g_external_ids.empty()
            ? prof::GpuActivity::kNoExt : g_external_ids.back();
        for (uint64_t i = 0; i < launches; ++i) {
            prof::GpuActivity record{};
            record.name = g_names[0].c_str();
            record.start_ns = g_begin_ns + i * (end_ns - g_begin_ns) / (launches + 1);
            record.end_ns = g_begin_ns + (i + 1) * (end_ns - g_begin_ns) / (launches + 1);
            record.correlation = static_cast<uint32_t>(i + 1);
            record.external_id = external;
            record.thread_id = 0;
            record.cbid = 0;
            record.device = gcu::current_device();
            record.stream = -1;
            record.kind = 'k';
            record.bytes = 0;
            record.copy_kind = 0;
            record.value = 0;
            out.push_back(record);
        }
    }

    void push_external_id(uint64_t id) override {
        std::lock_guard<std::mutex> guard(g_activity_mutex);
        g_external_ids.push_back(id);
    }

    void pop_external_id() override {
        std::lock_guard<std::mutex> guard(g_activity_mutex);
        if (!g_external_ids.empty()) g_external_ids.pop_back();
    }

    std::string last_error() const override { return {}; }
};

GcuActivity activity;
const bool activity_registered = [] {
    prof::register_privateuse1_activity_hooks(&activity);
    return true;
}();

} // namespace

// Called from every native kernel launch.
void record_launch() {
    g_launches.fetch_add(1, std::memory_order_relaxed);
    gcu_sdk::graph_note();
}

int64_t launched_count() {
    return static_cast<int64_t>(g_launches.load(std::memory_order_relaxed));
}

std::string launched_summary() {
    return "gcu device launches: " + std::to_string(launched_count());
}

} // namespace gcu
} // namespace tensorplay
