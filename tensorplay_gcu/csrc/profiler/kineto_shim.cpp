#include "profiler/kineto_shim.h"

namespace tensorplay {
namespace gcu {

bool start_activity_collection() {
    prof::DeviceActivityHooks* hooks = prof::privateuse1_activity_hooks();
    return hooks != nullptr && hooks->start();
}

void stop_activity_collection(std::vector<prof::GpuActivity>& out) {
    prof::DeviceActivityHooks* hooks = prof::privateuse1_activity_hooks();
    if (hooks != nullptr) hooks->stop_and_collect(out);
}

} // namespace gcu
} // namespace tensorplay
