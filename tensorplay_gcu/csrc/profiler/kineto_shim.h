#pragma once

#include <vector>

#include "Profiler.h"

namespace tensorplay {
namespace gcu {

// Start and stop the backend's activity collector, joining each collected
// record to the operation that launched it.
bool start_activity_collection();
void stop_activity_collection(std::vector<prof::GpuActivity>& out);

} // namespace gcu
} // namespace tensorplay
