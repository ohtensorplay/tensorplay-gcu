#pragma once

namespace tensorplay {
namespace gcu {

// Route every operator without a GCU kernel through the host fallback.
int registerGCUFallbacks();

} // namespace gcu
} // namespace tensorplay
