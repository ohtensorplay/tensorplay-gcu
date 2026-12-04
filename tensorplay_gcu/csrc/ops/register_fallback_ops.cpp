#include "ops/register_fallback_ops.h"

#include "CpuFallback.h"
#include "Dispatcher.h"

namespace tensorplay {
namespace gcu {

int registerGCUFallbacks() {
    try {
        cpu_fallback::register_host_fallbacks(DispatchKey::PrivateUse1);
        return 0;
    } catch (...) {
        return 1;
    }
}

} // namespace gcu
} // namespace tensorplay
