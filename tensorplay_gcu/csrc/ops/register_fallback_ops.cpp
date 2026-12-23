#include "ops/register_fallback_ops.h"

#if __has_include("tensorplay/stable/c_api.h")
#include "tensorplay/stable/c_api.h"
#define TP_GCU_FALLBACK_USE_STABLE_ABI 1
#else
#include "CpuFallback.h"
#include "Dispatcher.h"
#define TP_GCU_FALLBACK_USE_STABLE_ABI 0
#endif

namespace tensorplay {
namespace gcu {

int registerGCUFallbacks() {
#if TP_GCU_FALLBACK_USE_STABLE_ABI
    uint32_t major = 0, minor = 0;
    if (tp_stable_abi_version(&major, &minor) != TP_OK ||
        major != TP_STABLE_ABI_VERSION_MAJOR) {
        return 1;
    }
    int32_t count = 0;
    return tp_stable_register_host_fallbacks(TP_DISPATCH_PRIVATEUSE1, &count) == TP_OK ? 0 : 1;
#else
    try {
        cpu_fallback::register_host_fallbacks(DispatchKey::PrivateUse1);
        return 0;
    } catch (...) {
        return 1;
    }
#endif
}

} // namespace gcu
} // namespace tensorplay
