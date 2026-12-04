#include "gcu/gcu_allocator_config.h"

#include <cstdlib>

namespace tensorplay {
namespace gcu {

namespace {

size_t env_size(const char* name, size_t fallback) {
    const char* value = std::getenv(name);
    return value != nullptr ? static_cast<size_t>(std::atoll(value)) : fallback;
}

double env_double(const char* name, double fallback) {
    const char* value = std::getenv(name);
    return value != nullptr ? std::atof(value) : fallback;
}

} // namespace

AllocatorConfig& AllocatorConfig::instance() {
    static AllocatorConfig config;
    return config;
}

size_t AllocatorConfig::arena_growth() const {
    return env_size("TP_GCU_ALLOC_CONF_ARENA", size_t(2) << 31);
}

size_t AllocatorConfig::small_pool_limit() const {
    return env_size("TP_GCU_ALLOC_CONF_SMALL", size_t(1) << 20);
}

size_t AllocatorConfig::large_threshold() const {
    return env_size("TP_GCU_ALLOC_CONF_LARGE", size_t(2) << 20);
}

double AllocatorConfig::garbage_collection_threshold() const {
    return env_double("TP_GCU_ALLOC_CONF_GC", 0.75);
}

} // namespace gcu
} // namespace tensorplay
