#pragma once

#include <cstddef>

namespace tensorplay {
namespace gcu {

struct AllocatorConfig {
    static AllocatorConfig& instance();

    size_t arena_growth() const;
    size_t small_pool_limit() const;
    size_t large_threshold() const;
    double garbage_collection_threshold() const;
};

} // namespace gcu
} // namespace tensorplay
