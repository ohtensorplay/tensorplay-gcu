#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>

#include "Allocator.h"

namespace tensorplay {
namespace gcu {

// Caching allocator for page-locked host memory that can participate in
// asynchronous host-device transfers. Tracks live and cached pinned address
// ranges so views and slices report is_pinned_ptr accurately.
class CachingHostAllocator final : public Allocator {
public:
    static CachingHostAllocator& instance();

    DataPtr allocate(size_t nbytes) const override;
    DataPtr allocate(size_t nbytes, const Device& device) const override;

    void release(void* ptr, size_t block_size);
    bool is_pinned_ptr(const void* ptr) const;
    void empty_cache();

private:
    CachingHostAllocator() = default;

    mutable std::mutex mutex_;
    mutable std::multimap<size_t, void*> free_blocks_;
    mutable std::map<uintptr_t, size_t> pinned_ranges_;
    mutable size_t cached_bytes_ = 0;
};

} // namespace gcu
} // namespace tensorplay
