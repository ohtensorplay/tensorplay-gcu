#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <utility>

#include "Allocator.h"

namespace tensorplay {
namespace gcu {

struct MemoryStats {
    int64_t allocated = 0;
    int64_t reserved = 0;
    int64_t peak_allocated = 0;
    int64_t peak_reserved = 0;
};

class CachingAllocator final : public Allocator {
public:
    static constexpr int kMaxDevices = 64;

    static CachingAllocator& instance();

    DataPtr allocate(size_t nbytes) const override;
    DataPtr allocate(size_t nbytes, const Device& device) const override;

    void release(void* ptr, int index, size_t bytes);
    void empty_cache();
    void reset_peak_stats(int index);
    MemoryStats stats(int index) const;

private:
    CachingAllocator() = default;

    struct Pool {
        std::multimap<size_t, void*> small_blocks;
        std::multimap<size_t, void*> large_blocks;
        int64_t allocated = 0;
        int64_t reserved = 0;
        int64_t peak_allocated = 0;
        int64_t peak_reserved = 0;
    };

    std::pair<void*, size_t> take(int index, size_t nbytes) const;
    void drain(int index) const;

    mutable std::mutex mutex_;
    mutable Pool pools_[kMaxDevices];
};

} // namespace gcu
} // namespace tensorplay
