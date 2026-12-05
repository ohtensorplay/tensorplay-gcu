#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "Allocator.h"
#include "gcu/gcu_context.h"

namespace tensorplay {
namespace gcu {

struct MemoryStats {
    int64_t allocated = 0;
    int64_t reserved = 0;
    int64_t peak_allocated = 0;
    int64_t peak_reserved = 0;
};

// Stream-aware splitting and coalescing device memory caching allocator.
//
// Device allocations are carved from large segments into doubly-linked blocks.
// Adjacent free blocks in the same segment coalesce immediately on release.
// Allocations touched by additional streams via record_stream() are deferred
// behind non-timing device events until every consumer stream finishes.
class CachingAllocator final : public Allocator {
public:
    static constexpr int kMaxDevices = 64;

    static CachingAllocator& instance();

    DataPtr allocate(size_t nbytes) const override;
    DataPtr allocate(size_t nbytes, const Device& device) const override;

    void record_stream(const void* ptr, gcu_sdk::Stream stream, int index);
    void empty_cache();
    void reset_peak_stats(int index);
    MemoryStats stats(int index) const;

private:
    struct Block {
        int device = 0;
        gcu_sdk::Stream stream = nullptr;
        size_t size = 0;
        void* ptr = nullptr;
        bool allocated = false;
        bool is_small = false;
        Block* prev = nullptr;
        Block* next = nullptr;
        int event_count = 0;
        std::unordered_set<gcu_sdk::Stream> stream_uses;
    };

    struct BlockComparator {
        bool operator()(const Block* a, const Block* b) const {
            if (a->stream != b->stream) return a->stream < b->stream;
            if (a->size != b->size) return a->size < b->size;
            return a->ptr < b->ptr;
        }
    };

    struct PendingEvent {
        gcu_sdk::Event event = nullptr;
        Block* block = nullptr;
    };

    struct DevicePool {
        std::set<Block*, BlockComparator> small_blocks;
        std::set<Block*, BlockComparator> large_blocks;
        std::map<uintptr_t, Block*> active_blocks;
        std::deque<PendingEvent> pending_events;
        std::vector<gcu_sdk::Event> free_events;
        int64_t allocated = 0;
        int64_t reserved = 0;
        int64_t peak_allocated = 0;
        int64_t peak_reserved = 0;
    };

    CachingAllocator() = default;

    static void delete_block(void* context);

    Block* take_locked(int index, size_t nbytes, gcu_sdk::Stream stream) const;
    void release_block(Block* block);
    void free_block_locked(DevicePool& pool, Block* block) const;
    void process_events_locked(int index, bool synchronize_all) const;
    void release_cached_segments_locked(int index) const;
    gcu_sdk::Event acquire_event_locked(int index, DevicePool& pool) const;
    void recycle_event_locked(DevicePool& pool, gcu_sdk::Event event) const;

    mutable std::mutex mutex_;
    mutable DevicePool pools_[kMaxDevices];
};

} // namespace gcu
} // namespace tensorplay
