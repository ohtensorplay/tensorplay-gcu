#include "gcu/gcu_caching_allocator.h"

#include <algorithm>
#include <cstdlib>
#include <vector>

#include "gcu/gcu_context.h"
#include "gcu/gcu_functions.h"

namespace tensorplay {
namespace gcu {
namespace {

constexpr size_t kMinBlockSize = 512;
constexpr size_t kSmallBuffer = size_t(2) << 20;      // 2 MiB segment for small blocks
constexpr size_t kLargeBuffer = size_t(20) << 20;     // 20 MiB segment for medium-large blocks
constexpr size_t kMinLargeAlloc = size_t(10) << 20;   // 10 MiB threshold for exact rounded segments
constexpr size_t kRoundLarge = size_t(2) << 20;       // 2 MiB rounding for large segments
constexpr size_t kMaxPooledEvents = 128;

size_t small_pool_limit() {
    static const size_t limit = [] {
        const char* value = std::getenv("TP_GCU_ALLOC_CONF_SMALL");
        return value != nullptr ? static_cast<size_t>(std::atoll(value)) : (size_t(1) << 20);
    }();
    return limit;
}

size_t max_split_size() {
    static const size_t limit = [] {
        const char* value = std::getenv("TP_GCU_ALLOC_CONF_SPLIT");
        if (value != nullptr) {
            const long long parsed = std::atoll(value);
            if (parsed > 0) return static_cast<size_t>(parsed);
        }
        return size_t(1) << 31; // 2 GiB default
    }();
    return limit;
}

size_t round_size(size_t bytes) {
    if (bytes < kMinBlockSize) return kMinBlockSize;
    return ((bytes + kMinBlockSize - 1) / kMinBlockSize) * kMinBlockSize;
}

size_t segment_alloc_size(size_t size, bool is_small) {
    if (is_small) return std::max(size, kSmallBuffer);
    if (size < kMinLargeAlloc) return kLargeBuffer;
    return ((size + kRoundLarge - 1) / kRoundLarge) * kRoundLarge;
}

bool should_split(size_t block_size, size_t wanted, bool is_small) {
    if (block_size <= wanted) return false;
    const size_t remainder = block_size - wanted;
    if (is_small) return remainder >= kMinBlockSize;
    if (block_size > max_split_size()) return false;
    return remainder > small_pool_limit();
}

} // namespace

CachingAllocator& CachingAllocator::instance() {
    static CachingAllocator allocator;
    return allocator;
}

void CachingAllocator::delete_block(void* context) {
    auto* block = static_cast<Block*>(context);
    if (block == nullptr) return;
    CachingAllocator::instance().release_block(block);
}

gcu_sdk::Event CachingAllocator::acquire_event_locked(int index, DevicePool& pool) const {
    if (!pool.free_events.empty()) {
        gcu_sdk::Event ev = pool.free_events.back();
        pool.free_events.pop_back();
        return ev;
    }
    return gcu_sdk::create_event(index, /*enable_timing=*/false);
}

void CachingAllocator::recycle_event_locked(DevicePool& pool, gcu_sdk::Event event) const {
    if (event == nullptr) return;
    if (pool.free_events.size() < kMaxPooledEvents) {
        pool.free_events.push_back(event);
    } else {
        gcu_sdk::destroy_event(event);
    }
}

void CachingAllocator::process_events_locked(int index, bool synchronize_all) const {
    DevicePool& pool = pools_[index];
    while (!pool.pending_events.empty()) {
        PendingEvent front = pool.pending_events.front();
        if (synchronize_all) {
            gcu_sdk::sync_event(front.event);
        } else if (!gcu_sdk::query_event(front.event)) {
            break;
        }
        pool.pending_events.pop_front();
        recycle_event_locked(pool, front.event);
        Block* block = front.block;
        block->event_count -= 1;
        if (block->event_count == 0) {
            free_block_locked(pool, block);
        }
    }
}

void CachingAllocator::free_block_locked(DevicePool& pool, Block* block) const {
    auto& bucket = block->is_small ? pool.small_blocks : pool.large_blocks;

    // Coalesce with the previous adjacent free block in the same segment.
    if (block->prev != nullptr && !block->prev->allocated && block->prev->event_count == 0) {
        Block* prev = block->prev;
        bucket.erase(prev);
        block->size += prev->size;
        block->ptr = prev->ptr;
        block->prev = prev->prev;
        if (block->prev != nullptr) block->prev->next = block;
        delete prev;
    }

    // Coalesce with the next adjacent free block in the same segment.
    if (block->next != nullptr && !block->next->allocated && block->next->event_count == 0) {
        Block* next = block->next;
        bucket.erase(next);
        block->size += next->size;
        block->next = next->next;
        if (block->next != nullptr) block->next->prev = block;
        delete next;
    }

    bucket.insert(block);
}

CachingAllocator::Block* CachingAllocator::take_locked(
    int index, size_t nbytes, gcu_sdk::Stream stream) const {
    DevicePool& pool = pools_[index];
    process_events_locked(index, /*synchronize_all=*/false);

    const size_t wanted = round_size(nbytes);
    const bool is_small = wanted <= small_pool_limit();
    auto& bucket = is_small ? pool.small_blocks : pool.large_blocks;

    Block key{};
    key.stream = stream;
    key.size = wanted;
    key.ptr = nullptr;

    Block* block = nullptr;
    auto it = bucket.lower_bound(&key);
    if (it != bucket.end() && (*it)->stream == stream) {
        Block* candidate = *it;
        const bool exact_or_splittable =
            candidate->size == wanted ||
            should_split(candidate->size, wanted, is_small) ||
            candidate->size <= wanted + wanted / 4;
        if (exact_or_splittable) {
            block = candidate;
            bucket.erase(it);
        }
    }

    if (block == nullptr) {
        size_t alloc_bytes = segment_alloc_size(wanted, is_small);
        void* ptr = gcu_sdk::alloc(alloc_bytes, index);
        if (ptr == nullptr) {
            process_events_locked(index, /*synchronize_all=*/true);
            release_cached_segments_locked(index);
            ptr = gcu_sdk::alloc(alloc_bytes, index);
            if (ptr == nullptr && alloc_bytes > wanted) {
                alloc_bytes = wanted;
                ptr = gcu_sdk::alloc(alloc_bytes, index);
            }
        }
        if (ptr == nullptr) return nullptr;

        pool.reserved += static_cast<int64_t>(alloc_bytes);
        pool.peak_reserved = std::max(pool.peak_reserved, pool.reserved);

        block = new Block();
        block->device = index;
        block->stream = stream;
        block->size = alloc_bytes;
        block->ptr = ptr;
        block->is_small = is_small;
    }

    if (should_split(block->size, wanted, is_small)) {
        Block* remainder = new Block();
        remainder->device = index;
        remainder->stream = block->stream;
        remainder->size = block->size - wanted;
        remainder->ptr = static_cast<char*>(block->ptr) + wanted;
        remainder->allocated = false;
        remainder->is_small = is_small;
        remainder->prev = block;
        remainder->next = block->next;
        if (remainder->next != nullptr) remainder->next->prev = remainder;
        block->next = remainder;
        block->size = wanted;
        bucket.insert(remainder);
    }

    block->allocated = true;
    pool.allocated += static_cast<int64_t>(block->size);
    pool.peak_allocated = std::max(pool.peak_allocated, pool.allocated);
    pool.active_blocks[reinterpret_cast<uintptr_t>(block->ptr)] = block;
    return block;
}

DataPtr CachingAllocator::allocate(size_t nbytes) const {
    return allocate(nbytes, Device(DeviceType::PrivateUse1, current_device()));
}

DataPtr CachingAllocator::allocate(size_t nbytes, const Device& device) const {
    const int index = device.index() < 0 ? current_device() : static_cast<int>(device.index());
    TP_CHECK(index >= 0 && index < kMaxDevices, "gcu: invalid device index ", index);
    const Device placed(DeviceType::PrivateUse1, index);
    if (nbytes == 0) return DataPtr(nullptr, deleteNothing, placed);

    gcu_sdk::Stream stream = gcu_sdk::current_stream(index);
    Block* block = nullptr;
    {
        std::lock_guard<std::mutex> guard(mutex_);
        block = take_locked(index, nbytes, stream);
    }
    TP_CHECK(block != nullptr, "gcu: out of memory allocating ", nbytes, " bytes");
    return DataPtr(block->ptr, block, delete_block, placed);
}

void CachingAllocator::record_stream(const void* ptr, gcu_sdk::Stream stream, int index) {
    if (ptr == nullptr) return;
    if (index < 0) index = current_device();
    if (index < 0 || index >= kMaxDevices) return;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    std::lock_guard<std::mutex> guard(mutex_);
    DevicePool& pool = pools_[index];
    auto it = pool.active_blocks.upper_bound(addr);
    if (it == pool.active_blocks.begin()) return;
    --it;
    Block* block = it->second;
    const uintptr_t base = reinterpret_cast<uintptr_t>(block->ptr);
    if (addr < base || (addr - base) >= block->size) return;
    if (stream != block->stream) {
        block->stream_uses.insert(stream);
    }
}

void CachingAllocator::release_block(Block* block) {
    if (block == nullptr) return;
    std::lock_guard<std::mutex> guard(mutex_);
    DevicePool& pool = pools_[block->device];
    pool.active_blocks.erase(reinterpret_cast<uintptr_t>(block->ptr));
    pool.allocated -= static_cast<int64_t>(block->size);
    block->allocated = false;

    if (!block->stream_uses.empty()) {
        for (gcu_sdk::Stream consumer : block->stream_uses) {
            gcu_sdk::Event ev = acquire_event_locked(block->device, pool);
            if (ev != nullptr) {
                gcu_sdk::record_event_on_stream(ev, consumer, block->device);
                pool.pending_events.push_back(PendingEvent{ev, block});
                block->event_count += 1;
            }
        }
        block->stream_uses.clear();
        if (block->event_count > 0) return;
    }

    free_block_locked(pool, block);
}

void CachingAllocator::release_cached_segments_locked(int index) const {
    DevicePool& pool = pools_[index];
    auto sweep = [&](std::set<Block*, BlockComparator>& bucket) {
        for (auto it = bucket.begin(); it != bucket.end();) {
            Block* block = *it;
            if (block->prev == nullptr && block->next == nullptr) {
                it = bucket.erase(it);
                gcu_sdk::sync_stream(block->stream, index);
                gcu_sdk::free(block->ptr, index);
                pool.reserved -= static_cast<int64_t>(block->size);
                delete block;
            } else {
                ++it;
            }
        }
    };
    sweep(pool.small_blocks);
    sweep(pool.large_blocks);
}

void CachingAllocator::empty_cache() {
    std::lock_guard<std::mutex> guard(mutex_);
    for (int index = 0; index < kMaxDevices; ++index) {
        process_events_locked(index, /*synchronize_all=*/true);
        release_cached_segments_locked(index);
    }
}

void CachingAllocator::reset_peak_stats(int index) {
    std::lock_guard<std::mutex> guard(mutex_);
    pools_[index].peak_allocated = pools_[index].allocated;
    pools_[index].peak_reserved = pools_[index].reserved;
}

MemoryStats CachingAllocator::stats(int index) const {
    std::lock_guard<std::mutex> guard(mutex_);
    const DevicePool& pool = pools_[index];
    return {pool.allocated, pool.reserved, pool.peak_allocated, pool.peak_reserved};
}

REGISTER_ALLOCATOR(DeviceType::PrivateUse1, &CachingAllocator::instance());

} // namespace gcu
} // namespace tensorplay
