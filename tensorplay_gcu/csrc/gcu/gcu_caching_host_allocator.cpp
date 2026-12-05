#include "gcu/gcu_caching_host_allocator.h"

#include <cstdint>

#include "Exception.h"
#include "gcu/gcu_context.h"

namespace tensorplay {
namespace gcu {

namespace {

constexpr size_t kMinPinnedSize = 4096;
constexpr size_t kMaxCachedBlocks = 256;
constexpr size_t kMaxCachedBytes = size_t(512) << 20;

size_t round_pinned_size(size_t nbytes) {
    if (nbytes <= kMinPinnedSize) return kMinPinnedSize;
    if (nbytes < (size_t(1) << 20)) {
        return ((nbytes + kMinPinnedSize - 1) / kMinPinnedSize) * kMinPinnedSize;
    }
    const size_t align = size_t(1) << 20;
    return ((nbytes + align - 1) / align) * align;
}

struct HostAllocation {
    void* ptr;
    size_t block_size;
};

void release_host(void* context) {
    auto* alloc = static_cast<HostAllocation*>(context);
    if (alloc == nullptr) return;
    CachingHostAllocator::instance().release(alloc->ptr, alloc->block_size);
    delete alloc;
}

} // namespace

CachingHostAllocator& CachingHostAllocator::instance() {
    static CachingHostAllocator allocator;
    return allocator;
}

DataPtr CachingHostAllocator::allocate(size_t nbytes) const {
    return allocate(nbytes, Device(DeviceType::CPU));
}

DataPtr CachingHostAllocator::allocate(size_t nbytes, const Device& device) const {
    (void)device;
    if (nbytes == 0) return DataPtr(nullptr, deleteNothing, Device(DeviceType::CPU));

    const size_t wanted = round_pinned_size(nbytes);
    void* ptr = nullptr;
    size_t block_size = wanted;

    {
        std::lock_guard<std::mutex> guard(mutex_);
        auto it = free_blocks_.lower_bound(wanted);
        if (it != free_blocks_.end() && it->first <= wanted + wanted / 2) {
            block_size = it->first;
            ptr = it->second;
            free_blocks_.erase(it);
            cached_bytes_ -= block_size;
        }
    }

    if (ptr == nullptr) {
        ptr = gcu_sdk::host_alloc(wanted);
        if (ptr == nullptr) {
            const_cast<CachingHostAllocator*>(this)->empty_cache();
            ptr = gcu_sdk::host_alloc(wanted);
        }
        TP_CHECK(ptr != nullptr, "gcu: out of memory allocating pinned host memory");
        std::lock_guard<std::mutex> guard(mutex_);
        pinned_ranges_[reinterpret_cast<uintptr_t>(ptr)] = wanted;
    }

    auto* ctx = new HostAllocation{ptr, block_size};
    return DataPtr(ptr, ctx, release_host, Device(DeviceType::CPU));
}

void CachingHostAllocator::release(void* ptr, size_t block_size) {
    if (ptr == nullptr) return;
    bool should_free = false;
    {
        std::lock_guard<std::mutex> guard(mutex_);
        if (free_blocks_.size() < kMaxCachedBlocks &&
            cached_bytes_ + block_size <= kMaxCachedBytes) {
            free_blocks_.emplace(block_size, ptr);
            cached_bytes_ += block_size;
        } else {
            pinned_ranges_.erase(reinterpret_cast<uintptr_t>(ptr));
            should_free = true;
        }
    }
    if (should_free) {
        gcu_sdk::host_free(ptr);
    }
}

bool CachingHostAllocator::is_pinned_ptr(const void* ptr) const {
    if (ptr == nullptr) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    std::lock_guard<std::mutex> guard(mutex_);
    auto it = pinned_ranges_.upper_bound(addr);
    if (it == pinned_ranges_.begin()) return false;
    --it;
    return addr >= it->first && (addr - it->first) < it->second;
}

void CachingHostAllocator::empty_cache() {
    std::multimap<size_t, void*> to_free;
    {
        std::lock_guard<std::mutex> guard(mutex_);
        for (const auto& entry : free_blocks_) {
            pinned_ranges_.erase(reinterpret_cast<uintptr_t>(entry.second));
        }
        to_free.swap(free_blocks_);
        cached_bytes_ = 0;
    }
    for (const auto& entry : to_free) {
        gcu_sdk::host_free(entry.second);
    }
}

} // namespace gcu
} // namespace tensorplay
