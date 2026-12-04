#include "gcu/gcu_caching_allocator.h"

#include <algorithm>
#include <cstdlib>
#include <vector>

#include "gcu/gcu_functions.h"
#include "gcu/gcu_context.h"

namespace tensorplay {
namespace gcu {
namespace {

struct Allocation {
    void* data;
    int index;
    size_t bytes;
};

void delete_allocation(void* context) {
    auto* allocation = static_cast<Allocation*>(context);
    if (allocation == nullptr) return;
    CachingAllocator::instance().release(allocation->data, allocation->index, allocation->bytes);
    delete allocation;
}

size_t round_up(size_t bytes) {
    if (bytes < 1024 * 1024) return ((bytes + 511) / 512) * 512;
    return ((bytes + (2 * 1024 * 1024) - 1) / (2 * 1024 * 1024)) * (2 * 1024 * 1024);
}

size_t small_pool_limit() {
    static const size_t limit = [] {
        const char* value = std::getenv("TP_GCU_ALLOC_CONF_SMALL");
        return value != nullptr ? static_cast<size_t>(std::atoll(value)) : size_t(1) << 20;
    }();
    return limit;
}

} // namespace

CachingAllocator& CachingAllocator::instance() {
    static CachingAllocator allocator;
    return allocator;
}

void* CachingAllocator::take(int index, size_t nbytes) const {
    Pool& pool = pools_[index];
    const size_t wanted = round_up(nbytes);
    auto best = pool.blocks.lower_bound(wanted);
    if (best != pool.blocks.end() && best->first <= wanted + wanted / 4) {
        void* ptr = best->second;
        pool.blocks.erase(best);
        pool.allocated += static_cast<int64_t>(best->first);
        return ptr;
    }
    void* ptr = gcu_sdk::alloc(wanted, index);
    TP_CHECK(ptr != nullptr, "gcu: out of memory allocating ", nbytes, " bytes");
    pool.reserved += static_cast<int64_t>(wanted);
    pool.allocated += static_cast<int64_t>(wanted);
    pool.peak_allocated = std::max(pool.peak_allocated, pool.allocated);
    pool.peak_reserved = std::max(pool.peak_reserved, pool.reserved);
    return ptr;
}

DataPtr CachingAllocator::allocate(size_t nbytes) const {
    return allocate(nbytes, Device(DeviceType::PrivateUse1, current_device()));
}

DataPtr CachingAllocator::allocate(size_t nbytes, const Device& device) const {
    const int index = device.index() < 0 ? current_device() : static_cast<int>(device.index());
    TP_CHECK(index >= 0 && index < kMaxDevices, "gcu: invalid device index ", index);
    const Device placed(DeviceType::PrivateUse1, index);
    if (nbytes == 0) return DataPtr(nullptr, deleteNothing, placed);

    void* ptr = nullptr;
    {
        std::lock_guard<std::mutex> guard(mutex_);
        ptr = take(index, nbytes);
    }
    if (ptr == nullptr) {
        std::lock_guard<std::mutex> guard(mutex_);
        drain(index);
        ptr = take(index, nbytes);
    }
    TP_CHECK(ptr != nullptr, "gcu: out of memory allocating ", nbytes, " bytes");

    auto* allocation = new Allocation{ptr, index, round_up(nbytes)};
    return DataPtr(ptr, allocation, delete_allocation, placed);
}

void CachingAllocator::release(void* ptr, int index, size_t bytes) {
    if (ptr == nullptr) return;
    std::lock_guard<std::mutex> guard(mutex_);
    Pool& pool = pools_[index];
    pool.allocated -= static_cast<int64_t>(bytes);
    if (bytes <= small_pool_limit() && pool.blocks.size() < 256) {
        pool.blocks.emplace(bytes, ptr);
    } else {
        gcu_sdk::free(ptr, index);
        pool.reserved -= static_cast<int64_t>(bytes);
    }
}

void CachingAllocator::drain(int index) const {
    Pool& pool = pools_[index];
    for (auto& [size, ptr] : pool.blocks) {
        gcu_sdk::free(ptr, index);
        pool.reserved -= static_cast<int64_t>(size);
    }
    pool.blocks.clear();
}

void CachingAllocator::empty_cache() {
    std::lock_guard<std::mutex> guard(mutex_);
    for (int index = 0; index < kMaxDevices; ++index) drain(index);
}

void CachingAllocator::reset_peak_stats(int index) {
    std::lock_guard<std::mutex> guard(mutex_);
    pools_[index].peak_allocated = pools_[index].allocated;
    pools_[index].peak_reserved = pools_[index].reserved;
}

MemoryStats CachingAllocator::stats(int index) const {
    std::lock_guard<std::mutex> guard(mutex_);
    const Pool& pool = pools_[index];
    return {pool.allocated, pool.reserved, pool.peak_allocated, pool.peak_reserved};
}

REGISTER_ALLOCATOR(DeviceType::PrivateUse1, &CachingAllocator::instance());

} // namespace gcu
} // namespace tensorplay
