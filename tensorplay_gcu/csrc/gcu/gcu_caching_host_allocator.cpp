#include "gcu/gcu_caching_host_allocator.h"

#include "Exception.h"
#include "gcu/gcu_context.h"
#include "gcu/gcu_device.h"

namespace tensorplay {
namespace gcu {

namespace {

void release_host(void* context) {
    auto* bytes = static_cast<size_t*>(context);
    if (bytes == nullptr) return;
    gcu_sdk::host_free(bytes);
    delete bytes;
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
    void* ptr = gcu_sdk::host_alloc(nbytes);
    TP_CHECK(ptr != nullptr, "gcu: out of memory allocating pinned host memory");
    return DataPtr(ptr, new size_t(nbytes), release_host, Device(DeviceType::CPU));
}

} // namespace gcu
} // namespace tensorplay
