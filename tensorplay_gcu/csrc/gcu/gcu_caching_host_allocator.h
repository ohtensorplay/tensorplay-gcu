#pragma once

#include <cstddef>

#include "Allocator.h"

namespace tensorplay {
namespace gcu {

// Host memory that the device can reach without a staging copy. The runtime
// pins the allocation; the deleter returns it to the runtime.
class CachingHostAllocator final : public Allocator {
public:
    static CachingHostAllocator& instance();

    DataPtr allocate(size_t nbytes) const override;
    DataPtr allocate(size_t nbytes, const Device& device) const override;
};

} // namespace gcu
} // namespace tensorplay
