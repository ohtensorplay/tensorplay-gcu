#pragma once

#include <cstddef>

namespace tensorplay {
namespace gcu {
namespace eccl {

// Device-side dtype code to transport width and name.
size_t dtype_size(int code);
const char* dtype_name(int code);
void check_rank(int rank, int world_size);

} // namespace eccl
} // namespace gcu
} // namespace tensorplay
