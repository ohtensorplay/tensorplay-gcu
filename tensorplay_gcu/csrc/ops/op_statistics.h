#pragma once

#include <cstdint>
#include <string>

namespace tensorplay {
namespace gcu {

int64_t gcuOpCount();
std::string gcuOpDump();

} // namespace gcu
} // namespace tensorplay
