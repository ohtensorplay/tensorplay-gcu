#include "ops/op_statistics.h"

#include "ops/aot_ops/gcu_ops.h"

namespace tensorplay {
namespace gcu {

int64_t gcuOpCount() { return launched_count(); }
std::string gcuOpDump() { return launched_summary(); }

} // namespace gcu
} // namespace tensorplay
