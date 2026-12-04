#include "ops/interface_ops.h"

namespace tensorplay {
namespace gcu {
namespace interface {

namespace {
int dump_scope = 0;
int fallback_scope = 0;
int check_scope = 0;
} // namespace

void enterDumpOpNameScope() { ++dump_scope; }
void exitDumpOpNameScope() { if (dump_scope > 0) --dump_scope; }
void enterFallbackCpuScope() { ++fallback_scope; }
void exitFallbackCpuScope() { if (fallback_scope > 0) --fallback_scope; }
void enterOpCheckScope() { ++check_scope; }
void exitOpCheckScope() { if (check_scope > 0) --check_scope; }

bool getDumpOpNameScopeState() { return dump_scope != 0; }
bool getFallbackCpuScopeState() { return fallback_scope != 0; }
bool getOpCheckScopeState() { return check_scope != 0; }

} // namespace interface
} // namespace gcu
} // namespace tensorplay
