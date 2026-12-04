// Native initialization called by the Python package after the library is
// loaded. It installs the device name, the allocator and the dispatch layers
// through static registrars; this function only exposes the debug scopes.

#include "ops/interface_ops.h"

extern "C" {

void tp_gcu_enter_dump_op_name_scope() {
    tensorplay::gcu::interface::enterDumpOpNameScope();
}
void tp_gcu_exit_dump_op_name_scope() {
    tensorplay::gcu::interface::exitDumpOpNameScope();
}
void tp_gcu_enter_fallback_cpu_scope() {
    tensorplay::gcu::interface::enterFallbackCpuScope();
}
void tp_gcu_exit_fallback_cpu_scope() {
    tensorplay::gcu::interface::exitFallbackCpuScope();
}
void tp_gcu_enter_op_check_scope() { tensorplay::gcu::interface::enterOpCheckScope(); }
void tp_gcu_exit_op_check_scope() { tensorplay::gcu::interface::exitOpCheckScope(); }

int tp_gcu_op_check_state() {
    return tensorplay::gcu::interface::getOpCheckScopeState() ? 1 : 0;
}

int tp_gcu_dump_op_name_state() {
    return tensorplay::gcu::interface::getDumpOpNameScopeState() ? 1 : 0;
}

int tp_gcu_fallback_cpu_state() {
    return tensorplay::gcu::interface::getFallbackCpuScopeState() ? 1 : 0;
}

} // extern "C"
