#pragma once

namespace tensorplay {
namespace gcu {

namespace interface {

void enterDumpOpNameScope();
void exitDumpOpNameScope();
void enterFallbackCpuScope();
void exitFallbackCpuScope();
void enterOpCheckScope();
void exitOpCheckScope();

bool getDumpOpNameScopeState();
bool getFallbackCpuScopeState();
bool getOpCheckScopeState();

} // namespace interface
} // namespace gcu
} // namespace tensorplay
