#include "gcu/trace.h"

namespace tensorplay {
namespace gcu {

TraceSpan::TraceSpan(const std::string& name) : name_(name) {}
TraceSpan::~TraceSpan() = default;

} // namespace gcu
} // namespace tensorplay
