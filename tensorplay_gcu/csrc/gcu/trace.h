#pragma once

#include <string>

namespace tensorplay {
namespace gcu {

// Host-side trace span emitted for a device launch. It is independent of a
// profiling session so range tools can mark it at any time.
class TraceSpan {
public:
    explicit TraceSpan(const std::string& name);
    ~TraceSpan();

    TraceSpan(const TraceSpan&) = delete;
    TraceSpan& operator=(const TraceSpan&) = delete;

private:
    std::string name_;
};

} // namespace gcu
} // namespace tensorplay
