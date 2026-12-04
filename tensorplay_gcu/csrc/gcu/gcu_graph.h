#pragma once

#include <cstdint>

#include "gcu/gcu_context.h"

namespace tensorplay {
namespace gcu {

class GCUGraph {
public:
    GCUGraph();
    ~GCUGraph();

    GCUGraph(const GCUGraph&) = delete;
    GCUGraph& operator=(const GCUGraph&) = delete;

    void beginCapture(int device);
    void endCapture();
    void replay();
    bool capturing() const;

private:
    gcu_sdk::Graph graph_;
};

} // namespace gcu
} // namespace tensorplay
