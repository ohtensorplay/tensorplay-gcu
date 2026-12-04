#include "gcu/gcu_graph.h"

namespace tensorplay {
namespace gcu {

GCUGraph::GCUGraph() : graph_(gcu_sdk::graph_create()) {}
GCUGraph::~GCUGraph() { gcu_sdk::graph_destroy(graph_); }
void GCUGraph::beginCapture(int device) { gcu_sdk::graph_begin(device); }
void GCUGraph::endCapture() { gcu_sdk::graph_end(graph_); }
void GCUGraph::replay() { gcu_sdk::graph_replay(graph_); }
bool GCUGraph::capturing() const { return gcu_sdk::is_capturing(); }

} // namespace gcu
} // namespace tensorplay
