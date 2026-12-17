/**
 * @file polish.cc
 * @brief Adapts the final search to the size and connectivity of the boundary.
 */
#include "kaminpar-shm/refinement/relay/polish.h"

#include <cstddef>
#include <cstdint>

#include <tbb/blocked_range.h>
#include <tbb/parallel_reduce.h>

#include "kaminpar-shm/graph/graph.h"
#include "kaminpar-shm/refinement/relay/balanced_moves.h"
#include "kaminpar-shm/refinement/relay/region_profiles.h"

#include "kaminpar-common/timer.h"

namespace kaminpar::shm::relay {
namespace {

struct Boundary {
  std::uint64_t nodes = 0;
  std::uint64_t arcs = 0;
  bool unit = true;
};

Boundary measure_boundary(const PartitionedGraph &p_graph) {
  return reified(p_graph.graph(), [&](const auto &graph) {
    return tbb::parallel_reduce(
        tbb::blocked_range<NodeID>(0, graph.n(), 2048),
        Boundary{},
        [&](const auto &range, Boundary local) {
          for (NodeID u = range.begin(); u != range.end(); ++u) {
            local.unit &= graph.node_weight(u) == 1;
            const auto a = p_graph.block(u);
            bool boundary = false;
            graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
              boundary = w > 0 && p_graph.block(v) != a;
              return boundary;
            });
            if (boundary) {
              ++local.nodes;
              local.arcs += graph.degree(u);
            }
          }
          return local;
        },
        [](Boundary a, Boundary b) {
          return Boundary{a.nodes + b.nodes, a.arcs + b.arcs, a.unit && b.unit};
        }
    );
  });
}

} // namespace

bool polish(PartitionedGraph &p_graph, const PartitionContext &p_ctx) {
  SCOPED_TIMER("Polish partition");
  // The auxiliary circulation and the list of potential partners are
  // quadratic in k. Keep the sampled Relay search for very large k.
  if (p_graph.k() > 128 || p_graph.k() < 2 || !p_graph.n()) {
    return false;
  }
  const auto b = measure_boundary(p_graph);
  if (!b.nodes) {
    return false;
  }
  if (b.unit && 5 * b.nodes >= p_graph.n()) {
    return improve_by_batches(p_graph, p_ctx, 128);
  }
  // With many incident edges per site, first include one interior
  // layer. Each subsequent move exposes more of the next layer.
  if (24 * b.nodes >= p_graph.n() && b.arcs >= 16 * b.nodes) {
    if (!improve_by_regions(p_graph, p_ctx, {.radius = 1, .rounds = 1, .release_denominator = 4})) {
      return false;
    }
    improve_by_regions(p_graph, p_ctx, {.radius = 0, .rounds = 5, .release_denominator = 4});
    return true;
  }
  return improve_by_regions(p_graph, p_ctx, {.radius = 192, .rounds = 2});
}

} // namespace kaminpar::shm::relay
