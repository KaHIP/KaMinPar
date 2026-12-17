/*******************************************************************************
 * Partition state used by balanced label-propagation refinement.
 *
 * @file:   balanced_state.h
 * @author: Daniel Seemaier
 ******************************************************************************/
#pragma once

#include <algorithm>
#include <limits>
#include <span>

#include "kaminpar-shm/algorithms/label_propagation/active_set.h"
#include "kaminpar-shm/graph/partitioned_graph.h"

namespace kaminpar::shm::lp {

// During balanced LP, every incoming move respects the destination capacity. Thus
// U[b] = max(initial weight, capacity) bounds each block even for an overloaded input.
// Moves conserve total weight, so no block can fall below U[b] minus the total slack.
[[nodiscard]] inline bool
minimums_implied_by_capacity(const PartitionedGraph &p_graph, const PartitionContext &p_ctx) {
  if (!p_ctx.has_min_block_weights()) {
    return true;
  }

  constexpr BlockWeight kMax = std::numeric_limits<BlockWeight>::max();
  BlockWeight slack = 0;
  BlockWeight limit = kMax;
  for (const BlockID b : p_graph.blocks()) {
    const BlockWeight weight = p_graph.block_weight(b);
    const BlockWeight upper = std::max(weight, p_ctx.max_block_weight(b));
    const BlockWeight lower = p_ctx.min_block_weight(b);
    if (lower > 0) {
      limit = std::min(limit, upper - lower);
    }

    // Every positive lower bound makes the limit strictly smaller than kMax.
    // Saturation is therefore exact even if the sum of capacities would overflow.
    slack += std::min(upper - weight, kMax - slack);
    if (slack > limit) {
      return false;
    }
  }
  return true;
}

class BalancedState {
public:
  void reset(
      PartitionedGraph &p_graph,
      const PartitionContext &p_ctx,
      const std::span<const NodeID> communities,
      const bool activate_all = true
  ) {
    _p_graph = &p_graph;
    _p_ctx = &p_ctx;
    _communities = communities;
    _check_source_minimum = !minimums_implied_by_capacity(p_graph, p_ctx);
    if (activate_all) {
      _active.reset(p_graph.n());
    } else {
      _active.reset_inactive(p_graph.n());
    }
  }

  [[nodiscard]] BlockID cluster(const NodeID u) const {
    return _p_graph->block(u);
  }

  [[nodiscard]] BlockWeight cluster_weight(const BlockID block) const {
    return _p_graph->block_weight(block);
  }

  [[nodiscard]] BlockWeight max_cluster_weight(const BlockID block) const {
    return _p_ctx->max_block_weight(block);
  }

  [[nodiscard]] BlockWeight min_cluster_weight(const BlockID block) const {
    return _p_ctx->min_block_weight(block);
  }

  [[nodiscard]] bool has_communities() const {
    return !_communities.empty();
  }

  [[nodiscard]] bool accepts_neighbor(const NodeID u, const NodeID v) const {
    return _communities.empty() || _communities[u] == _communities[v];
  }

  template <typename Graph>
  bool commit(
      const Graph &graph,
      const NodeID u,
      const BlockID from,
      const BlockID to,
      const NodeWeight u_weight
  ) {
    const BlockWeight minimum = _check_source_minimum ? min_cluster_weight(from) : 0;
    if (from == to ||
        !_p_graph->move_block_weight(from, to, u_weight, max_cluster_weight(to), minimum)) {
      return false;
    }

    _p_graph->set_block<false>(u, to);
    _active.activate_neighbors(graph, u, [this](const NodeID v) { return !_active.contains(v); });
    return true;
  }

  [[nodiscard]] bool is_active(const NodeID u) const {
    return _active.contains(u);
  }

  void deactivate(const NodeID u) {
    _active.deactivate(u);
  }

  void free() {
    _active.free();
    _p_graph = nullptr;
    _p_ctx = nullptr;
  }

private:
  PartitionedGraph *_p_graph = nullptr;
  const PartitionContext *_p_ctx = nullptr;
  bool _check_source_minimum = true;
  std::span<const NodeID> _communities;
  ActiveSet _active;
};

} // namespace kaminpar::shm::lp
