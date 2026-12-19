/*******************************************************************************
 * Node-level semantics for balanced label-propagation refinement.
 *
 * @file:   balanced_node_processor.h
 * @author: Daniel Seemaier
 ******************************************************************************/
#pragma once

#include <algorithm>

#include "kaminpar-shm/algorithms/label_propagation/balanced_selector.h"
#include "kaminpar-shm/algorithms/label_propagation/neighborhood_ratings.h"
#include "kaminpar-shm/algorithms/label_propagation/node_processing.h"
#include "kaminpar-shm/algorithms/label_propagation/rating_map_pool.h"

#include "kaminpar-common/random.h"

namespace kaminpar::shm::lp {

template <typename Graph> class BalancedNodeProcessor {
public:
  using RatingMaps = RatingMapPool<BlockID, EdgeWeight, adaptive_rating_map::SparseMap>;
  using RatingMap = typename RatingMaps::RatingMap;

  struct LocalWorker {
    RatingMap &ratings;
    ScalableVector<BlockID> &ties;
    Random &random;
    RoundStats &stats;
  };

  BalancedNodeProcessor(
      const Graph &graph,
      BalancedState &state,
      RatingMaps &rating_maps,
      RoundStatistics &statistics,
      const BlockID num_blocks
  )
      : _graph(graph),
        _state(state),
        _rating_maps(rating_maps),
        _statistics(statistics),
        _num_blocks(num_blocks),
        _selector(state) {}

  [[nodiscard]] bool should_stop() const {
    return false;
  }

  [[nodiscard]] bool should_visit(const NodeID u) const {
    return _state.is_active(u);
  }

  [[nodiscard]] bool should_stop(LocalWorker &, const NodeID) const {
    return false;
  }

  [[nodiscard]] LocalWorker make_local_worker(Random &random) {
    return {
        _rating_maps.local_ratings(),
        _rating_maps.local_ties(),
        random,
        _statistics.local(),
    };
  }

  void visit(const NodeID u, LocalWorker &local) {
    visit_impl<false>(u, local);
  }

  void visit_first_iter(const NodeID u, LocalWorker &local) {
    visit_impl<true>(u, local);
  }

  void finish_work_unit(LocalWorker &) {}

private:
  template <bool kFirstIteration> void visit_impl(const NodeID u, LocalWorker &local) {
    if (!_state.has_communities()) [[likely]] {
      visit_unrestricted<kFirstIteration>(u, local);
      return;
    }

    const NodeWeight u_weight = _graph.node_weight(u);
    const BlockID from = _state.cluster(u);
    const std::size_t upper_bound = std::min<BlockID>(_graph.degree(u), _num_blocks);
    const BlockID to = local.ratings.execute(upper_bound, [&](auto &ratings) {
      NeighborhoodRatings::accumulate(
          _graph,
          u,
          ratings,
          [&](const NodeID v) { return _state.cluster(v); },
          [&](const NodeID v) { return _state.accepts_neighbor(u, v); }
      );
      if constexpr (!kFirstIteration) {
        _state.deactivate(u);
      }
      const BlockID selected = _selector.select(from, u_weight, ratings, local.random, local.ties);
      ratings.clear();
      return selected;
    });

    if (to != from && _state.commit(_graph, u, from, to, u_weight)) {
      ++local.stats.moved;
    }
  }

  template <bool kFirstIteration> void visit_unrestricted(const NodeID u, LocalWorker &local) {
    const NodeID degree = _graph.degree(u);
    with_lp_row(_graph, u, degree, [&](const auto &row) {
      visit_row<kFirstIteration>(u, degree, local, row);
    });
  }

  template <bool kFirstIteration, typename Row>
  void visit_row(const NodeID u, const NodeID degree, LocalWorker &local, const Row &row) {
    const BlockID from = _state.cluster(u);
    // A strict majority of unit edges guarantees that no other block can win.
    const NodeID prefix_limit = _graph.is_edge_weighted() ? degree : degree / 2 + 1;
    bool boundary = false;
    row.adjacent_nodes(u, prefix_limit, [&](const NodeID v) {
      boundary = _state.cluster(v) != from;
      return boundary;
    });

    if (!boundary) {
      if constexpr (!kFirstIteration) {
        _state.deactivate(u);
      }
      return;
    }

    const NodeWeight u_weight = _graph.node_weight(u);
    const std::size_t upper_bound = std::min<NodeID>(degree, _num_blocks);
    const BlockID to = local.ratings.execute(upper_bound, [&](auto &ratings) {
      // Rescan the prefix on boundary nodes so that interior nodes never enter the rating map.
      const auto collect = [&](auto add_rating) {
        row.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight weight) {
          add_rating(_state.cluster(v), weight);
        });
      };

      if constexpr (requires { ratings.fast_accumulator(); }) {
        auto accumulator = ratings.fast_accumulator();
        collect([&](const BlockID block, const EdgeWeight weight) {
          accumulator.add(block, weight);
        });
      } else {
        collect([&](const BlockID block, const EdgeWeight weight) { ratings[block] += weight; });
      }

      if constexpr (!kFirstIteration) {
        _state.deactivate(u);
      }
      const BlockID selected = _selector.select(from, u_weight, ratings, local.random, local.ties);
      ratings.clear();
      return selected;
    });

    if (to != from && _state.commit(row, u, from, to, u_weight)) {
      ++local.stats.moved;
    }
  }

  const Graph &_graph;
  BalancedState &_state;
  RatingMaps &_rating_maps;
  RoundStatistics &_statistics;
  BlockID _num_blocks;
  BalancedSelector _selector;
};

} // namespace kaminpar::shm::lp
