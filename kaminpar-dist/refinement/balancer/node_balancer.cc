/*******************************************************************************
 * Distributed balancing algorithm that moves individual nodes.
 *
 * @file:   node_balancer.cc
 * @author: Daniel Seemaier
 * @date:   12.04.2022
 ******************************************************************************/
#include "kaminpar-dist/refinement/balancer/node_balancer.h"

#include <cstdint>
#include <limits>
#include <type_traits>

#include "kaminpar-mpi/wrapper.h"

#include "kaminpar-dist/catalog.h"
#include "kaminpar-dist/context_io.h"
#include "kaminpar-dist/datastructures/distributed_partitioned_graph.h"
#include "kaminpar-dist/graphutils/communication.h"
#include "kaminpar-dist/logger.h"
#include "kaminpar-dist/metrics.h"
#include "kaminpar-dist/refinement/balancer/reductions.h"
#include "kaminpar-dist/refinement/balancer/weight_buckets.h"
#include "kaminpar-dist/refinement/gains/on_the_fly_gain_cache.h"
#include "kaminpar-dist/timer.h"

#ifdef KAMINPAR_EXPERIMENTAL
#include "kaminpar-dist/refinement/gains/compact_hashing_gain_cache.h"
#include "kaminpar-dist/refinement/gains/lazy_compact_hashing_gain_cache.h"
#endif // KAMINPAR_EXPERIMENTAL

#include "kaminpar-common/datastructures/addressable_dynamic_de_heap.h"
#include "kaminpar-common/datastructures/dynamic_binary_heap.h"
#include "kaminpar-common/datastructures/marker.h"
#include "kaminpar-common/random.h"

#define HEAVY assert::heavy

namespace kaminpar::dist {

namespace {

SET_STATISTICS_FROM_GLOBAL();
SET_DEBUG(false);

} // namespace

//
// Implementation
//

template <typename Graph, typename GainCache> class NodeBalancer : public GlobalRefiner {
  using DefaultGainCache = OnTheFlyGainCache<Graph>;

  struct Candidate {
    GlobalNodeID id;
    BlockID from;
    BlockID to;
    NodeWeight weight;
    double gain;
  };

public:
  NodeBalancer(
      const NodeBalancerContext &config,
      const BlockID input_k,
      DistributedPartitionedGraph &p_graph,
      const Graph &graph,
      const PartitionContext &p_ctx,
      GainCache &gain_cache
  )
      : _p_graph(p_graph),
        _graph(graph),
        _input_k(input_k),
        _nb_ctx(config),
        _p_ctx(p_ctx),
        _gain_cache(gain_cache),
        _pq(_graph.n(), p_graph.k()),
        _pq_weight(p_graph.k()),
        _marker(p_graph.n()),
        _buckets(
            p_graph, p_ctx, _nb_ctx.par_enable_positive_gain_buckets, _nb_ctx.par_gain_bucket_base
        ),
        _target_blocks(_graph.n()) {}

  NodeBalancer(const NodeBalancer &) = delete;
  NodeBalancer &operator=(const NodeBalancer &) = delete;

  NodeBalancer(NodeBalancer &&) noexcept = default;
  NodeBalancer &operator=(NodeBalancer &&) = delete;

  void initialize() final {
    TIMER_BARRIER(_graph.communicator());
    SCOPED_TIMER("Node balancer");

    TIMED_SCOPE("Initialize") {
      if (metrics::is_feasible(_p_graph, _p_ctx)) {
        return;
      }

      if (_nb_ctx.enable_parallel_balancing) {
        _buckets.initialize();
        _tmp_gains.resize(!_nb_ctx.par_update_pq_gains * _graph.n(), static_array::noinit);
      }

      reinit();
    };
  }

  bool refine() final {
    TIMER_BARRIER(_graph.communicator());
    SCOPED_TIMER("Node balancer");

    // Only balance the partition if it is infeasible
    if (metrics::is_feasible(_p_graph, _p_ctx)) {
      return false;
    }

    KASSERT(debug::validate_partition(_p_graph), "invalid partition before balancing", HEAVY);

    double previous_imbalance_distance =
        is_sequential_balancing_enabled() ? metrics::imbalance_l1(_p_graph, _p_ctx) : 0.0;

    for (int round = 0; round < _nb_ctx.max_num_rounds; round++) {
      TIMER_BARRIER(_graph.communicator());
      DBG0 << "Starting rebalancing round " << round << " of (at most) " << _nb_ctx.max_num_rounds;

      if (metrics::is_feasible(_p_graph, _p_ctx)) {
        DBG0 << "Partition is feasible ==> terminating";
        break;
      }

      if (is_sequential_balancing_enabled() && !perform_sequential_round()) {
        if (!_stalled) {
          DBG0 << "Sequential round stalled: switch to stalled mode";
          switch_to_stalled();
          continue;
        } else {
          DBG0 << "Terminated by sequential round";
          break;
        }
      }

      if (is_parallel_balancing_enabled()) {
        const double current_imbalance_distance = metrics::imbalance_l1(_p_graph, _p_ctx);
        const double seq_rebalance_rate =
            (previous_imbalance_distance - current_imbalance_distance) /
            previous_imbalance_distance;

        DBG0 << "Sequential rebalancing changed imbalance: " << previous_imbalance_distance
             << " --> " << current_imbalance_distance << " = by " << seq_rebalance_rate
             << "; threshold: " << _nb_ctx.par_threshold;

        if (seq_rebalance_rate < _nb_ctx.par_threshold || !is_sequential_balancing_enabled()) {
          if (!perform_parallel_round(round)) {
            DBG0 << "Parallel round stalled: switch to stalled mode";
            switch_to_stalled();
            continue;
          }

          const double next_imbalance_distance = metrics::imbalance_l1(_p_graph, _p_ctx);
          [[maybe_unused]] const double par_rebalance_rate =
              (current_imbalance_distance - next_imbalance_distance) / current_imbalance_distance;
          DBG0 << "Parallel rebalancing changed imbalance: " << current_imbalance_distance
               << " --> " << next_imbalance_distance << " = by " << par_rebalance_rate;

          if (current_imbalance_distance == next_imbalance_distance) {
            DBG0 << "Parallel round stalled: switch to stalled mode";
            switch_to_stalled();
            // no continue -> update previous_imbalance_distance
          }

          previous_imbalance_distance = next_imbalance_distance;
        } else {
          previous_imbalance_distance = current_imbalance_distance;
        }
      }

      KASSERT(
          debug::validate_partition(_p_graph), "invalid partition after balancing round", HEAVY
      );
    }

    KASSERT(debug::validate_partition(_p_graph), "invalid partition after balancing", HEAVY);
    return false;
  }

private:
  // These phases must finish before any partition labels or block weights are changed.
  template <typename Phase> void with_read_only_gain_queries(Phase &&phase) {
    if constexpr (std::is_same_v<GainCache, DefaultGainCache>) {
      if (!_graph.is_node_weighted() &&
          _p_graph.k() <= std::numeric_limits<std::uint64_t>::digits) {
        std::uint64_t blocks = 0;
        bool valid = true;
        for (const BlockID block : _p_graph.blocks()) {
          const BlockWeight weight = _p_graph.block_weight(block);
          if (weight == std::numeric_limits<BlockWeight>::max()) {
            valid = false;
            break;
          }
          if (weight + NodeWeight{1} <= _p_ctx.max_block_weight(block)) {
            blocks |= std::uint64_t{1} << block;
          }
        }
        if (valid) {
          phase([&](const NodeID u) {
            return gain_cache().compute_max_gainer_for_blocks(u, blocks);
          });
          return;
        }
      }
    }

    phase([&](const NodeID u) { return gain_cache().compute_max_gainer(u, _p_ctx); });
  }

  void reinit() {
    // Only initialize the balancer is the partition is actually imbalanced
    if (metrics::is_feasible(_p_graph, _p_ctx)) {
      return;
    }

    // Allocate _marker memory
    _marker.reset();
    if (_marker.capacity() < _graph.n()) {
      _marker.resize(_graph.n());
    }

    // Allocate helper PQs
    tbb::enumerable_thread_specific<std::vector<DynamicBinaryMinHeap<NodeID, double>>> local_pq_ets{
        [&] { return std::vector<DynamicBinaryMinHeap<NodeID, double>>(_p_graph.k()); }
    };
    tbb::enumerable_thread_specific<std::vector<NodeWeight>> local_pq_weight_ets{[&] {
      return std::vector<NodeWeight>(_p_graph.k());
    }};

    // Build thread-local PQs: one PQ for each thread and block, each PQ for block
    // b has at most roughly |overload[b]| weight
    with_read_only_gain_queries([&](auto &&compute_max_gainer) {
      tbb::parallel_for(static_cast<NodeID>(0), _graph.n(), [&](const NodeID u) {
        if (_graph.degree(u) > _nb_ctx.par_high_degree_insertion_threshold) {
          return;
        }

        auto &pq = local_pq_ets.local();
        auto &pq_weight = local_pq_weight_ets.local();

        const BlockID from = _p_graph.block(u);
        const BlockWeight overload = block_overload(from);

        if (overload > 0) { // Node in overloaded block
          const auto max_gainer = compute_max_gainer(u);

          const double rel_gain = max_gainer.relative_gain();
          _target_blocks[u] = max_gainer.block;

          const bool need_more_nodes = (pq_weight[from] < overload);
          if (need_more_nodes || pq[from].empty() || rel_gain > pq[from].peek_key()) {
            if (!need_more_nodes) {
              const NodeWeight u_weight = _graph.node_weight(u);
              const NodeWeight min_weight = _graph.node_weight(pq[from].peek_id());
              if (pq_weight[from] + u_weight - min_weight >= overload) {
                pq[from].pop();
              }
            }
            pq[from].push(u, rel_gain);
            _marker.set(u);
          }
        }
      });
    });

    // Build global PQ: one PQ per block, block-level parallelism
    _pq.clear();
    if (_pq.capacity() < _graph.n()) {
      _pq = AddressableDynamicBinaryMinMaxForest<NodeID, double>(_graph.n(), _input_k);
    }

    _p_graph.pfor_blocks([&](const BlockID block) {
      _pq_weight[block] = 0;

      for (auto &pq : local_pq_ets) {
        for (const auto &[u, rel_gain] : pq[block].elements()) {
          try_pq_insertion(block, u, _graph.node_weight(u), rel_gain);
        }
      }
    });

    _stalled = false;
  }

  bool is_sequential_balancing_enabled() const {
    return _stalled || _nb_ctx.enable_sequential_balancing;
  }
  bool is_parallel_balancing_enabled() const {
    return !_stalled && _nb_ctx.enable_parallel_balancing;
  }

  bool perform_sequential_round() {
    TIMER_BARRIER(_graph.communicator());
    SCOPED_TIMER("Sequential round");

    const PEID rank = mpi::get_comm_rank(_graph.communicator());

    START_TIMER("Pick and reduce move candidates");
    auto candidates = reduce_candidates(
        pick_sequential_candidates(), _nb_ctx.seq_num_nodes_per_block, _p_graph, _p_ctx
    );
    STOP_TIMER();

    TIMER_BARRIER(_graph.communicator());
    START_TIMER("Perform moves on root PE");
    if (rank == 0) {
      // Move nodes that already have a target block
      for (const auto &move : candidates) {
        if (move.from != move.to) {
          perform_move(move, true);
        }
      }

      // Move nodes that do not have a target block
      BlockID cur = 0;
      for (auto &candidate : candidates) {
        auto &[node, from, to, weight, rel_gain] = candidate;

        if (from == to) {
          // Look for next block that can take node
          while (cur == from ||
                 _p_graph.block_weight(cur) + weight > _p_ctx.max_block_weight(cur)) {
            ++cur;
            if (cur >= _p_ctx.k) {
              cur = 0;
            }
          }

          to = cur;
          perform_move(candidate, true);
        }
      }
    }
    STOP_TIMER();

    // Broadcast winners
    TIMER_BARRIER(_graph.communicator());
    START_TIMER("Broadcast winners");
    const std::size_t num_winners = mpi::bcast(candidates.size(), 0, _graph.communicator());
    candidates.resize(num_winners);
    mpi::bcast(candidates.data(), num_winners, 0, _graph.communicator());
    STOP_TIMER();

    TIMER_BARRIER(_graph.communicator());
    START_TIMER("Perform moves");
    if (rank != 0) {
      perform_moves(candidates, true);
    }
    STOP_TIMER();
    TIMER_BARRIER(_graph.communicator());

    KASSERT(debug::validate_partition(_p_graph), "balancer produced invalid partition", HEAVY);

    return num_winners > 0;
  }

  std::vector<Candidate> pick_sequential_candidates() {
    std::vector<Candidate> candidates;

    for (const BlockID from : _p_graph.blocks()) {
      if (block_overload(from) == 0) {
        continue;
      }

      // Fetch up to `num_nodes_per_block` move candidates from the PQ,
      // but keep them in the PQ, since they might not get moved
      NodeID num = 0;
      for (num = 0; num < _nb_ctx.seq_num_nodes_per_block; ++num) {
        if (_pq.empty(from)) {
          break;
        }

        const NodeID u = _pq.peek_max_id(from);
        const double relative_gain = _pq.peek_max_key(from);
        const NodeWeight u_weight = _graph.node_weight(u);
        _pq.pop_max(from);
        _pq_weight[from] -= u_weight;

        const auto max_gainer = gain_cache().compute_max_gainer(u, _p_ctx);

        const double actual_relative_gain = max_gainer.relative_gain();
        const BlockID to = max_gainer.block;
        _target_blocks[u] = to;

        if (relative_gain == actual_relative_gain) {
          Candidate candidate{
              _graph.local_to_global_node(u), from, to, u_weight, actual_relative_gain
          };
          candidates.push_back(candidate);
        } else {
          try_pq_insertion(from, u, u_weight, actual_relative_gain);
          --num; // Retry
        }
      }

      for (NodeID rnum = 0; rnum < num; ++rnum) {
        KASSERT(candidates.size() > rnum);
        const auto &candidate = candidates[candidates.size() - rnum - 1];
        _pq.push(from, _graph.global_to_local_node(candidate.id), candidate.gain);
        _pq_weight[from] += candidate.weight;
      }
    }

    return candidates;
  }

  void perform_moves(const std::vector<Candidate> &moves, bool update_block_weights) {
    for (const auto &move : moves) {
      perform_move(move, update_block_weights);
    }
  }

  void perform_move(const Candidate &move, bool update_block_weights) {
    const auto &[node, from, to, weight, rel_gain] = move;

    if (from == to) { // Should only happen on root
      KASSERT(mpi::get_comm_rank(_graph.communicator()) == 0);
      return;
    }

    if (_graph.contains_global_node(node)) {
      const NodeID u = _graph.global_to_local_node(node);

      if (_graph.is_owned_global_node(node)) { // Move node on this PE
        KASSERT(u < _graph.n());
        KASSERT(_pq.contains(u));

        _pq.remove(from, u);
        _pq_weight[from] -= weight;

        // Activate neighbors
        _graph.adjacent_nodes(u, [&, from = from](const NodeID v) {
          if (!_graph.is_owned_node(v)) {
            return;
          }

          if (!_marker.get(v) && _p_graph.block(v) == from) {
            try_pq_insertion(from, v);
            _marker.set(v);
          }
        });
      }

      gain_cache().move(u, from, to);

      if (update_block_weights) {
        _p_graph.set_block(u, to);
      } else {
        _p_graph.set_block<false>(u, to);
      }
    } else if (update_block_weights) { // Only update block weight
      _p_graph.set_block_weight(from, _p_graph.block_weight(from) - weight);
      _p_graph.set_block_weight(to, _p_graph.block_weight(to) + weight);
    }
  }

  BlockWeight block_overload(BlockID b) const {
    static_assert(
        std::numeric_limits<BlockWeight>::is_signed,
        "This must be changed when using an unsigned data type for "
        "block weights!"
    );
    KASSERT(b < _p_graph.k());
    return std::max<BlockWeight>(0, _p_graph.block_weight(b) - _p_ctx.max_block_weight(b));
  }

  BlockWeight block_underload(BlockID b) const {
    static_assert(
        std::numeric_limits<BlockWeight>::is_signed,
        "This must be changed when using an unsigned data type for "
        "block weights!"
    );
    KASSERT(b < _p_graph.k());
    return std::max<BlockWeight>(0, _p_ctx.max_block_weight(b) - _p_graph.block_weight(b));
  }

  bool try_pq_insertion(BlockID b_u, NodeID u) {
    KASSERT(b_u == _p_graph.block(u));

    if (_graph.degree(u) > _nb_ctx.par_high_degree_insertion_threshold) {
      return false;
    }

    const auto max_gainer = gain_cache().compute_max_gainer(u, _p_ctx);

    _target_blocks[u] = max_gainer.block;
    return try_pq_insertion(b_u, u, _graph.node_weight(u), max_gainer.relative_gain());
  }

  bool try_pq_insertion(BlockID b_u, NodeID u, NodeWeight u_weight, double rel_gain) {
    KASSERT(u_weight == _graph.node_weight(u));
    KASSERT(b_u == _p_graph.block(u));

    if (_graph.degree(u) > _nb_ctx.par_high_degree_insertion_threshold) {
      return false;
    }

    if (_pq_weight[b_u] < block_overload(b_u) || _pq.empty(b_u) ||
        rel_gain > _pq.peek_min_key(b_u)) {
      _pq.push(b_u, u, rel_gain);
      _pq_weight[b_u] += u_weight;

      if (rel_gain > _pq.peek_min_key(b_u)) {
        const NodeID min_node = _pq.peek_min_id(b_u);
        const NodeWeight min_weight = _p_graph.node_weight(min_node);
        if (_pq_weight[b_u] - min_weight >= block_overload(b_u)) {
          _pq.pop_min(b_u);
          _pq_weight[b_u] -= min_weight;
        }
      }

      return true;
    }

    return false;
  }

  bool perform_parallel_round(int round) {
    TIMER_BARRIER(_graph.communicator());
    SCOPED_TIMER("Parallel round");

    // Postpone PQ updates until after the iteration
    std::vector<std::tuple<BlockID, NodeID, double>> pq_updates;

    START_TIMER("Computing weight buckets");
    with_read_only_gain_queries([&](auto &&compute_max_gainer) {
      _buckets.clear();
      for (const BlockID from : _p_graph.blocks()) {
        for (const auto &[node, pq_gain] : _pq.elements(from)) {
          KASSERT(_p_graph.block(node) == from);

          // For high-degree nodes, assume that the PQ gain is up-to-date and skip recomputation
          if (_graph.degree(node) > _nb_ctx.par_high_degree_update_thresold &&
              ((round + 1) % _nb_ctx.par_high_degree_update_interval) == 0) {
            _buckets.add(from, _graph.node_weight(node), pq_gain);
            if (!_nb_ctx.par_update_pq_gains) {
              _tmp_gains[node] = pq_gain;
            }
            continue;
          }

          // For low-degree nodes, recalculate gain and update PQ
          const auto max_gainer = compute_max_gainer(node);

          const double actual_gain = max_gainer.relative_gain();
          const BlockID to = max_gainer.block;

          if (_nb_ctx.par_update_pq_gains && pq_gain != actual_gain) {
            pq_updates.emplace_back(from, node, actual_gain);
          } else if (!_nb_ctx.par_update_pq_gains) {
            _tmp_gains[node] = actual_gain;
          }

          _buckets.add(from, _graph.node_weight(node), actual_gain);
          _target_blocks[node] = to;
        }
      }
    });
    STOP_TIMER();
    TIMER_BARRIER(_graph.communicator());

    START_TIMER("Apply PQ updates");
    for (const auto &[from, node, gain] : pq_updates) {
      _pq.change_priority(from, node, gain);
    }
    STOP_TIMER();
    TIMER_BARRIER(_graph.communicator());

    START_TIMER("Computing cut-off buckets");
    const auto &cutoff_buckets =
        _buckets.compute_cutoff_buckets(reduce_buckets_mpireduce(_buckets, _p_graph));
    STOP_TIMER();
    TIMER_BARRIER(_graph.communicator());

    // Find move candidates
    std::vector<Candidate> candidates;
    std::vector<BlockWeight> block_weight_deltas_to(_p_graph.k());
    std::vector<BlockWeight> block_weight_deltas_from(_p_graph.k());

    START_TIMER("Find move candidates");
    for (const BlockID from : _p_graph.blocks()) {
      for (const auto &pq_element : _pq.elements(from)) {
        const NodeID &node = pq_element.id;
        const double &gain = (_nb_ctx.par_update_pq_gains ? pq_element.key : _tmp_gains[node]);

        if (block_overload(from) <= block_weight_deltas_from[from]) {
          break;
        }

        const BlockID to = _target_blocks[node];
        const auto bucket = _buckets.compute_bucket(gain);

        KASSERT(
            [&] {
              const auto max_gainer = gain_cache().compute_max_gainer(node, _p_ctx);

              if (gain != max_gainer.relative_gain()) {
                LOG_WARNING << "bad relative gain for node " << node << ": " << gain
                            << " != " << max_gainer.relative_gain();
                return false;
              }
              // Skip check: does not work when using the randomized gain calculator
              /*if (to != max_gainer.block) {
                LOG_WARNING << "bad target block for node " << node << ": " << to
                            << " != " << max_gainer.block;
                return false;
              }*/
              return true;
            }(),
            "inconsistent PQ gains",
            HEAVY
        );

        if (!_nb_ctx.par_partial_buckets || bucket < cutoff_buckets[from]) {
          Candidate candidate = {
              .id = _graph.local_to_global_node(node),
              .from = from,
              .to = to,
              .weight = _graph.node_weight(node),
              .gain = gain,
          };

          if (candidate.from == candidate.to) {
            [[maybe_unused]] const bool reassigned =
                assign_feasible_target_block(candidate, block_weight_deltas_to);
            KASSERT(
                reassigned,
                "could not find a feasible target block for node "
                    << candidate.id << ", weight " << candidate.weight << ", deltas: ["
                    << block_weight_deltas_to << "]"
                    << ", block weights: "
                    << std::vector<BlockWeight>(
                           _p_graph.block_weights().begin(), _p_graph.block_weights().end()
                       )
            );
          }

          block_weight_deltas_to[candidate.to] += candidate.weight;
          block_weight_deltas_from[candidate.from] += candidate.weight;
          candidates.push_back(candidate);
        }
      }
    }
    STOP_TIMER();
    TIMER_BARRIER(_graph.communicator());

    // Compute total weight to each block
    START_TIMER("Allreduce weight to block");
    MPI_Allreduce(
        MPI_IN_PLACE,
        block_weight_deltas_to.data(),
        asserting_cast<int>(_p_graph.k()),
        mpi::type::get<BlockWeight>(),
        MPI_SUM,
        _graph.communicator()
    );
    STOP_TIMER();

    // Perform moves
    START_TIMER("Attempt to move candidates");
    Random &rand = Random::instance();

    std::size_t num_rejected_candidates;
    std::vector<BlockWeight> actual_block_weight_deltas;
    bool balanced_moves = false;

    for (int attempt = 0;
         !balanced_moves && attempt < std::max<int>(1, _nb_ctx.par_num_dicing_attempts);
         ++attempt) {
      num_rejected_candidates = 0;
      actual_block_weight_deltas.clear();
      actual_block_weight_deltas.resize(_p_graph.k());

      for (std::size_t i = 0; i < candidates.size() - num_rejected_candidates; ++i) {
        const auto &candidate = candidates[i];
        const double probability =
            1.0 * block_underload(candidate.to) / block_weight_deltas_to[candidate.to];
        if (rand.random_bool(probability)) {
          actual_block_weight_deltas[candidate.to] += candidate.weight;
          actual_block_weight_deltas[candidate.from] -= candidate.weight;
        } else {
          ++num_rejected_candidates;
          std::swap(candidates[i], candidates[candidates.size() - num_rejected_candidates]);
          --i;
        }
      }

      MPI_Allreduce(
          MPI_IN_PLACE,
          actual_block_weight_deltas.data(),
          asserting_cast<int>(actual_block_weight_deltas.size()),
          mpi::type::get<BlockWeight>(),
          MPI_SUM,
          _graph.communicator()
      );

      // Check that the moves do not overload a previously non-overloaded block
      balanced_moves = true;
      for (const BlockID block : _p_graph.blocks()) {
        if (block_overload(block) == 0 &&
            block_underload(block) < actual_block_weight_deltas[block]) {
          balanced_moves = false;
          break;
        }
      }
    }
    STOP_TIMER();
    TIMER_BARRIER(_graph.communicator());

    if (balanced_moves || _nb_ctx.par_accept_imbalanced_moves) {
      for (const BlockID block : _p_graph.blocks()) {
        _p_graph.set_block_weight(
            block, _p_graph.block_weight(block) + actual_block_weight_deltas[block]
        );
      }

      candidates.resize(candidates.size() - num_rejected_candidates);

      START_TIMER("Perform moves");
      perform_moves(candidates, false);
      STOP_TIMER();
      TIMER_BARRIER(_graph.communicator());

      TIMED_SCOPE("Synchronize partition state after fast rebalance round") {
        struct Message {
          NodeID node;
          BlockID block;
        };

        mpi::graph::sparse_alltoall_interface_to_pe_custom_range<Message>(
            _graph,
            0,
            candidates.size(),
            [&](const NodeID i) -> NodeID { return _graph.global_to_local_node(candidates[i].id); },
            [&](NodeID) -> bool { return true; },
            [&](const NodeID u) -> Message { return {.node = u, .block = _p_graph.block(u)}; },
            [&](const auto &recv_buffer, const PEID pe) {
              tbb::parallel_for<std::size_t>(0, recv_buffer.size(), [&](const std::size_t i) {
                const auto [their_lnode, to] = recv_buffer[i];
                const NodeID lnode = _graph.map_remote_node(their_lnode, pe);
                const BlockID from = _p_graph.block(lnode);

                gain_cache().move(lnode, from, to);
                _p_graph.set_block<false>(lnode, to);
              });
            }
        );
      };

      TIMER_BARRIER(_graph.communicator());
      return true;
    }

    // Parallel rebalancing stalled
    return false;
  }

  bool
  assign_feasible_target_block(Candidate &candidate, const std::vector<BlockWeight> &deltas) const {
    do {
      ++candidate.to;
      if (candidate.to == _p_ctx.k) {
        candidate.to = 0;
      }
    } while (candidate.from != candidate.to &&
             block_underload(candidate.to) < candidate.weight + deltas[candidate.to]);

    return candidate.from != candidate.to;
  }

  void switch_to_stalled() {
    TIMER_BARRIER(_graph.communicator());

    _stalled = true;

    // Reinit the balancer to fix blocks that were not overloaded in the beginning, but are
    // overloaded now due to imbalanced parallel moves
    START_TIMER("Reinitialize");
    reinit();
    STOP_TIMER();
    TIMER_BARRIER(_graph.communicator());
  }

  GainCache &gain_cache() {
    return _gain_cache;
  }

  DistributedPartitionedGraph &_p_graph;
  const Graph &_graph;

  BlockID _input_k;
  const NodeBalancerContext &_nb_ctx;
  const PartitionContext &_p_ctx;
  GainCache &_gain_cache;

  AddressableDynamicBinaryMinMaxForest<NodeID, double> _pq;
  std::vector<BlockWeight> _pq_weight;
  Marker<1, std::uint8_t> _marker;

  Buckets _buckets;

  bool _stalled = false;

  StaticArray<BlockID> _target_blocks;
  StaticArray<double> _tmp_gains;
};

//
// Public interface
//

NodeBalancerFactory::NodeBalancerFactory(const NodeBalancerContext &config, const BlockID input_k)
    : _config(config),
      _input_k(input_k) {}

std::unique_ptr<GlobalRefiner>
NodeBalancerFactory::create(DistributedPartitionedGraph &p_graph, const PartitionContext &p_ctx) {
  return p_graph.graph().reified(
      [&]<typename Graph>(const Graph &graph) -> std::unique_ptr<GlobalRefiner> {
        using GainCache = OnTheFlyGainCache<Graph>;

        _gain_cache.emplace<GainCache>(_input_k);
        std::get<GainCache>(_gain_cache).init(graph, p_graph);

        return std::make_unique<NodeBalancer<Graph, GainCache>>(
            _config, _input_k, p_graph, graph, p_ctx, std::get<GainCache>(_gain_cache)
        );
      }
  );
}

template <typename GainCache>
NodeBalancerWithDecoupledGainCacheFactory<GainCache>::NodeBalancerWithDecoupledGainCacheFactory(
    const NodeBalancerContext &config, const BlockID input_k, GainCache &gain_cache
)
    : _config(config),
      _input_k(input_k),
      _gain_cache(gain_cache) {}

template <typename GainCache>
std::unique_ptr<GlobalRefiner> NodeBalancerWithDecoupledGainCacheFactory<GainCache>::create(
    DistributedPartitionedGraph &p_graph, const PartitionContext &p_ctx
) {
  return p_graph.graph().reified(
      [&]<typename Graph>(const Graph &graph) -> std::unique_ptr<GlobalRefiner> {
        return std::make_unique<NodeBalancer<Graph, GainCache>>(
            _config, _input_k, p_graph, graph, p_ctx, _gain_cache
        );
      }
  );
}

template class NodeBalancerWithDecoupledGainCacheFactory<OnTheFlyGainCache<DistributedCSRGraph>>;

#ifdef KAMINPAR_EXPERIMENTAL
template class NodeBalancerWithDecoupledGainCacheFactory<
    CompactHashingGainCache<DistributedCSRGraph>>;

template class NodeBalancerWithDecoupledGainCacheFactory<
    LazyCompactHashingGainCache<DistributedCSRGraph>>;
#endif // KAMINPAR_EXPERIMENTAL

namespace {

void print_config(const RefinementContext &ctx, const ParallelContext &, std::ostream &out) {
  if (ctx.includes_algorithm(RefinementAlgorithm::HYBRID_NODE_BALANCER) ||
      (ctx.includes_algorithm(RefinementAlgorithm::JET_REFINER) &&
       ctx.jet.balancing_algorithm == RefinementAlgorithm::HYBRID_NODE_BALANCER)) {
    out << "Node balancer:                " << RefinementAlgorithm::HYBRID_NODE_BALANCER << "\n";
    out << "  Number of rounds:           " << ctx.node_balancer.max_num_rounds << "\n";
    out << "  Sequential balancing:       "
        << (ctx.node_balancer.enable_sequential_balancing ? "enabled" : "disabled") << "\n";
    if (ctx.node_balancer.enable_sequential_balancing) {
      out << "    Nodes per block:          " << ctx.node_balancer.seq_num_nodes_per_block << "\n";
    }
    out << "  Parallel balancing:         "
        << (ctx.node_balancer.enable_parallel_balancing ? "enabled" : "disabled") << "\n";
    if (ctx.node_balancer.enable_parallel_balancing) {
      out << "    Threshold:                " << ctx.node_balancer.par_threshold << "\n";
      out << "    # of dicing attempts:     " << ctx.node_balancer.par_num_dicing_attempts
          << " --> " << (ctx.node_balancer.par_accept_imbalanced_moves ? "accept" : "reject")
          << "\n";
      out << "    Gain buckets:             base " << ctx.node_balancer.par_gain_bucket_base
          << ", positive gain buckets: "
          << (ctx.node_balancer.par_enable_positive_gain_buckets ? "yes" : "no") << "\n";
      out << "    Partial buckets:          "
          << (ctx.node_balancer.par_partial_buckets ? "yes" : "no") << "\n";
      out << "    Update PQ during build:   "
          << (ctx.node_balancer.par_update_pq_gains ? "yes" : "no") << "\n";
      out << "    High degree thresholds:   insertions = "
          << ctx.node_balancer.par_high_degree_insertion_threshold
          << ", updates = " << ctx.node_balancer.par_high_degree_update_thresold
          << " [interval: " << ctx.node_balancer.par_high_degree_update_interval << "]\n";
    }
  }
}

} // namespace

constinit const RefinerComponent node_balancer_component{
    .id = RefinementAlgorithm::HYBRID_NODE_BALANCER,
    .name = "hybrid-node-balancer",
    .aliases = {"nb"},
    .capabilities =
        {.storage = component::Storage::CSR | component::Storage::COMPRESSED,
         .minimum_weights = component::MinimumWeights::UNSUPPORTED,
         .restricted_communities = false},
    .description = "Hybrid node balancer",
    .accepts_external_gain_cache = true,
    .make = [](const Context &ctx) -> std::unique_ptr<GlobalRefinerFactory> {
      return std::make_unique<NodeBalancerFactory>(ctx.refinement.node_balancer, ctx.partition.k);
    },
    .print_config = print_config
};

} // namespace kaminpar::dist
