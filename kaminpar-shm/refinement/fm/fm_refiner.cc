/*******************************************************************************
 * Parallel k-way FM refinement algorithm.
 *
 * @file:   fm_refiner.cc
 * @author: Daniel Seemaier
 * @date:   14.03.2023
 ******************************************************************************/
#include "kaminpar-shm/refinement/fm/fm_refiner.h"

#include <algorithm>
#include <mutex>

#include <tbb/concurrent_vector.h>
#include <tbb/task_arena.h>

#include "kaminpar-shm/context.h"
#include "kaminpar-shm/datastructures/partitioned_graph.h"
#include "kaminpar-shm/metrics.h"
#include "kaminpar-shm/refinement/catalog.h"
#include "kaminpar-shm/refinement/fm/batch_stats.h"
#include "kaminpar-shm/refinement/fm/border_nodes.h"
#include "kaminpar-shm/refinement/fm/general_stats.h"
#include "kaminpar-shm/refinement/fm/node_tracker.h"
#include "kaminpar-shm/refinement/fm/stopping_policies.h"
#include "kaminpar-shm/refinement/gains/on_the_fly_gain_cache.h"

#include "kaminpar-common/datastructures/shared_binary_heap.h"
#include "kaminpar-common/logger.h"
#include "kaminpar-common/timer.h"

// Optional gain cache variants.
#ifdef KAMINPAR_EXPERIMENTAL
#include "kaminpar-shm/refinement/gains/dense_gain_cache.h"
#include "kaminpar-shm/refinement/gains/hashing_gain_cache.h"
#endif

#include "kaminpar-shm/refinement/gains/compact_hashing_gain_cache.h"
#include "kaminpar-shm/refinement/gains/sparse_gain_cache.h"

namespace kaminpar::shm {

namespace {

SET_DEBUG(false);
SET_STATISTICS_FROM_GLOBAL();

} // namespace

namespace fm {

template <typename GainCache> struct SharedData {
  SharedData(FMParameters ctx, const NodeID preallocate_n, const BlockID preallocate_k)
      : node_tracker(preallocate_n),
        gain_cache(ctx.config.gain_cache_parameters(), preallocate_n, preallocate_k),
        border_nodes(gain_cache, node_tracker),
        shared_pq_handles(preallocate_n, SharedBinaryMaxHeap<EdgeWeight>::kInvalidID),
        target_blocks(preallocate_n, static_array::noinit) {}

  SharedData(const SharedData &) = delete;
  SharedData &operator=(const SharedData &) = delete;

  SharedData(SharedData &&) noexcept = delete;
  SharedData &operator=(SharedData &&) = delete;

  ~SharedData() {
    tbb::parallel_invoke(
        [&] { shared_pq_handles.free(); },
        [&] { target_blocks.free(); },
        [&] { node_tracker.free(); },
        [&] { gain_cache.free(); }
    );
  }

  NodeTracker node_tracker;
  GainCache gain_cache;
  BorderNodes<GainCache> border_nodes;
  StaticArray<std::size_t> shared_pq_handles;
  StaticArray<BlockID> target_blocks;
  GlobalStatistics stats;

  std::atomic<std::uint8_t> abort = 0;
  std::mutex commit_mutex;
};

template <typename Graph, typename GainCache> class LocalizedFMRefiner {
  using DeltaGainCache = typename GainCache::DeltaGainCache;

public:
  LocalizedFMRefiner(
      const int id,
      const PartitionContext &p_ctx,
      const KwayFMRefinementContext &fm_ctx,
      const Graph &graph,
      PartitionedGraph &p_graph,
      fm::SharedData<GainCache> &shared
  )
      : _id(id),
        _p_ctx(p_ctx),
        _fm_ctx(fm_ctx),
        _graph(graph),
        _p_graph(p_graph),
        _shared(shared),
        _d_graph(&_p_graph),
        _d_gain_cache(_shared.gain_cache, _d_graph),
        _block_pq(_p_graph.k()),
        _stopping_policy(_fm_ctx.alpha) {
    _stopping_policy.init(_graph.n());
    for ([[maybe_unused]] const BlockID b : _p_graph.blocks()) {
      _node_pqs.emplace_back(_graph.n(), _shared.shared_pq_handles.data());
    }
  }

  EdgeWeight run_batch() {
    using fm::NodeTracker;

    _seed_nodes.clear();
    _applied_moves.clear();

    // Statistics for this batch only, to be merged into the global stats
    fm::IterationStatistics stats;
    IFSTATS(stats(Statistic::NUM_BATCHES));

    // Poll seed nodes from the border node arrays
    _shared.border_nodes.poll(_fm_ctx.num_seed_nodes_for_fm(), _id, [&](const NodeID seed_node) {
      insert_into_node_pq(_p_graph, _shared.gain_cache, seed_node);
      _seed_nodes.push_back(seed_node);

      IFSTATS(stats(Statistic::NUM_TOUCHED_NODES));
    });

    // Keep track of the current (expected) gain to decide when to accept a delta partition
    EdgeWeight current_total_gain = 0;
    EdgeWeight best_total_gain = 0;

    int steps = 0;

    while (update_block_pq() && !_stopping_policy.should_stop() &&
           ((++steps %= 64) || !_shared.abort.load(std::memory_order_relaxed))) {
      const BlockID block_from = _block_pq.peek_id();
      KASSERT(block_from < _p_graph.k());

      const NodeID node = _node_pqs[block_from].peek_id();
      KASSERT(node < _graph.n());

      const EdgeWeight expected_gain = _node_pqs[block_from].peek_key();
      const auto [block_to, actual_gain] = find_best_gain(node);

      // If the gain got worse, reject the move and try again
      if (actual_gain < expected_gain) {
        _node_pqs[block_from].change_priority(node, actual_gain);
        _shared.target_blocks[node] = block_to;
        if (_node_pqs[block_from].peek_key() != _block_pq.key(block_from)) {
          _block_pq.change_priority(block_from, _node_pqs[block_from].peek_key());
        }

        IFSTATS(stats(Statistic::NUM_RECOMPUTED_GAINS));
        continue;
      }

      // Otherwise, we can remove the node from the PQ
      _node_pqs[block_from].pop();
      _shared.node_tracker.set(node, NodeTracker::MOVED_LOCALLY);
      IFSTATS(stats(Statistic::NUM_PQ_POPS));

      // Skip the move if there is no viable target block
      if (block_to == block_from) {
        continue;
      }

      // Accept the move if it preserves both block weight bounds.
      const NodeWeight node_weight = _graph.node_weight(node);
      if (_d_graph.block_weight(block_to) + node_weight <= _p_ctx.max_block_weight(block_to) &&
          _d_graph.block_weight(block_from) - node_weight >= _p_ctx.min_block_weight(block_from)) {
        current_total_gain += actual_gain;

        // If we found a new local minimum, apply the moves to the global
        // partition
        if (current_total_gain > best_total_gain) {
          // Local searches share the global block weights, so another batch may have used the
          // remaining weight of a source block since this batch checked it. Validate and commit
          // the complete delta together; its moves need not be feasible in their storage order.
          std::unique_lock commit_lock(_shared.commit_mutex, std::defer_lock);
          if (_p_ctx.has_min_block_weights()) {
            commit_lock.lock();
            if (!preserves_block_weight_bounds(block_from, block_to, node_weight)) {
              break;
            }
          }

          _p_graph.set_block(node, block_to);
          _shared.gain_cache.move(node, block_from, block_to);
          _shared.node_tracker.set(node, NodeTracker::MOVED_GLOBALLY);
          IFSTATS(stats(Statistic::NUM_COMMITTED_MOVES));

          _d_graph.for_each([&](const NodeID moved_node, const BlockID moved_to) {
            const BlockID moved_from = _p_graph.block(moved_node);

            // The order of the moves in the delta graph is not necessarily correct (depending on
            // whether the delta graph stores the moves in a vector of a hash table).
            // Thus, users of the _applied_moves vector may only depend on the order of moves that
            // found an improvement.
            if (_record_applied_moves) {
              _applied_moves.push_back(
                  fm::AppliedMove{
                      .node = moved_node,
                      .from = moved_from,
                      .improvement = false,
                  }
              );
            }

            _shared.gain_cache.move(moved_node, moved_from, moved_to);
            _shared.node_tracker.set(moved_node, NodeTracker::MOVED_GLOBALLY);
            _p_graph.set_block(moved_node, moved_to);
            IFSTATS(stats(Statistic::NUM_COMMITTED_MOVES));
          });

          if (_record_applied_moves) {
            _applied_moves.push_back(
                fm::AppliedMove{
                    .node = node,
                    .from = block_from,
                    .improvement = true,
                }
            );
          }

          // Flush local delta
          _d_graph.clear();
          _d_gain_cache.clear();
          _stopping_policy.reset();

          best_total_gain = current_total_gain;
        } else {
          // Perform local move
          _d_graph.set_block(node, block_to);
          _d_gain_cache.move(node, block_from, block_to);
          _stopping_policy.update(actual_gain);
        }

        _graph.adjacent_nodes(node, [&](const NodeID v) {
          const int owner = _shared.node_tracker.owner(v);
          if (owner == _id) {
            KASSERT(_node_pqs[_p_graph.block(v)].contains(v), "owned node not in PQ");
            IFSTATS(stats(Statistic::NUM_PQ_UPDATES));

            update_after_move(v, node, block_from, block_to);
          } else if (owner == NodeTracker::UNLOCKED && _shared.node_tracker.lock(v, _id)) {
            IFSTATS(stats(Statistic::NUM_PQ_INSERTS));
            IFSTATS(stats(Statistic::NUM_TOUCHED_NODES));

            insert_into_local_node_pq(v);
            _touched_nodes.push_back(v);
          }
        });
      }
    }

    // Flush local state for the nex tround
    for (auto &node_pq : _node_pqs) {
      node_pq.clear();
    }

    auto unlock_touched_node = [&](const NodeID node) {
      const int owner = _shared.node_tracker.owner(node);
      if (owner == NodeTracker::MOVED_LOCALLY) {
        if (_fm_ctx.unlock_locally_moved_nodes) {
          _shared.node_tracker.set(node, NodeTracker::UNLOCKED);
        } else {
          _shared.node_tracker.set(node, NodeTracker::MOVED_GLOBALLY);
        }
      } else if (owner == _id) {
        _shared.node_tracker.set(node, NodeTracker::UNLOCKED);
      }
    };

    // If we do not wish to unlock seed nodes, mark them as globally moved == locked for good
    for (const NodeID &seed_node : _seed_nodes) {
      if (!_fm_ctx.unlock_seed_nodes) {
        _shared.node_tracker.set(seed_node, NodeTracker::MOVED_GLOBALLY);
      } else {
        unlock_touched_node(seed_node);
      }
    }

    // Unlock all nodes that were touched but not moved, or nodes that were only moved in the
    // thread-local delta graph
    IFSTATS(stats(Statistic::NUM_DISCARDED_MOVES, _d_graph.size()));

    for (const NodeID touched_node : _touched_nodes) {
      unlock_touched_node(touched_node);
    }

    _block_pq.clear();
    _d_graph.clear();
    _d_gain_cache.clear();
    _stopping_policy.reset();
    _touched_nodes.clear();

    IFSTATS(_shared.stats.add(stats));
    return best_total_gain;
  }

  void enable_move_recording() {
    _record_applied_moves = true;
  }

  [[nodiscard]] const std::vector<fm::AppliedMove> &last_batch_moves() const {
    return _applied_moves;
  }

  [[nodiscard]] const std::vector<NodeID> &last_batch_seed_nodes() const {
    return _seed_nodes;
  }

private:
  // A successful commit clears both delta structures. Avoid hash lookups for zero deltas
  // along the common path, including the full target scan and neighbor priority updates.
  std::pair<BlockID, EdgeWeight> find_best_gain(const NodeID node) {
    return _d_graph.size() == 0 ? find_best_gain(_p_graph, _shared.gain_cache, node)
                                : find_best_gain(_d_graph, _d_gain_cache, node);
  }

  void insert_into_local_node_pq(const NodeID node) {
    if (_d_graph.size() == 0) {
      insert_into_node_pq(_p_graph, _shared.gain_cache, node);
    } else {
      insert_into_node_pq(_d_graph, _d_gain_cache, node);
    }
  }

  EdgeWeight current_gain(const NodeID node, const BlockID from, const BlockID to) {
    return _d_graph.size() == 0 ? _shared.gain_cache.gain(node, from, to)
                                : _d_gain_cache.gain(node, from, to);
  }

  std::pair<EdgeWeight, EdgeWeight>
  current_gain(const NodeID node, const BlockID from, const std::pair<BlockID, BlockID> targets) {
    return _d_graph.size() == 0 ? _shared.gain_cache.gain(node, from, targets)
                                : _d_gain_cache.gain(node, from, targets);
  }

  bool preserves_block_weight_bounds(
      const BlockID block_from, const BlockID block_to, const NodeWeight node_weight
  ) {
    auto preserves_weight = [&](const BlockID block) {
      const BlockWeight final_weight = _d_graph.block_weight(block) -
                                       (block == block_from ? node_weight : 0) +
                                       (block == block_to ? node_weight : 0);
      const BlockWeight current_weight = _p_graph.block_weight(block);
      return final_weight >= std::min(current_weight, _p_ctx.min_block_weight(block)) &&
             final_weight <= std::max(current_weight, _p_ctx.max_block_weight(block));
    };

    bool feasible = preserves_weight(block_from) && preserves_weight(block_to);
    _d_graph.for_each([&](const NodeID moved_node, const BlockID moved_to) {
      feasible &= preserves_weight(_p_graph.block(moved_node)) && preserves_weight(moved_to);
    });
    return feasible;
  }

  // Note: p_graph could be a PartitionedGraph or a DeltaPartitionedGraph. If it is a
  // PartitionedGraph, gain_cache will be of type GainCache; if it is a DeltaPartitionedGraph,
  // gain_cache will also be a DeltaGainCache.
  void insert_into_node_pq(const auto &p_graph, const auto &gain_cache, const NodeID u) {
    const BlockID block_u = p_graph.block(u);
    const auto [block_to, gain] = find_best_gain(p_graph, gain_cache, u);

    KASSERT(block_u < _node_pqs.size(), "block_u out of bounds");
    KASSERT(!_node_pqs[block_u].contains(u), "node already contained in PQ");

    _shared.target_blocks[u] = block_to;
    _node_pqs[block_u].push(u, gain);
  }

  void update_after_move(
      const NodeID node,
      [[maybe_unused]] const NodeID moved_node,
      const BlockID moved_from,
      const BlockID moved_to
  ) {
    const BlockID old_block = _p_graph.block(node);
    const BlockID old_target_block = _shared.target_blocks[node];

    if (moved_to == old_target_block) {
      // In this case, old_target_block got even better
      // We only need to consider other blocks if old_target_block is full now
      if (_d_graph.block_weight(old_target_block) + _d_graph.node_weight(node) <=
          _p_ctx.max_block_weight(old_target_block)) {
        _node_pqs[old_block].change_priority(node, current_gain(node, old_block, old_target_block));
      } else {
        const auto [new_target_block, new_gain] = find_best_gain(node);
        _shared.target_blocks[node] = new_target_block;
        _node_pqs[old_block].change_priority(node, new_gain);
      }
    } else if (moved_from == old_target_block) {
      // old_target_block go worse, thus have to re-consider all other blocks
      const auto [new_target_block, new_gain] = find_best_gain(node);
      _shared.target_blocks[node] = new_target_block;
      _node_pqs[old_block].change_priority(node, new_gain);
    } else if (moved_to == old_block) {
      KASSERT(moved_from != old_target_block);

      // Since we did not move from old_target_block, this block is still the
      // best and we can still move to that block
      _node_pqs[old_block].change_priority(node, current_gain(node, old_block, old_target_block));
    } else {
      // old_target_block OR moved_to is best
      const auto [gain_old_target_block, gain_moved_to] =
          current_gain(node, old_block, {old_target_block, moved_to});

      if (gain_moved_to > gain_old_target_block &&
          _d_graph.block_weight(moved_to) + _d_graph.node_weight(node) <=
              _p_ctx.max_block_weight(moved_to)) {
        _shared.target_blocks[node] = moved_to;
        _node_pqs[old_block].change_priority(node, gain_moved_to);
      } else {
        _node_pqs[old_block].change_priority(node, gain_old_target_block);
      }
    }
  }

  // Note: p_graph could be a PartitionedGraph or a DeltaPartitionedGraph. If it is a
  // PartitionedGraph, gain_cache will be of type GainCache; if it is a DeltaPartitionedGraph,
  // gain_cache will also be a DeltaGainCache.
  std::pair<BlockID, EdgeWeight>
  find_best_gain(const auto &p_graph, const auto &gain_cache, const NodeID u) {
    const BlockID from = p_graph.block(u);
    const NodeWeight weight = _graph.node_weight(u);

    if (p_graph.block_weight(from) - weight < _p_ctx.min_block_weight(from)) {
      return {from, std::numeric_limits<EdgeWeight>::min()};
    }

    // Since we use max heaps, it is OK to insert this value into the PQ
    EdgeWeight best_gain = std::numeric_limits<EdgeWeight>::min();
    BlockID best_target_block = from;
    NodeWeight best_target_block_weight_gap =
        _p_ctx.max_block_weight(from) - p_graph.block_weight(from);

    gain_cache.gains(u, from, [&](const BlockID to, auto &&compute_gain) {
      const NodeWeight target_block_weight = p_graph.block_weight(to) + weight;
      const NodeWeight max_block_weight = _p_ctx.max_block_weight(to);
      const NodeWeight block_weight_gap = max_block_weight - target_block_weight;
      if (block_weight_gap < std::min<EdgeWeight>(best_target_block_weight_gap, 0)) {
        return;
      }

      const EdgeWeight gain = compute_gain();
      if (gain > best_gain ||
          (gain == best_gain && block_weight_gap > best_target_block_weight_gap)) {
        best_gain = gain;
        best_target_block = to;
        best_target_block_weight_gap = block_weight_gap;
      }
    });

    const EdgeWeight actual_best_gain = [&] {
      if (best_target_block == from) {
        return std::numeric_limits<EdgeWeight>::min();
      } else {
        if constexpr (GainCache::kIteratesExactGains) {
          return best_gain;
        } else {
          return gain_cache.gain(u, from, best_target_block);
        }
      }
    }();

    return {best_target_block, actual_best_gain};
  }

  bool update_block_pq() {
    bool have_more_nodes = false;
    for (const BlockID block : _p_graph.blocks()) {
      if (!_node_pqs[block].empty()) {
        const EdgeWeight gain = _node_pqs[block].peek_key();
        _block_pq.push_or_change_priority(block, gain);
        have_more_nodes = true;
      } else if (_block_pq.contains(block)) {
        _block_pq.remove(block);
      }
    }
    return have_more_nodes;
  }

  // Unique worker ID
  int _id;

  const PartitionContext &_p_ctx;
  const KwayFMRefinementContext &_fm_ctx;

  // Shared data structures:
  const Graph &_graph;
  PartitionedGraph &_p_graph;
  fm::SharedData<GainCache> &_shared;

  // Thread-local data structures:
  DeltaPartitionedGraph _d_graph;
  DeltaGainCache _d_gain_cache;

  BinaryMaxHeap<EdgeWeight> _block_pq;
  std::vector<SharedBinaryMaxHeap<EdgeWeight>> _node_pqs;
  AdaptiveStoppingPolicy _stopping_policy;
  std::vector<NodeID> _touched_nodes;
  std::vector<NodeID> _seed_nodes;
  std::vector<fm::AppliedMove> _applied_moves;
  bool _record_applied_moves = false;
};

} // namespace fm

template <typename Graph, template <typename> typename GainCacheTemplate>
class FMRefinerCore : public Refiner {
  using GainCache = GainCacheTemplate<Graph>;

public:
  FMRefinerCore(FMParameters ctx) : _ctx(ctx), _fm_ctx(ctx.config) {}

  void initialize(const shm::Graph &graph) final {
    if (_uninitialized) {
      SCOPED_HEAP_PROFILER("FM Allocation");
      _shared =
          std::make_unique<fm::SharedData<GainCache>>(_ctx, graph.n(), _ctx.input_partition.k);
      _uninitialized = false;
    }
  }

  bool refine(PartitionedGraph &p_graph, const PartitionContext &p_ctx) final {
    SCOPED_HEAP_PROFILER("FM");
    SCOPED_TIMER("FM");

    const Graph &graph = as_concrete_graph<Graph>(p_graph.graph());

    TIMED_SCOPE("Initialize gain cache") {
      _shared->gain_cache.initialize(graph, p_graph);
    };

    const EdgeWeight initial_cut = metrics::edge_cut(p_graph);
    EdgeWeight cut_before_current_iteration = initial_cut;
    EdgeWeight total_expected_gain = 0;

    // Create thread-local workers numbered 1..P
    using Worker = fm::LocalizedFMRefiner<Graph, GainCache>;

    std::atomic<int> next_id = 0;
    tbb::enumerable_thread_specific<std::unique_ptr<Worker>> localized_fm_refiner_ets([&] {
      // It is important that worker IDs start at 1, otherwise the node
      // tracker won't work
      std::unique_ptr<Worker> localized_refiner =
          std::make_unique<Worker>(++next_id, p_ctx, _fm_ctx, graph, p_graph, *_shared);

      // If we want to evaluate the successful batches, record moves that are applied to the
      // global graph
      IF_STATSC(_fm_ctx.dbg_compute_batch_stats) {
        localized_refiner->enable_move_recording();
      }

      return localized_refiner;
    });

    fm::BatchStatsComputator batch_stats(p_graph);

    for (int iteration = 0; iteration < _fm_ctx.num_iterations; ++iteration) {
      // Gains of the current iterations
      tbb::enumerable_thread_specific<EdgeWeight> expected_gain_ets;

      // Find current border nodes
      START_TIMER("Initialize border nodes");
      _shared->border_nodes.init(p_graph); // also resets the NodeTracker
      _shared->border_nodes.shuffle();
      _shared->abort = 0;
      STOP_TIMER();

      DBG << "Starting FM iteration " << iteration << " with " << _shared->border_nodes.size()
          << " border nodes and " << _ctx.num_threads << " worker threads";

      // Start one worker per thread
      if (graph.n() == _ctx.input_partition.n) {
        START_TIMER("Localized searches, fine level");
      } else {
        START_TIMER("Localized searches, coarse level");
      }

      std::atomic<int> num_finished_workers = 0;

      tbb::parallel_for<int>(0, _ctx.num_threads, [&](int) {
        auto &expected_gain = expected_gain_ets.local();
        auto &localized_refiner = *localized_fm_refiner_ets.local();

        // The workers attempt to extract seed nodes from the border nodes
        // that are still available, continuing this process until there are
        // no more border nodes
        while (_shared->border_nodes.has_more()) {
          if (_fm_ctx.dbg_report_progress) {
            LLOG << " " << _shared->border_nodes.remaining();
          }

          const auto expected_batch_gain = localized_refiner.run_batch();
          expected_gain += expected_batch_gain;

          // Copies of the seed nodes and the moves are intentional: postpone actual stats
          // computation until after the FM iteration has finished
          IFSTATSC(
              _fm_ctx.dbg_compute_batch_stats && expected_batch_gain > 0,
              batch_stats.track(
                  localized_refiner.last_batch_seed_nodes(), localized_refiner.last_batch_moves()
              )
          );
        }

        if (++num_finished_workers >= _fm_ctx.minimal_parallelism) {
          _shared->abort = 1;
        }
      });
      STOP_TIMER();

      IFSTATSC(_fm_ctx.dbg_compute_batch_stats, batch_stats.next_iteration());

      const EdgeWeight expected_gain_of_this_iteration = expected_gain_ets.combine(std::plus{});
      total_expected_gain += expected_gain_of_this_iteration;

      const EdgeWeight current_cut =
          _fm_ctx.use_exact_abortion_threshold
              ? metrics::edge_cut(p_graph)
              : cut_before_current_iteration - expected_gain_of_this_iteration;

      const EdgeWeight abs_improvement_of_this_iteration =
          cut_before_current_iteration - current_cut;
      const double improvement_of_this_iteration =
          1.0 * abs_improvement_of_this_iteration / cut_before_current_iteration;
      if (1.0 - improvement_of_this_iteration > _fm_ctx.abortion_threshold) {
        break;
      }

      cut_before_current_iteration = current_cut;
      DBG << "Expected gain of iteration " << iteration << ": " << expected_gain_of_this_iteration
          << ", total expected gain so far: " << total_expected_gain;
      IFSTATS(_shared->stats.next_iteration());
    }

    IFSTATS(_shared->stats.print());
    IFSTATS(_shared->stats.reset());
    IFSTATS(_shared->gain_cache.print_statistics());
    IFSTATSC(_fm_ctx.dbg_compute_batch_stats, batch_stats.print());

    return total_expected_gain > 0;
  }

private:
  FMParameters _ctx;
  const KwayFMRefinementContext &_fm_ctx;

  bool _uninitialized = true;
  std::unique_ptr<fm::SharedData<GainCache>> _shared;
};
template <typename Graph>
std::unique_ptr<Refiner> create_fm_core(FMParameters ctx, const Graph &graph) {
  switch (ctx.config.gain_cache_strategy) {
  case GainCacheStrategy::AUTO:
    // Sparse levels spend more time maintaining a cache than rescanning their short rows.
    // Keep the caller's explicit cache selections unchanged.
    if (std::uint64_t{graph.m()} <= std::uint64_t{graph.n()} * 8) {
      return std::make_unique<FMRefinerCore<Graph, NormalOnTheFlyGainCache>>(ctx);
    }
    return std::make_unique<FMRefinerCore<Graph, NormalCompactHashingGainCache>>(ctx);

  case GainCacheStrategy::SPARSE:
    return std::make_unique<FMRefinerCore<Graph, NormalSparseGainCache>>(ctx);

  case GainCacheStrategy::ON_THE_FLY:
    return std::make_unique<FMRefinerCore<Graph, NormalOnTheFlyGainCache>>(ctx);

#ifdef KAMINPAR_EXPERIMENTAL
  case GainCacheStrategy::COMPACT_HASHING_LARGE_K:
    return std::make_unique<FMRefinerCore<Graph, LargeKCompactHashingGainCache>>(ctx);

  case GainCacheStrategy::SPARSE_LARGE_K:
    return std::make_unique<FMRefinerCore<Graph, LargeKSparseGainCache>>(ctx);

  case GainCacheStrategy::HASHING:
    return std::make_unique<FMRefinerCore<Graph, NormalHashingGainCache>>(ctx);

  case GainCacheStrategy::HASHING_LARGE_K:
    return std::make_unique<FMRefinerCore<Graph, LargeKHashingGainCache>>(ctx);

  case GainCacheStrategy::DENSE:
    return std::make_unique<FMRefinerCore<Graph, NormalDenseGainCache>>(ctx);

  case GainCacheStrategy::DENSE_LARGE_K:
    return std::make_unique<FMRefinerCore<Graph, LargeKDenseGainCache>>(ctx);

#endif // KAMINPAR_EXPERIMENTAL

  default:
    LOG_WARNING << "The selected gain cache strategy '"
                << stringify_enum(ctx.config.gain_cache_strategy)
                << "' is not available in this build. Rebuild with experimental features enabled.";
    LOG_WARNING << "Using the default gain cache strategy '"
                << stringify_enum(GainCacheStrategy::COMPACT_HASHING) << "' instead.";
    [[fallthrough]];

  case GainCacheStrategy::COMPACT_HASHING:
    return std::make_unique<FMRefinerCore<Graph, NormalCompactHashingGainCache>>(ctx);
  }
}

namespace fm {

std::unique_ptr<Refiner> create_fm_core(FMParameters ctx, const Graph &abstract_graph) {
  return reified(
      abstract_graph, [&]<typename Graph>(const Graph &graph) -> std::unique_ptr<Refiner> {
        return ::kaminpar::shm::create_fm_core<const Graph>(ctx, graph);
      }
  );
}

} // namespace fm

FMRefiner::FMRefiner(FMParameters input_ctx) : _ctx(input_ctx) {}
FMRefiner::~FMRefiner() = default;

std::string FMRefiner::name() const {
  return "FM";
}

void FMRefiner::initialize(const Graph &graph) {
  _core = fm::create_fm_core(_ctx, graph);
  _core->initialize(graph);
}

bool FMRefiner::refine(PartitionedGraph &p_graph, const PartitionContext &p_ctx) {
  return _core->refine(p_graph, p_ctx);
}

namespace {

void print_config(const RefinementContext &r_ctx, std::ostream &out) {
  if (r_ctx.includes_algorithm(RefinementAlgorithm::KWAY_FM) ||
      r_ctx.includes_algorithm(RefinementAlgorithm::UNCONSTRAINED_FM)) {
    out << "k-way FM:\n";
    out << "  Number of iterations:       " << r_ctx.kway_fm.num_iterations
        << " [or improvement drops below < " << 100.0 * (1.0 - r_ctx.kway_fm.abortion_threshold)
        << "%]\n";
    out << "  Number of seed nodes:       ";
    if (r_ctx.kway_fm.num_seed_nodes == 0) {
      out << "auto (FM: " << r_ctx.kway_fm.num_seed_nodes_for_fm()
          << ", UFM: 25 on sparse levels, 75 otherwise)\n";
    } else {
      out << r_ctx.kway_fm.num_seed_nodes << "\n";
    }
    out << "  Locking strategies:         seed nodes: "
        << (r_ctx.kway_fm.unlock_seed_nodes ? "unlock" : "lock") << ", locally moved nodes: "
        << (r_ctx.kway_fm.unlock_locally_moved_nodes ? "unlock" : "lock") << "\n";
    if (r_ctx.includes_algorithm(RefinementAlgorithm::UNCONSTRAINED_FM)) {
      out << "  Unconstrained iterations:   " << r_ctx.kway_fm.unconstrained_num_iterations << "\n";
      out << "  Unconstrained min gain:     " << 100.0 * r_ctx.kway_fm.unconstrained_min_improvement
          << "%\n";
      out << "  Unconstrained penalty:      " << r_ctx.kway_fm.unconstrained_penalty_min << " -> "
          << r_ctx.kway_fm.unconstrained_penalty_max << "\n";
    }
    out << "  Gain cache:                 " << r_ctx.kway_fm.gain_cache_strategy << "\n";
  }
}

} // namespace

constinit const RefinerComponent fm_refiner_component{
    .id = RefinementAlgorithm::KWAY_FM,
    .name = "fm",
    .aliases = {},
    .capabilities = {component::Storage::ANY, component::MinimumWeights::SUPPORTED, false},
    .make = [](RefinerInputs inputs) -> std::unique_ptr<Refiner> {
      return std::make_unique<FMRefiner>(
          FMParameters{inputs.config.kway_fm, inputs.partition, inputs.parallel.num_threads}
      );
    },
    .print_config = print_config,
};

} // namespace kaminpar::shm
