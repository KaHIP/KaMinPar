/*******************************************************************************
 * Parallel unconstrained k-way FM refinement algorithm.
 *
 * @file:   unconstrained_fm_refiner.cc
 * @author: Daniel Seemaier
 * @date:   20.05.2026
 ******************************************************************************/
#include "kaminpar-shm/refinement/fm/unconstrained_fm_refiner.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <vector>

#include <tbb/concurrent_vector.h>
#include <tbb/task_arena.h>

#include "kaminpar-shm/context.h"
#include "kaminpar-shm/datastructures/graph.h"
#include "kaminpar-shm/datastructures/partitioned_graph.h"
#include "kaminpar-shm/metrics.h"
#include "kaminpar-shm/refinement/balancer/multi_queue_overload_balancer.h"
#include "kaminpar-shm/refinement/catalog.h"
#include "kaminpar-shm/refinement/fm/border_nodes.h"
#include "kaminpar-shm/refinement/fm/node_tracker.h"
#include "kaminpar-shm/refinement/fm/probe_moves.h"
#include "kaminpar-shm/refinement/fm/small_boundary.h"
#include "kaminpar-shm/refinement/fm/stopping_policies.h"
#include "kaminpar-shm/refinement/jet/jet_refiner.h"

#include "kaminpar-common/asserting_cast.h"
#include "kaminpar-common/datastructures/fast_reset_array.h"
#include "kaminpar-common/datastructures/flat_hash_map.h"
#include "kaminpar-common/datastructures/shared_binary_heap.h"
#include "kaminpar-common/logger.h"
#include "kaminpar-common/timer.h"

// Gain cache variations: unless compiled with experimental features enabled, only the sparse gain
// cache will be available
#ifdef KAMINPAR_EXPERIMENTAL
#include "kaminpar-shm/refinement/gains/dense_gain_cache.h"
#include "kaminpar-shm/refinement/gains/hashing_gain_cache.h"
#endif

#include "kaminpar-shm/refinement/gains/compact_hashing_gain_cache.h"
#include "kaminpar-shm/refinement/gains/on_the_fly_gain_cache.h"
#include "kaminpar-shm/refinement/gains/sparse_gain_cache.h"

namespace kaminpar::shm {

namespace {

SET_DEBUG(false);

} // namespace

namespace ufm {

struct GlobalMove {
  NodeID node;
  BlockID from;
  BlockID to;
  bool valid = true;
};

// Two adjacent proposals can select different receivers even when their shared
// edge makes the second receiver unattractive after the first transfer.
template <typename Graph>
void rescore_adjacent_transfers(
    const Graph &graph,
    const PartitionedGraph &p_graph,
    const PartitionContext &p_ctx,
    std::vector<GlobalMove> &selected
) {
  if (selected.size() < 2) {
    return;
  }
  FlatHashMap<NodeID, std::size_t> index(selected.size());
  for (std::size_t i = 0; i < selected.size(); ++i) {
    index[selected[i].node] = i;
  }

  std::vector<std::uint8_t> affected(selected.size());
  tbb::parallel_for<std::size_t>(0, selected.size(), [&](const std::size_t i) {
    graph.adjacent_nodes(selected[i].node, [&](const NodeID v, const EdgeWeight weight) {
      const auto it = index.find(v);
      if (weight > 0 && it != index.end() && it->second < i) {
        affected[i] = 1;
        return true;
      }
      return false;
    });
  });
  if (std::find(affected.begin(), affected.end(), 1) == affected.end()) {
    return;
  }

  std::vector<BlockWeight> available(p_graph.k());
  for (const BlockID b : p_graph.blocks()) {
    available[b] = p_ctx.max_block_weight(b) - p_graph.block_weight(b);
  }
  FastResetArray<EdgeWeight, BlockID> connectivity(p_graph.k());
  for (std::size_t i = 0; i < selected.size(); ++i) {
    auto &move = selected[i];
    const NodeWeight weight = graph.node_weight(move.node);
    if (available[move.from] >= 0 || weight > p_ctx.max_block_weight(move.from) -
                                                  p_ctx.min_block_weight(move.from) -
                                                  available[move.from]) {
      move.valid = false;
      continue;
    }

    if (affected[i] || available[move.to] < weight) {
      if (available[move.to] < weight) {
        move.to = static_cast<BlockID>(
            std::max_element(available.begin(), available.end()) - available.begin()
        );
        if (available[move.to] < weight) {
          move.valid = false;
          continue;
        }
      }
      graph.adjacent_nodes(move.node, [&](const NodeID v, const EdgeWeight w) {
        if (w == 0) {
          return;
        }
        const auto it = index.find(v);
        const BlockID block = it != index.end() && it->second < i && selected[it->second].valid
                                  ? selected[it->second].to
                                  : p_graph.block(v);
        connectivity[block] += w;
      });
      for (const auto [to, conn] : connectivity.entries()) {
        if (available[to] >= weight &&
            (conn > connectivity.get(move.to) ||
             (conn == connectivity.get(move.to) && available[to] > available[move.to]))) {
          move.to = to;
        }
      }
      connectivity.clear();
    }
    available[move.to] -= weight;
    available[move.from] += weight;
  }
  std::erase_if(selected, [](const GlobalMove &move) { return !move.valid; });
}

// Two bins per octave, including gains per unit weight smaller than one.
constexpr int kOverloadGainDigits =
    std::max(std::numeric_limits<NodeWeight>::digits, std::numeric_limits<EdgeWeight>::digits);
constexpr int kZeroOverloadGainBucket = 4 * (kOverloadGainDigits + 1);

constexpr int kOverloadGainBuckets = 2 * kZeroOverloadGainBucket + 1;

int overload_gain_bucket(const EdgeWeight gain, const NodeWeight weight) {
  if (gain == 0) {
    return kZeroOverloadGainBucket;
  }
  const double magnitude = std::abs(static_cast<double>(gain)) / std::max<NodeWeight>(weight, 1);
  int exponent;
  const double mantissa = std::frexp(magnitude, &exponent);
  constexpr double kInverseSqrtTwo = 0.70710678118654752440;
  const int rank = 1 + 2 * (exponent + kOverloadGainDigits - 1) + (mantissa >= kInverseSqrtTwo);
  return gain > 0 ? kZeroOverloadGainBucket + rank : kZeroOverloadGainBucket - rank;
}

// Rank proposals against the same partition. Only initially overloaded blocks donate and
// the selected transfers respect the scratch block bounds before their parallel application.
template <typename Graph, typename GainCache>
void rebalance_batch(
    const Graph &graph,
    PartitionedGraph &p_graph,
    const PartitionContext &p_ctx,
    GainCache &cache,
    tbb::concurrent_vector<GlobalMove> &moves
) {
  struct Proposal {
    NodeID node;
    BlockID to;
    bool internal;
  };
  using Bands = std::array<std::vector<Proposal>, kOverloadGainBuckets>;
  std::vector<BlockWeight> available(p_graph.k());
  BlockID most_space = 0;
  BlockID overloaded = 0;
  for (const BlockID b : p_graph.blocks()) {
    available[b] = p_ctx.max_block_weight(b) - p_graph.block_weight(b);
    overloaded += available[b] < 0;
    if (available[b] > available[most_space]) {
      most_space = b;
    }
  }
  if (available[most_space] <= 0 || overloaded == 0) {
    return;
  }

  tbb::enumerable_thread_specific<Bands> locals;
  graph.pfor_nodes([&](const NodeID u) {
    const BlockID from = p_graph.block(u);
    if (available[from] >= 0) {
      return;
    }
    const NodeWeight w = graph.node_weight(u);
    if (w == 0 || w > available[most_space] ||
        p_graph.block_weight(from) - w < p_ctx.min_block_weight(from)) {
      return;
    }

    const EdgeWeight home = cache.conn(u, from);
    EdgeWeight best_gain = -home;
    BlockID best_to = most_space;
    bool interior = false;
    if constexpr (requires { cache.weighted_degree(u); }) {
      interior = home == cache.weighted_degree(u);
    }
    if (!interior) {
      cache.gains(u, from, [&](const BlockID to, auto &&get_gain) {
        if (to == from || available[to] < w) {
          return;
        }
        const EdgeWeight gain = get_gain() - (GainCache::kIteratesExactGains ? 0 : home);
        if (gain > best_gain || (gain == best_gain && available[to] > available[best_to])) {
          best_gain = gain;
          best_to = to;
        }
      });
    }
    locals.local()[overload_gain_bucket(best_gain, w)].push_back({u, best_to, interior});
  });

  // Select in gain order using scratch block weights. A disconnected target is equivalent
  // for an interior vertex, even if its first choice filled up earlier in this batch.
  std::vector<GlobalMove> selected;
  for (int band = kOverloadGainBuckets - 1; band >= 0 && overloaded > 0; --band) {
    for (const auto &bands : locals) {
      for (const Proposal proposal : bands[band]) {
        const NodeID u = proposal.node;
        const BlockID from = p_graph.block(u);
        if (available[from] >= 0) {
          continue;
        }
        const NodeWeight w = graph.node_weight(u);
        if (w > p_ctx.max_block_weight(from) - p_ctx.min_block_weight(from) - available[from]) {
          continue;
        }
        BlockID to = proposal.to;
        if (available[to] < w && proposal.internal) {
          if (available[most_space] < w) {
            most_space = static_cast<BlockID>(
                std::max_element(available.begin(), available.end()) - available.begin()
            );
          }
          to = most_space;
        }
        if (available[to] < w) {
          continue;
        }
        available[to] -= w;
        available[from] += w;
        selected.push_back({u, from, to});
        if (available[from] >= 0 && --overloaded == 0) {
          break;
        }
      }
      if (overloaded == 0) {
        break;
      }
    }
  }

  rescore_adjacent_transfers(graph, p_graph, p_ctx, selected);
  moves.grow_by(selected.begin(), selected.end());
  tbb::parallel_for<std::size_t>(0, selected.size(), [&](const std::size_t i) {
    const auto [u, from, to, valid] = selected[i];
    p_graph.set_block(u, to);
    cache.move(u, from, to);
  });
}

class UnconstrainedFMData {
  static constexpr std::uint32_t kNumBuckets = 16;
  static constexpr double kBucketFactor = 1.5;
  static constexpr double kFallbackThreshold = 0.75;

public:
  UnconstrainedFMData(const NodeID preallocate_n, const BlockID preallocate_k)
      : _bucket_weights(preallocate_k * kNumBuckets),
        _virtual_weight_delta(preallocate_k),
        _rebalancing_nodes(preallocate_n) {}

  template <typename Graph, typename GainCache>
  EdgeWeight initialize(
      const KwayFMRefinementContext &fm_ctx,
      const Graph &graph,
      const PartitionedGraph &p_graph,
      const GainCache &gain_cache,
      fm::BorderNodes<GainCache> &border_nodes
  ) {
    if (_current_k != p_graph.k()) {
      _current_k = p_graph.k();
      _bucket_weights.resize(_current_k * kNumBuckets);
      _virtual_weight_delta.resize(_current_k);
    }
    if (_rebalancing_nodes.size() < graph.n()) {
      _rebalancing_nodes.resize(graph.n());
    }

    _virtual_weight_delta.assign(_current_k, 0);
    struct LocalData {
      std::vector<BlockWeight> weights;
      BlockWeight considered = 0;
      BlockWeight inserted = 0;
      std::uint64_t directed_cut = 0;
    };
    tbb::enumerable_thread_specific<LocalData> locals([&] {
      return LocalData{std::vector<BlockWeight>(_bucket_weights.size(), 0)};
    });

    // A vertex's incident and internal weights determine its eligibility for rebalancing,
    // its contribution to the cut, and whether it is a seed for the localized searches.
    border_nodes.init(p_graph, [&] {
      auto &local = locals.local();
      return [&](const NodeID u) {
        const NodeWeight weight = graph.node_weight(u);
        const BlockID block = p_graph.block(u);
        EdgeWeight incident = 0, internal = 0;
        bool adjacent_other = false;
        if constexpr (requires { gain_cache.weighted_degree(u); }) {
          incident = gain_cache.weighted_degree(u);
          internal = gain_cache.conn(u, block);
        } else {
          graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
            incident += w;
            if (p_graph.block(v) == block) {
              internal += w;
            } else {
              adjacent_other = true;
            }
          });
        }
        const EdgeWeight external = incident - internal;
        local.directed_cut += external;

        _rebalancing_nodes[u] = 0;
        if (weight > 0 &&
            static_cast<double>(internal) >=
                fm_ctx.unconstrained_rebalancing_node_inclusion_threshold * incident) {
          const auto bucket = bucket_for_gain_per_weight(static_cast<double>(internal) / weight);
          local.considered += weight;
          if (bucket < kNumBuckets) {
            _rebalancing_nodes[u] = 1;
            local.weights[index(block, bucket)] += weight;
            local.inserted += weight;
          }
        }
        if constexpr (!requires { gain_cache.weighted_degree(u); }) {
          return adjacent_other;
        }
        return external != 0;
      };
    });

    BlockWeight considered_weight = 0;
    BlockWeight inserted_weight = 0;
    std::uint64_t directed_cut = 0;
    _bucket_weights.assign(_bucket_weights.size(), 0);
    for (const auto &local : locals) {
      considered_weight += local.considered;
      inserted_weight += local.inserted;
      directed_cut += local.directed_cut;
      for (std::size_t i = 0; i < local.weights.size(); ++i) {
        _bucket_weights[i] += local.weights[i];
      }
    }

    tbb::parallel_for<BlockID>(0, _current_k, [&](const BlockID block) {
      for (std::uint32_t bucket = 0; bucket + 1 < kNumBuckets; ++bucket) {
        _bucket_weights[index(block, bucket + 1)] += _bucket_weights[index(block, bucket)];
      }
    });

    _fallback_bucket_weights.assign(_current_k, {});

    if (considered_weight > 0 &&
        static_cast<double>(inserted_weight) / considered_weight < kFallbackThreshold) {
      init_fallback_buckets(fm_ctx, graph, p_graph, gain_cache);
    }

    _initialized = true;
    KASSERT(directed_cut % 2 == 0, "inconsistent edge cut", assert::always);
    return asserting_cast<assert::always, EdgeWeight>(directed_cut / 2);
  }

  [[nodiscard]] bool initialized() const {
    return _initialized;
  }

  void free() {
    _bucket_weights.free();
    _virtual_weight_delta.free();
    _rebalancing_nodes.free();
    _fallback_bucket_weights.clear();
    _initialized = false;
    _current_k = kInvalidBlockID;
  }

  [[nodiscard]] bool is_rebalancing_node(const NodeID u) const {
    return _initialized && _rebalancing_nodes[u];
  }

  void restart_penalty_estimate() {
    _virtual_weight_delta.assign(_current_k, 0);
  }

  void add_virtual_weight_delta(const BlockID block, const BlockWeight delta) {
    __atomic_fetch_add(&_virtual_weight_delta[block], delta, __ATOMIC_RELAXED);
  }

  [[nodiscard]] BlockWeight virtual_weight_delta(const BlockID block) const {
    return __atomic_load_n(&_virtual_weight_delta[block], __ATOMIC_RELAXED);
  }

  [[nodiscard]] EdgeWeight estimate_penalty(
      const BlockID to, const BlockWeight initial_imbalance, const NodeWeight moved_weight
  ) const {
    KASSERT(_initialized);

    std::uint32_t bucket = 0;
    while (bucket < kNumBuckets &&
           initial_imbalance + moved_weight > _bucket_weights[index(to, bucket)]) {
      ++bucket;
    }

    if (bucket == kNumBuckets) {
      const std::vector<BlockWeight> &fallback_weights = _fallback_bucket_weights[to];
      while (bucket < kNumBuckets + fallback_weights.size() &&
             initial_imbalance + moved_weight > fallback_weights[bucket - kNumBuckets]) {
        ++bucket;
      }
    }

    return bucket == kNumBuckets + _fallback_bucket_weights[to].size()
               ? std::numeric_limits<EdgeWeight>::max()
               : static_cast<EdgeWeight>(
                     std::ceil(moved_weight * gain_per_weight_for_bucket(bucket))
                 );
  }

private:
  [[nodiscard]] std::size_t index(const BlockID block, const std::uint32_t bucket) const {
    return static_cast<std::size_t>(block) * kNumBuckets + bucket;
  }

  [[nodiscard]] static std::uint64_t fallback_key(const BlockID block, const std::uint32_t bucket) {
    return (static_cast<std::uint64_t>(block) << 32) + bucket;
  }

  [[nodiscard]] static std::pair<BlockID, std::uint32_t>
  fallback_key_to_pair(const std::uint64_t key) {
    return {static_cast<BlockID>(key >> 32), static_cast<std::uint32_t>(key)};
  }

  template <typename Graph, typename GainCache>
  void init_fallback_buckets(
      const KwayFMRefinementContext &fm_ctx,
      const Graph &graph,
      const PartitionedGraph &p_graph,
      const GainCache &gain_cache
  ) {
    tbb::enumerable_thread_specific<std::unordered_map<std::uint64_t, BlockWeight>>
        local_fallback_bucket_weights;

    graph.pfor_nodes([&](const NodeID u) {
      const NodeWeight node_weight = graph.node_weight(u);
      if (node_weight == 0) {
        return;
      }

      const EdgeWeight total_incident_weight = incident_weight(graph, gain_cache, u);

      const BlockID block = p_graph.block(u);
      const EdgeWeight internal_weight = gain_cache.conn(u, block);
      if (static_cast<double>(internal_weight) <
          fm_ctx.unconstrained_rebalancing_node_inclusion_threshold * total_incident_weight) {
        return;
      }

      const std::uint32_t bucket =
          bucket_for_gain_per_weight(static_cast<double>(internal_weight) / node_weight);
      if (bucket >= kNumBuckets) {
        local_fallback_bucket_weights.local()[fallback_key(block, bucket - kNumBuckets)] +=
            node_weight;
      }
    });

    std::vector<std::unordered_map<std::uint32_t, BlockWeight>> fallback_weights_by_block(
        _current_k
    );
    for (const auto &local_weights : local_fallback_bucket_weights) {
      for (const auto &[key, weight] : local_weights) {
        const auto [block, bucket] = fallback_key_to_pair(key);
        fallback_weights_by_block[block][bucket] += weight;
      }
    }

    tbb::parallel_for<BlockID>(0, _current_k, [&](const BlockID block) {
      auto &weights_by_bucket = fallback_weights_by_block[block];
      if (weights_by_bucket.empty()) {
        return;
      }

      const BlockWeight handled_weight = _bucket_weights[index(block, kNumBuckets - 1)];
      BlockWeight fallback_weight = 0;
      for (const auto &[bucket, weight] : weights_by_bucket) {
        fallback_weight += weight;
      }

      if (fallback_weight == 0 ||
          static_cast<double>(handled_weight) / (handled_weight + fallback_weight) >=
              kFallbackThreshold) {
        return;
      }

      std::vector<std::pair<std::uint32_t, BlockWeight>> sorted_weights(
          weights_by_bucket.begin(), weights_by_bucket.end()
      );
      std::sort(sorted_weights.begin(), sorted_weights.end(), [](const auto &lhs, const auto &rhs) {
        return lhs.first < rhs.first;
      });

      BlockWeight remaining_upper_weight =
          static_cast<BlockWeight>(std::floor((1.0 - kFallbackThreshold) * fallback_weight));
      std::uint32_t max_bucket = 0;
      bool found_max_bucket = false;
      for (std::size_t i = sorted_weights.size(); i-- > 0;) {
        const auto [bucket, weight] = sorted_weights[i];
        if (remaining_upper_weight >= weight) {
          remaining_upper_weight -= weight;
        } else {
          max_bucket = bucket;
          found_max_bucket = true;
          break;
        }
      }
      if (!found_max_bucket) {
        return;
      }

      std::vector<BlockWeight> &fallback_weights = _fallback_bucket_weights[block];
      fallback_weights.resize(max_bucket + 1, 0);
      fallback_weights[0] += handled_weight;
      for (const auto &[bucket, weight] : sorted_weights) {
        if (bucket <= max_bucket) {
          fallback_weights[bucket] += weight;
        }
      }
      for (std::uint32_t bucket = 0; bucket + 1 < fallback_weights.size(); ++bucket) {
        fallback_weights[bucket + 1] += fallback_weights[bucket];
      }
    });
  }

  template <typename Graph, typename GainCache>
  [[nodiscard]] static EdgeWeight
  incident_weight(const Graph &graph, const GainCache &gain_cache, const NodeID u) {
    if constexpr (requires { gain_cache.weighted_degree(u); }) {
      return gain_cache.weighted_degree(u);
    }
    if (!graph.is_edge_weighted()) {
      return static_cast<EdgeWeight>(graph.degree(u));
    }

    EdgeWeight total_incident_weight = 0;
    graph.adjacent_nodes(u, [&](const NodeID, const EdgeWeight weight) {
      total_incident_weight += weight;
    });
    return total_incident_weight;
  }

  [[nodiscard]] static double gain_per_weight_for_bucket(const std::uint32_t bucket) {
    if (bucket > 1) {
      return std::pow(kBucketFactor, bucket - 2);
    } else if (bucket == 1) {
      return 0.5;
    } else {
      return 0.0;
    }
  }

  [[nodiscard]] static std::uint32_t bucket_for_gain_per_weight(const double gain_per_weight) {
    if (gain_per_weight >= 1.0) {
      std::uint32_t bucket = 2;
      double bucket_upper_bound = 1.0;
      while (gain_per_weight > bucket_upper_bound) {
        ++bucket;
        bucket_upper_bound *= kBucketFactor;
      }
      return bucket;
    } else if (gain_per_weight > 0.5) {
      return 2;
    } else if (gain_per_weight > 0.0) {
      return 1;
    } else {
      return 0;
    }
  }

  bool _initialized = false;
  BlockID _current_k = kInvalidBlockID;
  StaticArray<BlockWeight> _bucket_weights;
  StaticArray<BlockWeight> _virtual_weight_delta;
  StaticArray<std::uint8_t> _rebalancing_nodes;
  std::vector<std::vector<BlockWeight>> _fallback_bucket_weights;
};

template <typename GainCache> struct SharedData {
  SharedData(FMParameters ctx, const NodeID preallocate_n, const BlockID preallocate_k)
      : node_tracker(preallocate_n),
        gain_cache(ctx.config.gain_cache_parameters(), preallocate_n, preallocate_k),
        border_nodes(gain_cache, node_tracker),
        shared_pq_handles(preallocate_n, SharedBinaryMaxHeap<EdgeWeight>::kInvalidID),
        target_blocks(preallocate_n, static_array::noinit),
        unconstrained(preallocate_n, preallocate_k) {}

  SharedData(const SharedData &) = delete;
  SharedData &operator=(const SharedData &) = delete;

  SharedData(SharedData &&) noexcept = default;
  SharedData &operator=(SharedData &&) = delete;

  ~SharedData() {
    tbb::parallel_invoke(
        [&] { shared_pq_handles.free(); },
        [&] { target_blocks.free(); },
        [&] { unconstrained.free(); },
        [&] { node_tracker.free(); },
        [&] { gain_cache.free(); }
    );
  }

  fm::NodeTracker node_tracker;
  GainCache gain_cache;
  fm::BorderNodes<GainCache> border_nodes;
  StaticArray<std::size_t> shared_pq_handles;
  StaticArray<BlockID> target_blocks;
  UnconstrainedFMData unconstrained;
  tbb::concurrent_vector<GlobalMove> round_moves;
  tbb::concurrent_vector<GlobalMove> rebalancing_moves;

  std::atomic<std::uint8_t> abort = 0;
};

template <typename Graph, typename GainCache> class LocalizedFMRefiner {
  using DeltaGainCache = typename GainCache::DeltaGainCache;
  static constexpr EdgeID kHighDegreeThreshold = 100000;

public:
  LocalizedFMRefiner(
      const int id,
      const PartitionContext &p_ctx,
      const KwayFMRefinementContext &fm_ctx,
      const Graph &graph,
      PartitionedGraph &p_graph,
      ufm::SharedData<GainCache> &shared
  )
      : _id(id),
        _p_ctx(p_ctx),
        _fm_ctx(fm_ctx),
        _graph(graph),
        _p_graph(p_graph),
        _shared(shared),
        _d_graph(&_p_graph),
        _d_gain_cache(_shared.gain_cache, _d_graph),
        _node_pq(_graph.n(), _shared.shared_pq_handles.data()),
        _stopping_policy(_fm_ctx.alpha) {
    _stopping_policy.init(_graph.n());
  }

  void configure_round(
      const bool allow_overloaded_moves,
      const double unconstrained_penalty_factor,
      const double unconstrained_upper_bound,
      const NodeID num_seed_nodes
  ) {
    _allow_overloaded_moves = allow_overloaded_moves;
    _unconstrained_penalty_factor = unconstrained_penalty_factor;
    _unconstrained_upper_bound = unconstrained_upper_bound;
    _num_seed_nodes = num_seed_nodes;

    _local_virtual_weight_delta.resize(_p_graph.k());
  }

  EdgeWeight run_batch() {
    using fm::NodeTracker;

    _seed_nodes.clear();
    _local_moves.clear();
    _global_moves.clear();
    std::fill(_local_virtual_weight_delta.begin(), _local_virtual_weight_delta.end(), 0);

    // Poll seed nodes from the border node arrays
    _shared.border_nodes.poll(_num_seed_nodes, _id, [&](const NodeID seed_node) {
      insert_into_node_pq(_p_graph, _shared.gain_cache, seed_node);
      _seed_nodes.push_back(seed_node);
    });

    // Keep track of the current (expected) gain to decide when to accept a delta partition
    EdgeWeight current_total_gain = 0;
    EdgeWeight best_total_gain = 0;

    int steps = 0;

    while (!_stopping_policy.should_stop() &&
           ((++steps %= 64) || !_shared.abort.load(std::memory_order_relaxed))) {
      if (_node_pq.empty()) {
        break;
      }
      const NodeID node = _node_pq.peek_id();
      const BlockID block_from = _p_graph.block(node);
      const EdgeWeight expected_gain = _node_pq.peek_key();
      const auto [block_to, actual_gain] = find_best_gain(node);
      if (actual_gain < expected_gain) {
        _node_pq.change_priority(node, actual_gain);
        _shared.target_blocks[node] = block_to;
        continue;
      }
      _node_pq.pop();

      _shared.node_tracker.set(node, NodeTracker::MOVED_LOCALLY);

      // Skip the move if there is no viable target block
      if (block_to == block_from) {
        continue;
      }

      // Unconstrained searches may overload the target. Respect the source minimum in the
      // local view; rollback checks global feasibility after the concurrent searches finish.
      const NodeWeight node_weight = _graph.node_weight(node);
      if (_d_graph.block_weight(block_from) - node_weight >= _p_ctx.min_block_weight(block_from) &&
          (allow_overloaded_moves() ||
           _d_graph.block_weight(block_to) + node_weight <= _p_ctx.max_block_weight(block_to))) {
        const BlockWeight from_weight_before = _d_graph.block_weight(block_from);
        const BlockWeight to_weight_before = _d_graph.block_weight(block_to);
        const EdgeWeight next_total_gain = current_total_gain + actual_gain;

        const bool found_gain_improvement = next_total_gain > best_total_gain;
        if (!found_gain_improvement && _graph.degree(node) >= kHighDegreeThreshold) {
          continue;
        }

        current_total_gain = next_total_gain;
        const bool found_balance_improvement =
            current_total_gain == best_total_gain &&
            to_weight_before + node_weight < from_weight_before &&
            from_weight_before == heaviest_block_weight(_d_graph);

        // If we found a new local minimum, apply the moves to the global
        // partition
        if (found_gain_improvement || found_balance_improvement) {
          for (const GlobalMove &move : _local_moves) {
            apply_global_move(move);
          }

          apply_global_move({.node = node, .from = block_from, .to = block_to, .valid = true});
          record_unconstrained_move(node, block_from);
          flush_unconstrained_move_data();

          // Flush local delta
          _d_graph.clear();
          _d_gain_cache.clear();
          _local_moves.clear();
          _stopping_policy.reset();

          best_total_gain = current_total_gain;
        } else {
          // Perform local move
          _d_graph.set_block(node, block_to);
          _d_gain_cache.move(node, block_from, block_to);
          _local_moves.push_back({.node = node, .from = block_from, .to = block_to, .valid = true});
          record_unconstrained_move(node, block_from);
          _stopping_policy.update(actual_gain);
        }

        _graph.adjacent_nodes(node, [&](const NodeID v) {
          const int owner = _shared.node_tracker.owner(v);
          if (owner == _id) {
            KASSERT(_node_pq.contains(v), "owned node not in PQ");
            update_after_move(v, node, block_from, block_to);
          } else if (owner == NodeTracker::UNLOCKED && _shared.node_tracker.lock(v, _id)) {

            insert_into_local_node_pq(v);
            _touched_nodes.push_back(v);
          }
        });
      }
    }

    _node_pq.clear();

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

    for (const NodeID touched_node : _touched_nodes) {
      unlock_touched_node(touched_node);
    }

    _d_graph.clear();
    _d_gain_cache.clear();
    _local_moves.clear();
    _stopping_policy.reset();
    _touched_nodes.clear();
    flush_global_moves();

    return best_total_gain;
  }

private:
  struct CandidateGain {
    BlockID target = kInvalidBlockID;
    EdgeWeight gain = std::numeric_limits<EdgeWeight>::min();
    bool recompute_all = false;
  };

  std::pair<BlockID, EdgeWeight> find_best_gain(const NodeID node) {
    return _d_graph.size() == 0 ? find_best_gain(_p_graph, _shared.gain_cache, node)
                                : find_best_gain(_d_graph, _d_gain_cache, node);
  }

  CandidateGain
  find_best_gain_of_candidates(const NodeID node, const std::array<BlockID, 3> &candidates) {
    return _d_graph.size() == 0
               ? find_best_gain_of_candidates(_p_graph, _shared.gain_cache, node, candidates)
               : find_best_gain_of_candidates(_d_graph, _d_gain_cache, node, candidates);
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

  // Note: p_graph could be a PartitionedGraph or a DeltaPartitionedGraph. If it is a
  // PartitionedGraph, gain_cache will be of type GainCache; if it is a DeltaPartitionedGraph,
  // gain_cache will also be a DeltaGainCache.
  void insert_into_node_pq(const auto &p_graph, const auto &gain_cache, const NodeID u) {
    const auto [block_to, gain] = find_best_gain(p_graph, gain_cache, u);

    KASSERT(!_node_pq.contains(u), "node already contained in PQ");

    _shared.target_blocks[u] = block_to;
    _node_pq.push(u, gain);
  }

  void update_after_move(
      const NodeID node,
      [[maybe_unused]] const NodeID moved_node,
      const BlockID moved_from,
      const BlockID moved_to
  ) {
    const BlockID old_block = _p_graph.block(node);
    const BlockID old_target_block = _shared.target_blocks[node];

    if (allow_overloaded_moves()) {
      BlockID new_target_block;
      EdgeWeight new_gain;
      if (_p_graph.k() < 4 || old_target_block == moved_from || old_target_block == moved_to) {
        std::tie(new_target_block, new_gain) = find_best_gain(node);
      } else {
        const CandidateGain result =
            find_best_gain_of_candidates(node, std::array{old_target_block, moved_from, moved_to});
        if (result.recompute_all) {
          std::tie(new_target_block, new_gain) = find_best_gain(node);
        } else {
          new_target_block = result.target;
          new_gain = result.gain;
        }
      }
      _shared.target_blocks[node] = new_target_block;
      _node_pq.change_priority(node, new_gain);
      return;
    }

    if (moved_to == old_target_block) {
      // In this case, old_target_block got even better
      // We only need to consider other blocks if old_target_block is full now
      if (_d_graph.block_weight(old_target_block) + _d_graph.node_weight(node) <=
          _p_ctx.max_block_weight(old_target_block)) {
        _node_pq.change_priority(node, current_gain(node, old_block, old_target_block));
      } else {
        const auto [new_target_block, new_gain] = find_best_gain(node);
        _shared.target_blocks[node] = new_target_block;
        _node_pq.change_priority(node, new_gain);
      }
    } else if (moved_from == old_target_block) {
      // old_target_block go worse, thus have to re-consider all other blocks
      const auto [new_target_block, new_gain] = find_best_gain(node);
      _shared.target_blocks[node] = new_target_block;
      _node_pq.change_priority(node, new_gain);
    } else if (moved_to == old_block) {
      KASSERT(moved_from != old_target_block);

      // Since we did not move from old_target_block, this block is still the
      // best and we can still move to that block
      _node_pq.change_priority(node, current_gain(node, old_block, old_target_block));
    } else {
      // old_target_block OR moved_to is best
      const auto [gain_old_target_block, gain_moved_to] =
          current_gain(node, old_block, {old_target_block, moved_to});

      const bool moved_to_is_feasible =
          _d_graph.block_weight(moved_to) + _d_graph.node_weight(node) <=
          _p_ctx.max_block_weight(moved_to);
      if (gain_moved_to > gain_old_target_block && moved_to_is_feasible) {
        _shared.target_blocks[node] = moved_to;
        _node_pq.change_priority(node, gain_moved_to);
      } else {
        _node_pq.change_priority(node, gain_old_target_block);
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
    EdgeWeight best_penalty = 0;
    BlockID best_target_block = from;
    BlockWeight best_target_block_weight_gap =
        _p_ctx.max_block_weight(from) - p_graph.block_weight(from);

    gain_cache.gains(u, from, [&](const BlockID to, auto &&compute_gain) {
      const BlockWeight target_block_weight = p_graph.block_weight(to) + weight;
      const BlockWeight max_block_weight = _p_ctx.max_block_weight(to);
      const BlockWeight block_weight_gap = max_block_weight - target_block_weight;
      if (!allow_overloaded_moves()) {
        if (block_weight_gap < std::min<BlockWeight>(best_target_block_weight_gap, 0)) {
          return;
        }
      }

      if (allow_overloaded_moves() && _unconstrained_upper_bound >= 1.0 &&
          target_block_weight > _unconstrained_upper_bound * max_block_weight) {
        return;
      }

      const EdgeWeight unpenalized_gain = compute_gain();
      if constexpr (!GainCache::kIteratesExactGains) {
        if (unpenalized_gain == 0) {
          return;
        }
      }

      EdgeWeight penalty = 0;
      if (allow_overloaded_moves()) {
        if (target_block_weight > max_block_weight && unpenalized_gain <= best_gain) {
          return;
        }

        if (target_block_weight > max_block_weight && _unconstrained_penalty_factor > 0.0) {
          const EdgeWeight estimated_penalty = estimate_unconstrained_penalty(p_graph, to, weight);
          if (estimated_penalty == std::numeric_limits<EdgeWeight>::max()) {
            return;
          }

          const double scaled_penalty =
              std::ceil(_unconstrained_penalty_factor * estimated_penalty);
          if (scaled_penalty >= static_cast<double>(std::numeric_limits<EdgeWeight>::max())) {
            return;
          }

          penalty = static_cast<EdgeWeight>(scaled_penalty);
        }
      }

      const EdgeWeight gain = unpenalized_gain - penalty;
      if (gain > best_gain ||
          (gain == best_gain && block_weight_gap > best_target_block_weight_gap)) {
        best_gain = gain;
        best_penalty = penalty;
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
          return gain_cache.gain(u, from, best_target_block) - best_penalty;
        }
      }
    }();

    return {best_target_block, actual_best_gain};
  }

  CandidateGain find_best_gain_of_candidates(
      const auto &p_graph,
      const auto &gain_cache,
      const NodeID u,
      const std::array<BlockID, 3> &candidates
  ) {
    const BlockID from = p_graph.block(u);
    const NodeWeight weight = _graph.node_weight(u);

    const BlockID designated_target = candidates.front();
    CandidateGain result{.target = from};
    if (p_graph.block_weight(from) - weight < _p_ctx.min_block_weight(from)) {
      return result;
    }
    BlockWeight best_target_block_weight_gap =
        _p_ctx.max_block_weight(from) - p_graph.block_weight(from);

    for (std::size_t i = 0; i < candidates.size(); ++i) {
      const BlockID to = candidates[i];
      if (to == kInvalidBlockID || to == from) {
        continue;
      }

      bool duplicate = false;
      for (std::size_t j = 0; j < i; ++j) {
        duplicate |= candidates[j] == to;
      }
      if (duplicate) {
        continue;
      }

      const BlockWeight target_block_weight = p_graph.block_weight(to) + weight;
      const BlockWeight max_block_weight = _p_ctx.max_block_weight(to);
      const BlockWeight block_weight_gap = max_block_weight - target_block_weight;
      if (_unconstrained_upper_bound >= 1.0 &&
          target_block_weight > _unconstrained_upper_bound * max_block_weight) {
        // Losing the designated target invalidates the assumption that an unchanged
        // candidate remains best. A fourth, unaffected block may now be preferable.
        if (to == designated_target) {
          result.recompute_all = true;
          return result;
        }
        continue;
      }

      EdgeWeight penalty = 0;
      if (target_block_weight > max_block_weight && _unconstrained_penalty_factor > 0.0) {
        const EdgeWeight estimated_penalty = estimate_unconstrained_penalty(p_graph, to, weight);
        if (estimated_penalty == std::numeric_limits<EdgeWeight>::max()) {
          if (to == designated_target) {
            result.recompute_all = true;
            return result;
          }
          continue;
        }

        const double scaled_penalty = std::ceil(_unconstrained_penalty_factor * estimated_penalty);
        if (scaled_penalty >= static_cast<double>(std::numeric_limits<EdgeWeight>::max())) {
          if (to == designated_target) {
            result.recompute_all = true;
            return result;
          }
          continue;
        }

        penalty = static_cast<EdgeWeight>(scaled_penalty);
      }

      const EdgeWeight gain = gain_cache.gain(u, from, to) - penalty;
      if (gain > result.gain ||
          (gain == result.gain && block_weight_gap > best_target_block_weight_gap)) {
        result.target = to;
        result.gain = gain;
        best_target_block_weight_gap = block_weight_gap;
      }
    }

    return result;
  }

  [[nodiscard]] bool allow_overloaded_moves() const {
    return _allow_overloaded_moves;
  }

  void apply_global_move(const GlobalMove &move) {
    KASSERT(_p_graph.block(move.node) == move.from);

    _shared.gain_cache.move(move.node, move.from, move.to);
    _shared.node_tracker.set(move.node, fm::NodeTracker::MOVED_GLOBALLY);
    _p_graph.set_block(move.node, move.to);

    _global_moves.push_back(move);
  }

  void flush_global_moves() {
    if (_global_moves.empty()) {
      return;
    }

    auto out = _shared.round_moves.grow_by(_global_moves.size());
    std::copy(_global_moves.begin(), _global_moves.end(), out);
    _global_moves.clear();
  }

  [[nodiscard]] BlockWeight heaviest_block_weight(const auto &p_graph) const {
    BlockWeight heaviest = std::numeric_limits<BlockWeight>::min();
    for (const BlockID block : _p_graph.blocks()) {
      heaviest = std::max(heaviest, p_graph.block_weight(block));
    }
    return heaviest;
  }

  void record_unconstrained_move(const NodeID node, const BlockID from) {
    if (allow_overloaded_moves() && _shared.unconstrained.is_rebalancing_node(node)) {
      _local_virtual_weight_delta[from] += _graph.node_weight(node);
    }
  }

  void flush_unconstrained_move_data() {
    if (!allow_overloaded_moves()) {
      return;
    }

    for (BlockID block = 0; block < _local_virtual_weight_delta.size(); ++block) {
      const BlockWeight delta = _local_virtual_weight_delta[block];
      if (delta > 0) {
        _shared.unconstrained.add_virtual_weight_delta(block, delta);
        _local_virtual_weight_delta[block] = 0;
      }
    }
  }

  [[nodiscard]] EdgeWeight estimate_unconstrained_penalty(
      const auto &p_graph, const BlockID to, const NodeWeight weight
  ) const {
    const BlockWeight virtual_delta =
        _shared.unconstrained.virtual_weight_delta(to) + _local_virtual_weight_delta[to];
    const BlockWeight initial_imbalance =
        p_graph.block_weight(to) + virtual_delta - _p_ctx.max_block_weight(to);

    return _shared.unconstrained.estimate_penalty(to, initial_imbalance, weight);
  }

  // Unique worker ID
  int _id;

  const PartitionContext &_p_ctx;
  const KwayFMRefinementContext &_fm_ctx;

  // Shared data structures:
  const Graph &_graph;
  PartitionedGraph &_p_graph;
  ufm::SharedData<GainCache> &_shared;

  // Thread-local data structures:
  DeltaPartitionedGraph _d_graph;
  DeltaGainCache _d_gain_cache;

  SharedBinaryMaxHeap<EdgeWeight> _node_pq;
  AdaptiveStoppingPolicy _stopping_policy;
  std::vector<NodeID> _touched_nodes;
  std::vector<NodeID> _seed_nodes;
  std::vector<GlobalMove> _local_moves;
  std::vector<GlobalMove> _global_moves;
  std::vector<BlockWeight> _local_virtual_weight_delta;
  bool _allow_overloaded_moves = true;
  double _unconstrained_penalty_factor = 0.0;
  double _unconstrained_upper_bound = 0.0;
  NodeID _num_seed_nodes = 0;
};

} // namespace ufm

namespace {

template <typename Graph, template <typename> typename GainCacheTemplate>
class UnconstrainedFMRefinerCore {
  using GainCache = GainCacheTemplate<Graph>;
  using GlobalMove = ufm::GlobalMove;
  static constexpr NodeID kConstrainedSeedNodeMultiplier = 1;

public:
  UnconstrainedFMRefinerCore(FMParameters ctx) : _ctx(ctx), _fm_ctx(ctx.config) {}

  void initialize(const Graph &graph) {
    SCOPED_HEAP_PROFILER("FM Allocation");
    _shared = std::make_unique<ufm::SharedData<GainCache>>(_ctx, graph.n(), _ctx.input_partition.k);
  }

  bool refine(const Graph &graph, PartitionedGraph &p_graph, const PartitionContext &p_ctx) {
    SCOPED_HEAP_PROFILER("FM");

    const KwayFMRefinementContext &fm_ctx = _fm_ctx;

    TIMED_SCOPE("Initialize gain cache") {
      _shared->gain_cache.initialize(graph, p_graph);
    };

    EdgeWeight initial_cut = 0;
    EdgeWeight best_cut = 0;
    EdgeWeight cut_before_current_iteration = 0;
    EdgeWeight total_expected_gain = 0;

    std::vector<BlockWeight> round_start_block_weights(p_graph.k());

    MultiQueueOverloadBalancer balancer(_ctx.num_threads);
    balancer.initialize(p_graph.graph());
    balancer.track_moves([&](const NodeID u, const BlockID from, const BlockID to) {
      _shared->gain_cache.move(u, from, to);
      _shared->rebalancing_moves.push_back({.node = u, .from = from, .to = to, .valid = true});
    });

    // Create thread-local workers numbered 1..P
    using Worker = ufm::LocalizedFMRefiner<Graph, GainCache>;

    std::atomic<int> next_id = 0;
    tbb::enumerable_thread_specific<std::unique_ptr<Worker>> localized_fm_refiner_ets([&] {
      // It is important that worker IDs start at 1, otherwise the node
      // tracker won't work
      std::unique_ptr<Worker> localized_refiner =
          std::make_unique<Worker>(++next_id, p_ctx, fm_ctx, graph, p_graph, *_shared);

      return localized_refiner;
    });

    bool unconstrained_enabled = true;

    auto interpolate_unconstrained_penalty = [&](const int iteration) {
      if (fm_ctx.unconstrained_num_iterations <= 1) {
        return fm_ctx.unconstrained_penalty_min;
      }

      const double start = fm_ctx.unconstrained_penalty_min;
      const double end = fm_ctx.unconstrained_penalty_max;
      return ((fm_ctx.unconstrained_num_iterations - iteration - 1) * start + iteration * end) /
             static_cast<double>(fm_ctx.unconstrained_num_iterations - 1);
    };

    for (int iteration = 0; iteration < fm_ctx.num_iterations; ++iteration) {
      const bool use_unconstrained_iteration =
          unconstrained_enabled && iteration < fm_ctx.unconstrained_num_iterations;
      const double unconstrained_penalty_factor =
          use_unconstrained_iteration ? interpolate_unconstrained_penalty(iteration) : 0.0;

      _shared->rebalancing_moves.clear();
      for (const BlockID block : p_graph.blocks()) {
        round_start_block_weights[block] = p_graph.block_weight(block);
      }

      const bool restart = iteration > 0 && iteration % 4 != 0 && graph.n() >= 4096 &&
                           fm_ctx.num_seed_nodes == 0;
      if (restart) {
        TIMED_SCOPE("Restart around accepted moves") {
          _shared->border_nodes.init_around_moves(graph, p_graph, _shared->round_moves, iteration);
          if (use_unconstrained_iteration) {
            _shared->unconstrained.restart_penalty_estimate();
          }
        };
      } else if (use_unconstrained_iteration) {
        const EdgeWeight round_cut =
            TIMED_SCOPE("Initialize unconstrained FM data and border nodes") {
          return _shared->unconstrained.initialize(
              fm_ctx, graph, p_graph, _shared->gain_cache, _shared->border_nodes
          );
        };
        if (iteration == 0) {
          initial_cut = cut_before_current_iteration = round_cut;
        }
        KASSERT(round_cut == cut_before_current_iteration, "incorrect rollback cut", assert::heavy);
      } else {
        TIMED_SCOPE("Initialize border nodes") {
          _shared->border_nodes.init(p_graph);
        };
        if (iteration == 0) {
          initial_cut = cut_before_current_iteration = metrics::edge_cut(p_graph);
        }
      }

      _shared->round_moves.clear();
      tbb::enumerable_thread_specific<EdgeWeight> expected_gain_ets;
      START_TIMER("Shuffle border nodes");
      _shared->border_nodes.shuffle(_ctx.num_threads >= 8);
      if (restart) {
        _shared->border_nodes.restrict_to(_shared->border_nodes.restart_budget());
      }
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
      NodeID num_seed_nodes = use_unconstrained_iteration
                                  ? fm_ctx.num_seed_nodes_for_ufm(graph.n(), graph.m())
                                  : kConstrainedSeedNodeMultiplier *
                                        fm_ctx.num_seed_nodes_for_ufm(graph.n(), graph.m());

      int num_workers = _ctx.num_threads;
      if (restart) {
        const auto budget = static_cast<NodeID>(_shared->border_nodes.remaining());
        num_seed_nodes = std::min(num_seed_nodes, std::max<NodeID>(4, budget / (4 * num_workers)));
        const auto batches = budget / num_seed_nodes + (budget % num_seed_nodes != 0);
        num_workers = std::min<NodeID>(num_workers, batches);
      }
      tbb::parallel_for<int>(0, num_workers, [&](int) {
        auto &expected_gain = expected_gain_ets.local();
        auto &localized_refiner = *localized_fm_refiner_ets.local();
        localized_refiner.configure_round(
            use_unconstrained_iteration,
            unconstrained_penalty_factor,
            fm_ctx.unconstrained_upper_bound,
            num_seed_nodes
        );

        // The workers attempt to extract seed nodes from the border nodes
        // that are still available, continuing this process until there are
        // no more border nodes
        while (!_shared->abort.load(std::memory_order_relaxed) &&
               _shared->border_nodes.has_more()) {
          if (fm_ctx.dbg_report_progress) {
            LLOG << " " << _shared->border_nodes.remaining();
          }

          expected_gain += localized_refiner.run_batch();
        }

        if (!restart && ++num_finished_workers >= fm_ctx.minimal_parallelism) {
          _shared->abort = 1;
        }
      });
      STOP_TIMER();

      const EdgeWeight expected_gain_of_this_iteration = expected_gain_ets.combine(std::plus{});
      total_expected_gain += expected_gain_of_this_iteration;

      NodeWeight current_overload = 0;
      current_overload = metrics::total_overload(p_graph, p_ctx);
      if (use_unconstrained_iteration && current_overload > 0) {
        TIMED_SCOPE("Rebalance") {
          ufm::rebalance_batch(
              graph, p_graph, p_ctx, _shared->gain_cache, _shared->rebalancing_moves
          );
          if (metrics::total_overload(p_graph, p_ctx) > 0) {
            balancer.refine_with_gain_cache(p_graph, p_ctx, graph, _shared->gain_cache);
          }
        };
        current_overload = metrics::total_overload(p_graph, p_ctx);
      }

      if (use_unconstrained_iteration) {
        interleave_rebalancing_moves(graph, p_graph, p_ctx, round_start_block_weights);
      }

      const EdgeWeight current_cut = TIMED_SCOPE("Rollback") {
        return rollback_to_best_prefix_using_adjacency(
            graph, p_graph, p_ctx, round_start_block_weights, cut_before_current_iteration
        );
      };

      best_cut = current_cut;

      const EdgeWeight abs_improvement_of_this_iteration =
          cut_before_current_iteration - current_cut;
      const double improvement_of_this_iteration =
          cut_before_current_iteration > 0
              ? 1.0 * abs_improvement_of_this_iteration / cut_before_current_iteration
              : 0.0;

      const bool switch_to_constrained_fm =
          use_unconstrained_iteration && fm_ctx.unconstrained_min_improvement >= 0.0 &&
          (abs_improvement_of_this_iteration <= 0 ||
           improvement_of_this_iteration < fm_ctx.unconstrained_min_improvement);
      // A stalled unconstrained round still needs its configured constrained fallback.
      // Only abort on zero improvement once we are already in constrained mode (or the
      // caller has disabled switching).
      if (switch_to_constrained_fm) {
        unconstrained_enabled = false;
      } else if (
          abs_improvement_of_this_iteration <= 0 ||
          1.0 - improvement_of_this_iteration > fm_ctx.abortion_threshold
      ) {
        break;
      }

      cut_before_current_iteration = current_cut;
      DBG << "Expected gain of iteration " << iteration << ": " << expected_gain_of_this_iteration
          << ", total expected gain so far: " << total_expected_gain;
    }

    return best_cut < initial_cut;
  }

private:
  [[nodiscard]] EdgeWeight compute_move_gain(
      const Graph &graph,
      const PartitionedGraph &p_graph,
      const NodeID node,
      const BlockID from,
      const BlockID to
  ) const {
    EdgeWeight conn_from = 0;
    EdgeWeight conn_to = 0;

    graph.adjacent_nodes(node, [&](const NodeID v, const EdgeWeight weight) {
      const BlockID block = p_graph.block(v);
      if (block == from) {
        conn_from += weight;
      } else if (block == to) {
        conn_to += weight;
      }
    });

    return conn_to - conn_from;
  }

  void interleave_rebalancing_moves(
      const Graph &graph,
      const PartitionedGraph &p_graph,
      const PartitionContext &p_ctx,
      const std::vector<BlockWeight> &round_start_block_weights
  ) const {
    if (_shared->rebalancing_moves.empty()) {
      return;
    }

    std::vector<GlobalMove> fm_moves(_shared->round_moves.begin(), _shared->round_moves.end());
    std::vector<GlobalMove> rebalancing_moves(
        _shared->rebalancing_moves.begin(), _shared->rebalancing_moves.end()
    );

    constexpr std::size_t kInvalidMoveIndex = std::numeric_limits<std::size_t>::max();
    // Boundary searches on large sparse graphs usually touch only a small fraction of nodes.
    // Avoid initializing an n-entry index there, while keeping the dense representation for
    // rounds with many moves (where a hash table would consume more memory).
    const bool use_dense_index = fm_moves.size() > graph.n() / 8;
    std::vector<std::size_t> dense_move_index;
    std::unordered_map<NodeID, std::size_t> sparse_move_index;
    if (use_dense_index) {
      dense_move_index.assign(graph.n(), kInvalidMoveIndex);
    } else {
      sparse_move_index.reserve(fm_moves.size());
    }
    for (std::size_t i = 0; i < fm_moves.size(); ++i) {
      const GlobalMove &move = fm_moves[i];
      if (move.valid) {
        if (use_dense_index) {
          dense_move_index[move.node] = i;
        } else {
          sparse_move_index[move.node] = i;
        }
      }
    }

    for (GlobalMove &rebalancing_move : rebalancing_moves) {
      if (!rebalancing_move.valid) {
        continue;
      }

      const std::size_t fm_move_index = [&] {
        if (use_dense_index) {
          return dense_move_index[rebalancing_move.node];
        }
        const auto it = sparse_move_index.find(rebalancing_move.node);
        return it == sparse_move_index.end() ? kInvalidMoveIndex : it->second;
      }();
      if (fm_move_index == kInvalidMoveIndex) {
        continue;
      }

      GlobalMove &fm_move = fm_moves[fm_move_index];
      if (!fm_move.valid || fm_move.to != rebalancing_move.from) {
        continue;
      }

      if (fm_move.from == rebalancing_move.to) {
        fm_move.valid = false;
        rebalancing_move.valid = false;
      } else {
        rebalancing_move.from = fm_move.from;
        fm_move.valid = false;
      }
    }

    std::vector<std::vector<GlobalMove>> rebalancing_moves_by_block(p_graph.k());
    for (const GlobalMove &move : rebalancing_moves) {
      if (move.valid) {
        rebalancing_moves_by_block[move.from].push_back(move);
      }
    }

    std::vector<BlockWeight> block_weights = round_start_block_weights;

    std::vector<std::size_t> next_rebalancing_move(p_graph.k(), 0);
    std::vector<GlobalMove> interleaved_moves;
    interleaved_moves.reserve(fm_moves.size() + rebalancing_moves.size());

    auto apply_to_block_weights = [&](const GlobalMove &move) {
      const NodeWeight weight = graph.node_weight(move.node);
      block_weights[move.from] -= weight;
      block_weights[move.to] += weight;
    };

    auto insert_moves_to_balance_block = [&](auto &self, const BlockID block) -> void {
      auto &moves = rebalancing_moves_by_block[block];
      std::size_t &next = next_rebalancing_move[block];

      while (block_weights[block] > p_ctx.max_block_weight(block) && next < moves.size()) {
        const GlobalMove move = moves[next++];
        interleaved_moves.push_back(move);
        apply_to_block_weights(move);

        if (block_weights[move.to] > p_ctx.max_block_weight(move.to)) {
          self(self, move.to);
        }
      }
    };

    for (const BlockID block : p_graph.blocks()) {
      insert_moves_to_balance_block(insert_moves_to_balance_block, block);
    }

    for (const GlobalMove &move : fm_moves) {
      if (!move.valid) {
        continue;
      }

      interleaved_moves.push_back(move);
      apply_to_block_weights(move);
      insert_moves_to_balance_block(insert_moves_to_balance_block, move.to);
    }

    for (const BlockID block : p_graph.blocks()) {
      auto &moves = rebalancing_moves_by_block[block];
      std::size_t &next = next_rebalancing_move[block];
      while (next < moves.size()) {
        interleaved_moves.push_back(moves[next++]);
      }
    }

    _shared->round_moves.clear();
    for (const GlobalMove &move : interleaved_moves) {
      _shared->round_moves.push_back(move);
    }
  }

  [[nodiscard]] EdgeWeight rollback_to_best_prefix_using_adjacency(
      const Graph &graph,
      PartitionedGraph &p_graph,
      const PartitionContext &p_ctx,
      const std::vector<BlockWeight> &round_start_block_weights,
      const EdgeWeight round_start_cut
  ) const {
    const std::size_t num_moves = _shared->round_moves.size();

    // Each phase locks a vertex after moving it. Interleaving merges its FM and
    // rebalancing moves (or cancels a round trip), leaving distinct moved vertices.
    const bool parallel_scoring = num_moves >= 256;
    std::vector<EdgeWeight> gains;
    auto &move_index = _shared->shared_pq_handles;
    constexpr auto invalid = SharedBinaryMaxHeap<EdgeWeight>::kInvalidID;
    if (parallel_scoring) {
      // The worker heaps have been cleared. Their invalid handles can temporarily
      // index the moves without allocating or clearing a graph-sized array.
      gains.resize(num_moves);
      tbb::parallel_for<std::size_t>(0, num_moves, [&](const std::size_t i) {
        GlobalMove &move = _shared->round_moves[i];
        if (move.valid && p_graph.block(move.node) == move.to) {
          KASSERT(move_index[move.node] == invalid);
          move_index[move.node] = i;
        } else {
          move.valid = false;
        }
      });
      tbb::parallel_for<std::size_t>(0, num_moves, [&](const std::size_t i) {
        const GlobalMove move = _shared->round_moves[i];
        if (!move.valid) {
          return;
        }
        // Labels still represent the final partition. Later moves have not
        // happened yet at prefix i, so use their source on the shared edge.
        EdgeWeight gain = 0;
        graph.adjacent_nodes(move.node, [&](const NodeID v, const EdgeWeight w) {
          const std::size_t j = move_index[v];
          const BlockID block =
              (j != invalid && j >= i) ? _shared->round_moves[j].from : p_graph.block(v);
          gain += (block == move.to) ? w : (block == move.from) ? -w : 0;
        });
        gains[i] = gain;
      });
    } else {
      tbb::parallel_for<std::size_t>(0, num_moves, [&](const std::size_t i) {
        const GlobalMove move = _shared->round_moves[i];
        if (move.valid && p_graph.block(move.node) == move.to) {
          p_graph.set_block(move.node, move.from);
        }
      });
      KASSERT(
          round_start_cut == metrics::edge_cut(p_graph), "incorrect initial labels", assert::heavy
      );
    }

    std::vector<BlockWeight> block_weights = round_start_block_weights;
    std::size_t infeasible_blocks = 0;
    for (const BlockID block : p_graph.blocks()) {
      infeasible_blocks += block_weights[block] > p_ctx.max_block_weight(block) ||
                           block_weights[block] < p_ctx.min_block_weight(block);
    }

    EdgeWeight current_cut = round_start_cut;
    EdgeWeight best_cut = round_start_cut;
    BlockWeight best_heaviest_block_weight =
        *std::max_element(block_weights.begin(), block_weights.end());
    std::size_t best_prefix = 0;
    std::vector<std::uint8_t> applied_moves(num_moves, 0);

    auto update_block_weight = [&](const BlockID block, const BlockWeight new_weight) {
      const bool was_infeasible = block_weights[block] > p_ctx.max_block_weight(block) ||
                                  block_weights[block] < p_ctx.min_block_weight(block);
      block_weights[block] = new_weight;
      const bool is_infeasible = block_weights[block] > p_ctx.max_block_weight(block) ||
                                 block_weights[block] < p_ctx.min_block_weight(block);

      infeasible_blocks += is_infeasible && !was_infeasible;
      infeasible_blocks -= was_infeasible && !is_infeasible;
    };

    for (std::size_t i = 0; i < num_moves; ++i) {
      const GlobalMove move = _shared->round_moves[i];
      if (!move.valid) {
        continue;
      }
      if (!parallel_scoring && p_graph.block(move.node) != move.from) {
        continue;
      }

      current_cut -= parallel_scoring
                         ? gains[i]
                         : compute_move_gain(graph, p_graph, move.node, move.from, move.to);

      const NodeWeight weight = graph.node_weight(move.node);
      update_block_weight(move.from, block_weights[move.from] - weight);
      update_block_weight(move.to, block_weights[move.to] + weight);
      if (!parallel_scoring) {
        p_graph.set_block(move.node, move.to);
      }
      applied_moves[i] = 1;

      if (infeasible_blocks == 0 && current_cut <= best_cut) {
        const BlockWeight heaviest_block_weight =
            *std::max_element(block_weights.begin(), block_weights.end());
        if (current_cut < best_cut ||
            (current_cut == best_cut && heaviest_block_weight < best_heaviest_block_weight)) {
          best_cut = current_cut;
          best_heaviest_block_weight = heaviest_block_weight;
          best_prefix = i + 1;
        }
      }
    }

    tbb::parallel_for<std::size_t>(0, num_moves, [&](const std::size_t i) {
      if (!applied_moves[i]) {
        return;
      }
      const GlobalMove move = _shared->round_moves[i];
      if (parallel_scoring) {
        move_index[move.node] = invalid;
      }
      if (i >= best_prefix && p_graph.block(move.node) == move.to) {
        _shared->gain_cache.move(move.node, move.to, move.from);
        p_graph.set_block(move.node, move.from);
      }
    });

    return best_cut;
  }

  FMParameters _ctx;
  const KwayFMRefinementContext &_fm_ctx;

  std::unique_ptr<ufm::SharedData<GainCache>> _shared;
};

template <typename Graph>
bool use_on_the_fly_gains(const Graph &graph, const PartitionedGraph &p_graph) {
  constexpr NodeID kSamples = 256;
  // Large sparse levels spend most of their refinement time materializing
  // connectivity for rows the localized search will never access.
  if (graph.n() >= 32768 && p_graph.k() <= 64 && static_cast<double>(graph.m()) < 6.0 * graph.n() &&
      graph.max_degree() <= 2048) {
    return true;
  }
  if (graph.n() < 4096 || graph.is_edge_weighted() || p_graph.k() > 32 || graph.max_degree() > 64 ||
      static_cast<double>(graph.m()) > 8.0 * graph.n()) {
    return false;
  }

  // Localized searches on a thin boundary touch few short neighborhoods. Sample the starting
  // partition before paying for the hash cache and its initialization on every vertex.
  const NodeID stride = graph.n() / kSamples;
  NodeID border_samples = 0;
  for (NodeID i = 0; i < kSamples; ++i) {
    const NodeID u = i * stride + stride / 2;
    const BlockID from = p_graph.block(u);
    graph.adjacent_nodes(u, [&](const NodeID v) {
      if (p_graph.block(v) == from) {
        return false;
      }
      ++border_samples;
      return true;
    });
    if (border_samples > 4) {
      return false;
    }
  }
  return true;
}

template <typename Graph, template <typename> typename GainCache>
bool run_fm_search(
    FMParameters ctx, const Graph &graph, PartitionedGraph &p_graph, const PartitionContext &p_ctx
) {
  UnconstrainedFMRefinerCore<Graph, GainCache> core(ctx);
  core.initialize(graph);
  return core.refine(graph, p_graph, p_ctx);
}

template <typename Graph>
bool search_with_gain_cache(
    FMParameters ctx, const Graph &graph, PartitionedGraph &p_graph, const PartitionContext &p_ctx
) {
  if (ctx.config.gain_cache_strategy == GainCacheStrategy::AUTO &&
      use_on_the_fly_gains(graph, p_graph)) {
    return run_fm_search<Graph, AdjacentOnTheFlyGainCache>(ctx, graph, p_graph, p_ctx);
  }

  if (ctx.config.gain_cache_strategy == GainCacheStrategy::COMPACT_HASHING ||
      ctx.config.gain_cache_strategy == GainCacheStrategy::AUTO) {
    return run_fm_search<Graph, LargeKCompactHashingGainCache>(ctx, graph, p_graph, p_ctx);
  }

  switch (ctx.config.gain_cache_strategy) {
  case GainCacheStrategy::SPARSE:
    return run_fm_search<Graph, NormalSparseGainCache>(ctx, graph, p_graph, p_ctx);

#ifdef KAMINPAR_EXPERIMENTAL
  case GainCacheStrategy::COMPACT_HASHING_LARGE_K:
    return run_fm_search<Graph, LargeKCompactHashingGainCache>(ctx, graph, p_graph, p_ctx);

  case GainCacheStrategy::SPARSE_LARGE_K:
    return run_fm_search<Graph, LargeKSparseGainCache>(ctx, graph, p_graph, p_ctx);

  case GainCacheStrategy::HASHING:
    return run_fm_search<Graph, NormalHashingGainCache>(ctx, graph, p_graph, p_ctx);

  case GainCacheStrategy::HASHING_LARGE_K:
    return run_fm_search<Graph, LargeKHashingGainCache>(ctx, graph, p_graph, p_ctx);

  case GainCacheStrategy::DENSE:
    return run_fm_search<Graph, NormalDenseGainCache>(ctx, graph, p_graph, p_ctx);

  case GainCacheStrategy::DENSE_LARGE_K:
    return run_fm_search<Graph, LargeKDenseGainCache>(ctx, graph, p_graph, p_ctx);

  case GainCacheStrategy::ON_THE_FLY:
    return run_fm_search<Graph, NormalOnTheFlyGainCache>(ctx, graph, p_graph, p_ctx);
#endif // KAMINPAR_EXPERIMENTAL

  default:
    LOG_WARNING << "The selected gain cache strategy '"
                << stringify_enum(ctx.config.gain_cache_strategy)
                << "' is not available in this build. Rebuild with experimental features enabled.";
    LOG_WARNING << "Using the default gain cache strategy '"
                << stringify_enum(GainCacheStrategy::COMPACT_HASHING) << "' instead.";
    [[fallthrough]];

  case GainCacheStrategy::COMPACT_HASHING:
    return run_fm_search<Graph, NormalCompactHashingGainCache>(ctx, graph, p_graph, p_ctx);
  }
}

} // namespace

UnconstrainedFMRefiner::UnconstrainedFMRefiner(FMParameters ctx) : _ctx(ctx) {}

std::string UnconstrainedFMRefiner::name() const {
  return "Unconstrained FM";
}

bool UnconstrainedFMRefiner::refine(PartitionedGraph &p_graph, const PartitionContext &p_ctx) {
  SCOPED_TIMER("FM");
  auto search_with = [&](PartitionedGraph &partition, FMParameters ctx) {
    return reified(partition.graph(), [&]<typename G>(const G &graph) {
      return search_with_gain_cache<const G>(ctx, graph, partition, p_ctx);
    });
  };
  auto search = [&](PartitionedGraph &partition) {
    return search_with(partition, _ctx);
  };
  const auto &fm = _ctx.config;
  const auto &graph = p_graph.graph();
  const bool fine_level = graph.n() == _ctx.input_partition.n;
  const bool sparse_level = static_cast<std::uint64_t>(graph.m()) < 6ull * graph.n();
  // A small number of expensive edges can dominate the cut on weighted inputs.
  // Local samples cannot reliably rule out profitable coordinated transfers there.
  const bool weighted_input =
      _ctx.input_partition.total_edge_weight != static_cast<EdgeWeight>(_ctx.input_partition.m);
  // On bounded-degree meshes, distant parts of the interface can still improve
  // after searches around the last accepted moves have stalled.
  const bool bounded_degree_fine_level = fine_level && graph.n() >= 4096 && !sparse_level &&
                                         graph.underlying_graph()->max_degree() <= 64;
  if ((weighted_input || bounded_degree_fine_level) && fm.num_seed_nodes == 0 &&
      fm.gain_cache_strategy == GainCacheStrategy::AUTO) {
    auto config = fm;
    config.num_seed_nodes = sparse_level ? 25 : 75;
    const FMParameters full_search{config, _ctx.input_partition, _ctx.num_threads};
    const bool improved = search_with(p_graph, full_search);
    if (!weighted_input || !fine_level || p_graph.k() != _ctx.input_partition.k ||
        fm.num_iterations <= 0 || !metrics::is_balanced(p_graph, p_ctx) ||
        !metrics::is_min_balanced(p_graph, p_ctx)) {
      return improved;
    }

    // At a high weighted cut, try another frontier from the feasible incumbent.
    // The graph counts each edge twice, so this tests a quarter of its weight.
    const EdgeWeight high_cut = graph.total_edge_weight() / 8;
    if (metrics::edge_cut(p_graph) <= high_cut) {
      return improved;
    }
    const bool improved_on_restart = search_with(p_graph, full_search);
    if (metrics::edge_cut(p_graph) <= high_cut) {
      return improved || improved_on_restart;
    }

    // Jet can make coordinated moves when a second localized search stalls.
    JetRefinementContext jet;
    jet.num_iterations = 2 * std::min(fm.num_iterations, 6);
    JetRefiner polish(jet, fm.gain_cache_parameters());
    polish.initialize(graph);
    return polish.refine(p_graph, p_ctx) || improved_on_restart || improved;
  }
  if (fm.num_iterations > 0 && fm.num_seed_nodes == 0 &&
      fm.gain_cache_strategy == GainCacheStrategy::AUTO && metrics::is_balanced(p_graph, p_ctx) &&
      metrics::is_min_balanced(p_graph, p_ctx)) {
    const auto outcome = reified(p_graph.graph(), [&](const auto &graph) -> std::optional<bool> {
      if (const auto reduced = ufm::refine_small_boundary(graph, p_graph, search)) {
        return reduced;
      }
      if (const auto probe = ufm::try_interface_probe(graph, p_graph, p_ctx)) {
        return probe->run_search ? (search(p_graph) || probe->gain > 0) : probe->gain > 0;
      }
      return std::nullopt;
    });
    if (outcome) {
      return *outcome;
    }
  }
  return search(p_graph);
}

constinit const RefinerComponent ufm_refiner_component{
    .id = RefinementAlgorithm::UNCONSTRAINED_FM,
    .name = "unconstrained-fm",
    .aliases = {"ufm"},
    .capabilities =
        {.storage = component::Storage::CSR | component::Storage::COMPRESSED,
         .minimum_weights = component::MinimumWeights::SUPPORTED,
         .restricted_communities = false},
    .make = [](RefinerInputs inputs) -> std::unique_ptr<Refiner> {
      return std::make_unique<UnconstrainedFMRefiner>(
          FMParameters{inputs.config.kway_fm, inputs.partition, inputs.parallel.num_threads}
      );
    },
};

} // namespace kaminpar::shm
