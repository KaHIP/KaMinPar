/*******************************************************************************
 * Public library interface of KaMinPar.
 *
 * @file:   kaminpar.h
 * @author: Daniel Seemaier
 * @date:   13.03.2023
 ******************************************************************************/
#ifndef KAMINPAR_H
#define KAMINPAR_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include <tbb/global_control.h>

#include "component_info.h"

#define KAMINPAR_VERSION_MAJOR 3
#define KAMINPAR_VERSION_MINOR 7
#define KAMINPAR_VERSION_PATCH 3

namespace kaminpar::shm {

#ifdef KAMINPAR_64BIT_NODE_IDS
using NodeID = std::uint64_t;
#else  // KAMINPAR_64BIT_NODE_IDS
using NodeID = std::uint32_t;
#endif // KAMINPAR_64BIT_NODE_IDS

#ifdef KAMINPAR_64BIT_EDGE_IDS
using EdgeID = std::uint64_t;
#else  // KAMINPAR_64BIT_EDGE_IDS
using EdgeID = std::uint32_t;
#endif // KAMINPAR_64BIT_EDGE_IDS

#ifdef KAMINPAR_64BIT_WEIGHTS
using NodeWeight = std::int64_t;
using EdgeWeight = std::int64_t;
using UnsignedEdgeWeight = std::uint64_t;
using UnsignedNodeWeight = std::uint64_t;
#else  // KAMINPAR_64BIT_WEIGHTS
using NodeWeight = std::int32_t;
using UnsignedNodeWeight = std::uint32_t;
using EdgeWeight = std::int32_t;
using UnsignedEdgeWeight = std::uint32_t;
#endif // KAMINPAR_64BIT_WEIGHTS

using BlockID = std::uint32_t;
using BlockWeight = NodeWeight;

constexpr BlockID kInvalidBlockID = std::numeric_limits<BlockID>::max();
constexpr NodeID kInvalidNodeID = std::numeric_limits<NodeID>::max();
constexpr EdgeID kInvalidEdgeID = std::numeric_limits<EdgeID>::max();
constexpr NodeWeight kInvalidNodeWeight = std::numeric_limits<NodeWeight>::max();
constexpr EdgeWeight kInvalidEdgeWeight = std::numeric_limits<EdgeWeight>::max();
constexpr BlockWeight kInvalidBlockWeight = std::numeric_limits<BlockWeight>::max();

enum class NodeOrdering {
  NATURAL,
  DEGREE_BUCKETS,
  EXTERNAL_DEGREE_BUCKETS,
  IMPLICIT_DEGREE_BUCKETS
};

enum class EdgeOrdering {
  NATURAL,
  COMPRESSION
};

//
// Coarsening
//

enum class CoarseningAlgorithm {
  NOOP,
  BASIC_CLUSTERING,
  OVERLAY_CLUSTERING,
  SPARSIFICATION_CLUSTERING,
};

enum class ClusteringAlgorithm {
  NOOP,
  LABEL_PROPAGATION,
  HEAVY_EDGE_MATCHING,
};

enum class ClusterWeightLimit {
  EPSILON_BLOCK_WEIGHT,
  BLOCK_WEIGHT,
  ONE,
  ZERO,
};

enum class LabelPropagationRatingAggregation {
  LOCAL = 0,
  DEFERRED_PARALLEL = 1,
};

enum class LabelPropagationIterationOrder {
  CHUNK_SHUFFLED,
  IN_ORDER,
};

enum class TwoHopStrategy {
  // Keep values stable for existing numeric configuration files.
  MATCH = 1,
  MATCH_THREADWISE = 2,
  CLUSTER = 3,
  CLUSTER_THREADWISE = 4,
};

enum class ContractionAlgorithm {
  BUFFERED,
  UNBUFFERED,
  UNBUFFERED_NAIVE,
};

enum class ContractionImplementation {
  SINGLE_PHASE,
  TWO_PHASE,
  GROWING_HASH_TABLES
};

struct LabelPropagationCoarseningContext {
  std::size_t num_iterations = 5;

  LabelPropagationIterationOrder iteration_order = LabelPropagationIterationOrder::CHUNK_SHUFFLED;
  LabelPropagationRatingAggregation rating_aggregation =
      LabelPropagationRatingAggregation::DEFERRED_PARALLEL;

  TwoHopStrategy two_hop_strategy = TwoHopStrategy::MATCH_THREADWISE;
  double two_hop_threshold = 0.5;
};

struct ContractionCoarseningContext {
  ContractionAlgorithm algorithm = ContractionAlgorithm::UNBUFFERED;
  ContractionImplementation unbuffered_implementation = ContractionImplementation::TWO_PHASE;

  double edge_buffer_fill_fraction = 1.0;
};

struct ClusterCoarseningContext {
  ClusteringAlgorithm algorithm = ClusteringAlgorithm::LABEL_PROPAGATION;
  LabelPropagationCoarseningContext lp;

  ClusterWeightLimit cluster_weight_limit = ClusterWeightLimit::EPSILON_BLOCK_WEIGHT;
  double cluster_weight_multiplier = 1.0;

  double shrink_factor = std::numeric_limits<double>::max();

  std::size_t max_mem_free_coarsening_level = 1;

  bool forced_kc_level = false;
  bool forced_pc_level = false;
  double forced_level_upper_factor = 10.0;
  double forced_level_lower_factor = 1.1;
};

struct OverlayClusterCoarseningContext {
  int num_levels = 1;
  int max_level = std::numeric_limits<int>::max();
};

enum class SparsificationAlgorithm {
  WEIGHT_THRESHOLD,
  WEIGHTED_UNIFORM_RANDOM_SAMPLING,
};

struct SparsificationClusterCoarseningContext {
  double density_target_factor = 0.5;
  double edge_target_factor = 0.5;
  double laziness_factor = 4.0;
  SparsificationAlgorithm algorithm = SparsificationAlgorithm::WEIGHT_THRESHOLD;
};

struct CoarseningContext {
  CoarseningAlgorithm algorithm = CoarseningAlgorithm::BASIC_CLUSTERING;

  ClusterCoarseningContext clustering;
  OverlayClusterCoarseningContext overlay_clustering;
  SparsificationClusterCoarseningContext sparsification_clustering;

  ContractionCoarseningContext contraction;

  NodeID contraction_limit = 2000;
  double convergence_threshold = 0.05;
};

//
// Refinement
//

enum class RefinementAlgorithm {
  NOOP,
  OVERLOAD_BALANCER,
  UNDERLOAD_BALANCER,
  LABEL_PROPAGATION,
  UNCONSTRAINED_LABEL_PROPAGATION,
  KWAY_FM,
  UNCONSTRAINED_FM,
  TWOWAY_FLOW,
  JET,
};

struct LabelPropagationRefinementContext {
  std::size_t num_iterations = 5;

  LabelPropagationIterationOrder iteration_order = LabelPropagationIterationOrder::IN_ORDER;

  double unconstrained_min_improvement_factor = 0.001;
  bool unconstrained_weak_strong_balancing = false;
};

enum class GainCacheStrategy {
  COMPACT_HASHING,
  COMPACT_HASHING_LARGE_K,
  SPARSE,
  SPARSE_LARGE_K,
  HASHING,
  HASHING_LARGE_K,
  DENSE,
  DENSE_LARGE_K,
  ON_THE_FLY,
  // Select a cache for the FM variant and the current graph level.
  AUTO,
};

struct GainCacheParameters {
  EdgeID constant_high_degree_threshold = 0;
  double k_based_high_degree_threshold = 1.0;
};

struct KwayFMRefinementContext {
  // Zero selects algorithm-specific defaults; positive values are used verbatim.
  NodeID num_seed_nodes = 10;
  double alpha = 1.0;
  int num_iterations = 10;
  bool unlock_locally_moved_nodes = true;
  bool unlock_seed_nodes = true;
  bool use_exact_abortion_threshold = false;
  double abortion_threshold = 0.999;

  int unconstrained_num_iterations = 8;
  double unconstrained_min_improvement = 0.002;
  double unconstrained_penalty_min = 0.2;
  double unconstrained_penalty_max = 1.0;
  double unconstrained_rebalancing_node_inclusion_threshold = 0.7;
  double unconstrained_upper_bound = 0.0;

  GainCacheStrategy gain_cache_strategy = GainCacheStrategy::COMPACT_HASHING;
  EdgeID constant_high_degree_threshold = 0;
  double k_based_high_degree_threshold = 1.0;

  int minimal_parallelism = std::numeric_limits<int>::max();

  bool dbg_compute_batch_stats = false;
  bool dbg_report_progress = false;

  [[nodiscard]] GainCacheParameters gain_cache_parameters() const {
    return {constant_high_degree_threshold, k_based_high_degree_threshold};
  }

  [[nodiscard]] NodeID num_seed_nodes_for_fm() const {
    return num_seed_nodes == 0 ? 75 : num_seed_nodes;
  }

  [[nodiscard]] NodeID num_seed_nodes_for_ufm(const NodeID n, const EdgeID m) const {
    if (num_seed_nodes != 0) {
      return num_seed_nodes;
    }
    const NodeID minimum = std::uint64_t{m} < 6 * std::uint64_t{n} ? 25 : 75;
    // Combine more seeds on large levels to amortize unsuccessful localized searches.
    return std::clamp<NodeID>(n / 256, minimum, minimum == 25 ? 100 : 240);
  }
};

struct FlowSchedulerContext {
  bool parallel = true;
  bool deterministic = false;
  double parallel_search_multiplier = 1;

  bool skip_unpromising_cuts = false;
  bool skip_small_cuts = false;
  EdgeWeight small_cut_threshold = 10;
};

struct FlowNetworkConstructionContext {
  bool deterministic = false;
  NodeID small_graph_threshold = 131072;

  double border_region_scaling_factor = 16;
  NodeID max_border_distance = 10;
};

struct PreflowPushContext {
  double global_relabeling_frequency = 3;
  bool parallel_blocking_resolution = false;
  NodeID sequential_discharge_threshold = 1024;
};

struct PiercingHeuristicContext {
  bool deterministic = false;

  bool determine_distance_from_cut = true;
  bool fallback_heuristic = true;

  bool bulk_piercing = true;
  double bulk_piercing_shrinking_factor = 0.55;
  NodeID bulk_piercing_round_threshold = 5;
};

struct FlowCutterContext {
  bool use_whfc = false;

  NodeID small_flow_network_threshold = 131072;
  PreflowPushContext flow;
  PiercingHeuristicContext piercing;
};

struct TwowayFlowRefinementContext {
  double min_round_improvement_factor = 0.001;
  std::size_t max_num_rounds = std::numeric_limits<std::size_t>::max();
  std::size_t time_limit = std::numeric_limits<std::size_t>::max();

  bool run_sequentially = false;
  bool free_memory_after_round = false;

  FlowSchedulerContext scheduler;
  FlowNetworkConstructionContext construction;
  FlowCutterContext flow_cutter;
};

enum class JetBalancingAlgorithm {
  OVERLOAD,
  JET
};

struct JetRefinementContext {
  int num_iterations = 0;
  int num_fruitless_iterations = 12;
  double fruitless_threshold = 0.999;
  int num_rounds_on_fine_level = 1;
  int num_rounds_on_coarse_level = 1;
  double initial_gain_temp_on_fine_level = 0.25;
  double final_gain_temp_on_fine_level = 0.25;
  double initial_gain_temp_on_coarse_level = 0.75;
  double final_gain_temp_on_coarse_level = 0.75;

  GainCacheStrategy gain_cache_strategy = GainCacheStrategy::SPARSE;
  JetBalancingAlgorithm balancing_algorithm = JetBalancingAlgorithm::JET;
};

struct RefinementContext {
  std::vector<RefinementAlgorithm> algorithms;

  LabelPropagationRefinementContext lp;
  KwayFMRefinementContext kway_fm;
  TwowayFlowRefinementContext twoway_flow;
  JetRefinementContext jet;

  [[nodiscard]] bool includes_algorithm(const RefinementAlgorithm algorithm) const {
    return std::find(algorithms.begin(), algorithms.end(), algorithm) != algorithms.end();
  }
};

//
// Initial Partitioning
//

struct InitialCoarseningContext {
  NodeID contraction_limit = 20;
  double convergence_threshold = 0.05;
  NodeID large_degree_threshold = 1000000;

  ClusterWeightLimit cluster_weight_limit = ClusterWeightLimit::BLOCK_WEIGHT;
  double cluster_weight_multiplier = 1.0 / 12.0;
};

enum class InitialRefinementAlgorithm {
  NOOP,
  TWOWAY_SIMPLE_FM,
  TWOWAY_ADAPTIVE_FM,
  TWOWAY_FLOW,
};

struct InitialFMRefinementContext {
  NodeID num_fruitless_moves = 100;
  double alpha = 1.0;

  std::size_t num_iterations = 5;
  double improvement_abortion_threshold = 0.0001;
};

struct InitialRefinementContext {
  std::vector<InitialRefinementAlgorithm> algorithms{InitialRefinementAlgorithm::TWOWAY_SIMPLE_FM};

  InitialFMRefinementContext fm;
  TwowayFlowRefinementContext twoway_flow = [] {
    TwowayFlowRefinementContext flow{};
    flow.run_sequentially = true;
    flow.scheduler.parallel = false;
    return flow;
  }();
};

enum class InitialBipartitioningAlgorithm {
  BFS_ALTERNATING,
  BFS_LIGHTER_BLOCK,
  BFS_LONGER_QUEUE,
  BFS_SHORTER_QUEUE,
  BFS_SEQUENTIAL,
  GREEDY_GRAPH_GROWING,
  RANDOM,
};

struct InitialPoolPartitionerContext {
  InitialRefinementContext refinement;

  double repetition_multiplier = 1.0;

  // Zero selects the automatic budget for the requested number of blocks.
  // Explicit bounds retain the fixed-budget behavior of earlier releases.
  int min_num_repetitions = 0;
  int min_num_non_adaptive_repetitions = 0;
  int max_num_repetitions = 0;
  int num_seed_iterations = 1;

  bool use_adaptive_bipartitioner_selection = true;

  bool enable_bfs_bipartitioner = true;
  bool enable_ggg_bipartitioner = true;
  bool enable_random_bipartitioner = true;

  // Empty selects the default portfolio using the three family switches above.
  std::vector<InitialBipartitioningAlgorithm> algorithms;
};

struct InitialPartitioningContext {
  InitialCoarseningContext coarsening;
  InitialPoolPartitionerContext pool;
  InitialRefinementContext refinement;

  bool refine_pool_partition = false;
  bool use_adaptive_epsilon = true;
};

//
// Application level
//

struct PartitionContext {
  NodeID n = kInvalidNodeID;
  EdgeID m = kInvalidEdgeID;
  NodeWeight original_total_node_weight = kInvalidNodeWeight;
  NodeWeight total_node_weight = kInvalidNodeWeight;
  EdgeWeight total_edge_weight = kInvalidEdgeWeight;
  NodeWeight max_node_weight = kInvalidNodeWeight;

  BlockID k;

  [[nodiscard]] BlockWeight min_block_weight(const BlockID block) const {
    return _min_block_weights.empty() ? 0 : _min_block_weights[block];
  }

  [[nodiscard]] bool has_min_block_weights() const {
    return !_min_block_weights.empty();
  }

  [[nodiscard]] BlockWeight perfectly_balanced_block_weight(const BlockID block) const {
    return std::ceil(1.0 * _unrelaxed_max_block_weights[block] / (1 + inferred_epsilon()));
  }

  [[nodiscard]] std::span<const BlockWeight> max_block_weights() const {
    return _max_block_weights;
  }

  [[nodiscard]] BlockWeight max_block_weight(const BlockID block) const {
    return _max_block_weights[block];
  }

  [[nodiscard]] BlockWeight total_max_block_weights(const BlockID begin, const BlockID end) const {
    if (_uniform_block_weights) {
      return _max_block_weights[begin] * (end - begin);
    }

    return std::accumulate(
        _max_block_weights.begin() + begin,
        _max_block_weights.begin() + end,
        static_cast<BlockWeight>(0)
    );
  }

  [[nodiscard]] BlockWeight
  total_unrelaxed_max_block_weights(const BlockID begin, const BlockID end) const {
    if (_uniform_block_weights) {
      return (1.0 + inferred_epsilon()) * std::ceil(1.0 * (end - begin) * total_node_weight / k);
    }

    return std::accumulate(
        _unrelaxed_max_block_weights.begin() + begin,
        _unrelaxed_max_block_weights.begin() + end,
        static_cast<BlockWeight>(0)
    );
  }

  [[nodiscard]] double epsilon() const {
    return _epsilon < 0.0 ? inferred_epsilon() : _epsilon;
  }

  [[nodiscard]] double infer_epsilon(const NodeWeight actual_total_node_weight) const {
    if (actual_total_node_weight == 0) {
      return 0.0;
    }
    if (_uniform_block_weights) {
      const double max = (1.0 + _epsilon) * std::ceil(1.0 * original_total_node_weight / k);
      return max / std::ceil(1.0 * actual_total_node_weight / k) - 1.0;
    }

    return 1.0 * _total_max_block_weights / actual_total_node_weight - 1.0;
  }

  [[nodiscard]] double inferred_epsilon() const {
    return infer_epsilon(total_node_weight);
  }

  void set_epsilon(const double eps) {
    _epsilon = eps;
  }

  [[nodiscard]] bool has_epsilon() const {
    return _epsilon > 0.0;
  }

  [[nodiscard]] bool has_uniform_block_weights() const {
    return _uniform_block_weights;
  }

  void
  setup(const class Graph &graph, BlockID k, double epsilon, bool relax_max_block_weights = false);

  void setup(
      const class Graph &graph,
      std::vector<BlockWeight> max_block_weights,
      bool relax_max_block_weights = false
  );

  void setup_min_block_weights(double min_epsilon);
  void setup_min_block_weights(std::vector<BlockWeight> min_block_weights);

  void clear_min_block_weights() {
    _min_block_weights.clear();
    _uniform_min_block_weights = true;
  }

  [[nodiscard]] bool has_uniform_min_block_weights() const {
    return _uniform_min_block_weights;
  }

private:
  std::vector<BlockWeight> _max_block_weights{};
  std::vector<BlockWeight> _unrelaxed_max_block_weights{};

  BlockWeight _total_max_block_weights = 0;
  double _epsilon = -1.0;
  bool _uniform_block_weights = false;

  std::vector<BlockWeight> _min_block_weights{};
  bool _uniform_min_block_weights = true;
};

struct ParallelContext {
  int num_threads;
};

struct DebugContext {
  std::string graph_name;

  // Options for dumping coarse graphs and intermediate partitions
  std::string dump_graph_filename;
  std::string dump_partition_filename;
  bool dump_toplevel_graph;
  bool dump_toplevel_partition;
  bool dump_coarsest_graph;
  bool dump_coarsest_partition;
  bool dump_graph_hierarchy;
  bool dump_partition_hierarchy;
};

enum class PartitioningMode {
  DEEP,
  VCYCLE,
  RB,
  KWAY,
};

enum class DeepInitialPartitioningMode {
  SEQUENTIAL,
  ASYNCHRONOUS_PARALLEL,
  COMMUNITIES = 3,
};

enum class KwayInitialPartitioningMode {
  SEQUENTIAL,
  PARALLEL,
  LEGACY
};

struct PartitioningContext {
  PartitioningMode mode = PartitioningMode::DEEP;

  DeepInitialPartitioningMode deep_initial_partitioning_mode =
      DeepInitialPartitioningMode::ASYNCHRONOUS_PARALLEL;
  double deep_initial_partitioning_load = 1.0;
  int min_consecutive_seq_bipartitioning_levels = 1;
  bool refine_after_extending_partition = false;

  bool use_lazy_subgraph_memory = true;

  std::vector<BlockID> vcycles;
  bool restrict_vcycle_refinement = false;

  bool rb_enable_kway_toplevel_refinement = false;
  int rb_switch_to_seq_factor = 1;

  KwayInitialPartitioningMode kway_initial_partitioning_mode =
      KwayInitialPartitioningMode::PARALLEL;
};

struct GraphCompressionContext {
  // Preference for new input. Borrowing an array or setting an existing
  // graph preserves its representation without changing this preference.
  bool enabled = true;
  bool is_compressed = false;

  bool high_degree_encoding = false;
  NodeID high_degree_threshold = kInvalidNodeID;
  NodeID high_degree_part_length = kInvalidNodeID;
  bool interval_encoding = false;
  NodeID interval_length_treshold = kInvalidNodeID;
  bool streamvbyte_encoding = false;

  double compression_ratio = -1;
  std::int64_t size_reduction = -1;
  std::size_t num_high_degree_nodes = std::numeric_limits<std::size_t>::max();
  std::size_t num_high_degree_parts = std::numeric_limits<std::size_t>::max();
  std::size_t num_interval_nodes = std::numeric_limits<std::size_t>::max();
  std::size_t num_intervals = std::numeric_limits<std::size_t>::max();

  void setup(const class Graph &graph);
};

struct Context {
  GraphCompressionContext compression;
  NodeOrdering node_ordering;
  EdgeOrdering edge_ordering;

  PartitioningContext partitioning;
  PartitionContext partition;
  CoarseningContext coarsening;
  InitialPartitioningContext initial_partitioning;
  RefinementContext refinement;
  ParallelContext parallel;
  DebugContext debug;
};

//
// Configuration presets
//

std::unordered_set<std::string> get_preset_names();

Context create_context_by_preset_name(const std::string &name);

Context create_default_context();
Context create_fast_context();
Context create_eco_context();
Context create_strong_context();

Context create_terapart_context();
Context create_terapart_eco_context();
Context create_terapart_largek_context();

Context create_largek_fast_context();
Context create_largek_eco_context();
Context create_largek_strong_context();

Context create_jet_context(int rounds = 1);
Context create_noref_context();

Context create_vcycle_context(bool restrict_refinement = false);

Context create_esa21_smallk_context();
Context create_esa21_largek_context();
Context create_esa21_largek_fast_context();
Context create_esa21_strong_context();

Context create_mtkahypar_kway_context();
Context create_linear_time_kway_context();

//
// Graph compression interface
//

class AbstractGraph;
class CSRGraph;
class CompressedGraph;

class Graph {
public:
  using NodeID = kaminpar::shm::NodeID;
  using EdgeID = kaminpar::shm::EdgeID;
  using NodeWeight = kaminpar::shm::NodeWeight;
  using EdgeWeight = kaminpar::shm::EdgeWeight;

  Graph() = default;
  Graph(std::unique_ptr<AbstractGraph> graph);

  ~Graph();

  Graph(Graph &&) noexcept;
  Graph &operator=(Graph &&) noexcept;

  Graph(const Graph &) = delete;
  Graph &operator=(const Graph &) = delete;

  [[nodiscard]] NodeID n() const;
  [[nodiscard]] EdgeID m() const;

  [[nodiscard]] bool is_node_weighted() const;
  [[nodiscard]] NodeWeight max_node_weight() const;
  [[nodiscard]] NodeWeight total_node_weight() const;

  [[nodiscard]] bool is_edge_weighted() const;
  [[nodiscard]] EdgeWeight total_edge_weight() const;

  [[nodiscard]] bool sorted() const;

  void set_level(int level);
  [[nodiscard]] int level() const;

  [[nodiscard]] component::Storage storage() const;
  [[nodiscard]] AbstractGraph *underlying_graph();
  [[nodiscard]] const AbstractGraph *underlying_graph() const;

  [[nodiscard]] CSRGraph &csr_graph();
  [[nodiscard]] const CSRGraph &csr_graph() const;
  [[nodiscard]] bool is_csr() const;

  [[nodiscard]] CompressedGraph &compressed_graph();
  [[nodiscard]] const CompressedGraph &compressed_graph() const;
  [[nodiscard]] bool is_compressed() const;

private:
  std::unique_ptr<AbstractGraph> _underlying_graph;
  int _level = 0;
};

[[nodiscard]] Graph compress(
    std::span<const EdgeID> nodes,
    std::span<const NodeID> edges,
    std::span<const NodeWeight> node_weights = {},
    std::span<const NodeWeight> edge_weights = {},
    bool sorted = false
);

[[nodiscard]] Graph parallel_compress(
    std::span<const EdgeID> nodes,
    std::span<const NodeID> edges,
    std::span<const NodeWeight> node_weights = {},
    std::span<const NodeWeight> edge_weights = {},
    bool sorted = false
);

template <typename DegreeFetcher, typename NeighborhoodFetcher>
  requires std::invocable<DegreeFetcher, NodeID> &&
           std::convertible_to<std::invoke_result_t<DegreeFetcher, NodeID>, NodeID> &&
           std::invocable<NeighborhoodFetcher, NodeID, std::span<NodeID>>
[[nodiscard]] Graph parallel_compress(
    NodeID num_nodes,
    EdgeID num_edges,
    DegreeFetcher &&fetch_degree,
    NeighborhoodFetcher &&fetch_neighborhood,
    std::span<const NodeWeight> node_weights = {},
    bool sorted = false
);

template <typename DegreeFetcher, typename NeighborhoodFetcher>
  requires std::invocable<DegreeFetcher, NodeID> &&
           std::convertible_to<std::invoke_result_t<DegreeFetcher, NodeID>, NodeID> &&
           std::invocable<NeighborhoodFetcher, NodeID, std::span<std::pair<NodeID, EdgeWeight>>>
[[nodiscard]] Graph parallel_compress_weighted(
    NodeID num_nodes,
    EdgeID num_edges,
    DegreeFetcher &&fetch_degree,
    NeighborhoodFetcher &&fetch_neighborhood,
    std::span<const NodeWeight> node_weights = {},
    bool sorted = false
);

class CompressedGraphBuilder {
public:
  CompressedGraphBuilder(
      NodeID num_nodes,
      EdgeID num_edges,
      bool has_node_weights,
      bool has_edge_weights,
      bool sorted = false
  );

  void add_node(std::span<NodeID> neighbors);

  void add_node(std::span<std::pair<NodeID, EdgeWeight>> neighborhood);

  void add_node(std::span<NodeID> neighbors, std::span<EdgeWeight> edge_weights);

  void add_node_weight(NodeID node, NodeWeight weight);

  Graph build();

private:
  struct Impl;
  std::unique_ptr<Impl> _impl;
};

class ParallelCompressedGraphBuilder {
public:
  ParallelCompressedGraphBuilder(
      NodeID num_nodes,
      EdgeID num_edges,
      bool has_node_weights,
      bool has_edge_weights,
      bool sorted = false
  );

  void register_neighborhood(NodeID node, std::span<NodeID> neighbors);

  void register_neighborhood(NodeID node, std::span<std::pair<NodeID, EdgeWeight>> neighborhood);

  void register_neighborhood(
      NodeID node, std::span<NodeID> neighbors, std::span<EdgeWeight> edge_weights
  );

  void register_neighborhoods(
      NodeID node, std::span<EdgeID> nodes, std::span<std::pair<NodeID, EdgeWeight>> neighborhoods
  );

  void register_neighborhoods(
      NodeID node,
      std::span<EdgeID> nodes,
      std::span<NodeID> neighbors,
      std::span<EdgeWeight> edge_weights
  );

  void compute_offsets();

  void add_neighborhood(NodeID node, std::span<NodeID> neighbors);

  void add_neighborhood(NodeID node, std::span<std::pair<NodeID, EdgeWeight>> neighborhood);

  void
  add_neighborhood(NodeID node, std::span<NodeID> neighbors, std::span<EdgeWeight> edge_weights);

  void add_neighborhoods(
      NodeID node, std::span<EdgeID> nodes, std::span<std::pair<NodeID, EdgeWeight>> neighborhoods
  );

  void add_neighborhoods(
      NodeID node,
      std::span<EdgeID> nodes,
      std::span<NodeID> neighbors,
      std::span<EdgeWeight> edge_weights
  );

  void add_node_weight(NodeID node, NodeWeight weight);

  Graph build();

private:
  struct Impl;
  std::unique_ptr<Impl> _impl;
};

} // namespace kaminpar::shm

//
// Shared-memory partitioner interface
//

namespace kaminpar {

enum class OutputLevel : std::uint8_t {
  QUIET,       //! Disable all output to stdout.
  PROGRESS,    //! Continuously output progress information while partitioning.
  APPLICATION, //! Also output the application banner and context summary.
  EXPERIMENT,  //! Also output information only relevant for benchmarking.
  DEBUG,       //! Also output (a sane amount) of debug information.
};

class KaMinPar {
public:
  constexpr static double kDefaultEpsilon = 0.03;

  KaMinPar();
  KaMinPar(int num_threads, shm::Context ctx);

  KaMinPar(const KaMinPar &) = delete;
  KaMinPar &operator=(const KaMinPar &) = delete;

  KaMinPar(KaMinPar &&) noexcept = default;
  KaMinPar &operator=(KaMinPar &&) noexcept = default;

  ~KaMinPar();

  static void reseed(int seed);

  static int get_seed();

  /*!
   * Sets the verbosity of the partitioner.
   *
   * @param output_level Integer verbosity level, higher values mean more output.
   */
  void set_output_level(OutputLevel output_level);

  /*!
   * Sets the maximum depth of the timer tree. Only meaningful if the output level is set to
   * `APPLICATION` or `EXPERIMENT`.
   *
   * @param max_timer_depth The maximum depth of the timer stack.
   */
  void set_max_timer_depth(int max_timer_depth);

  /*!
   * Returns a non-const reference to the context object, which can be used to configure the
   * partitioning process.
   *
   * @return Reference to the context object.
   */
  shm::Context &context();

  /*!
   * Sets the graph to be partitioned by taking temporary ownership of the given pointers. In
   * particular, the partitioner keeps the graph in CSR and might modify the data pointed to.
   * The caller is responsible for freeing the memory.
   *
   * @param xadj Array of length `n + 1`, where `xadj[u]` points to the first neighbor of node `u`
   * in `adjncy`. In other words, the neighbors of `u` are `adjncy[xadj[u]..xadj[u+1]-1]`.
   * @param adjncy Array of length `xadj[n]` storing the neighbors of all nodes.
   * @param vwgt Array of length `n` storing the weight of each node. If the nodes are unweighted,
   * pass `nullptr`.
   * @param adjwgt Array of length `xadj[n]` storing the weight of each edge. Note that reverse
   * edges must be assigned the same weight. If the edges are unweighted, pass `nullptr`.
   */
  void borrow_and_mutate_graph(
      std::span<shm::EdgeID> xadj,
      std::span<shm::NodeID> adjncy,
      std::span<shm::NodeWeight> vwgt = {},
      std::span<shm::EdgeWeight> adjwgt = {}
  );

  /*!
   * Copies the graph into compressed storage by default. Set context().compression.enabled
   * to false before calling copy_graph() to keep the copy in CSR.
   *
   * @param xadj Array of length `n + 1`, where `xadj[u]` points to the first neighbor of node `u`
   * in `adjncy`. In other words, the neighbors of `u` are `adjncy[xadj[u]..xadj[u+1]-1]`.
   * @param adjncy Array of length `xadj[n]` storing the neighbors of all nodes.
   * @param vwgt Array of length `n` storing the weight of each node. If the nodes are unweighted,
   * pass `nullptr`.
   * @param adjwgt Array of length `xadj[n]` storing the weight of each edge. Note that reverse
   * edges must be assigned the same weight. If the edges are unweighted, pass `nullptr`.
   */
  void copy_graph(
      std::span<const shm::EdgeID> xadj,
      std::span<const shm::NodeID> adjncy,
      std::span<const shm::NodeWeight> vwgt = {},
      std::span<const shm::EdgeWeight> adjwgt = {}
  );

  /*!
   * Sets the graph to be partitioned, preserving its storage representation.
   *
   * @param graph The graph to be partitioned.
   */
  void set_graph(shm::Graph graph);

  /*!
   * Returns a non-owning pointer to the current graph, or `nullptr` if no graph was set.
   *
   * @return The graph set to be partitioned.
   */
  const shm::Graph *graph();

  /*!
   * Takes ownership of the graph set to be partitioned.
   *
   * @return The graph set to be partitioned.
   */
  shm::Graph take_graph();

  void set_k(shm::BlockID k);

  void set_uniform_max_block_weights(double epsilon);
  void set_absolute_max_block_weights(std::span<const shm::BlockWeight> absolute_max_block_weights);
  void set_relative_max_block_weights(std::span<const double> relative_max_block_weights);
  void clear_max_block_weights();

  void set_uniform_min_block_weights(double min_epsilon);
  void set_absolute_min_block_weights(std::span<const shm::BlockWeight> absolute_min_block_weights);
  void set_relative_min_block_weights(std::span<const double> relative_min_block_weights);
  void clear_min_block_weights();

  shm::EdgeWeight compute_partition(std::span<shm::BlockID> partition);

  // Convenience functions that combine set_*() and compute_*():
  // VVV

  /*!
   * Partitions the graph set by `borrow_and_mutate_graph()` or `copy_graph()` into `k` blocks with
   * a maximum imbalance of 3%.
   *
   * @param k Number of blocks.
   * @param[out] partition Span of length `n` to store the partitioning.
   *
   * @return Expected edge cut of the partition.
   */
  shm::EdgeWeight compute_partition(shm::BlockID k, std::span<shm::BlockID> partition);

  /*!
   * Partitions the graph set by `borrow_and_mutate_graph()` or `copy_graph()` into `k` blocks with
   * a maximum imbalance of `epsilon`.
   *
   * @param k Number of blocks.
   * @param epsilon Balance constraint (e.g., 0.03 for max 3% imbalance).
   * @param[out] partition Span of length `n` to store the partitioning.
   *
   * @return Expected edge cut of the partition.
   */
  shm::EdgeWeight
  compute_partition(shm::BlockID k, double epsilon, std::span<shm::BlockID> partition);

  /*!
   * Partitions the graph set by `borrow_and_mutate_graph()` or `copy_graph()` such that the
   * weight of each block is upper bounded by `max_block_weights`. The number of blocks is given
   * implicitly by the size of the vector.
   *
   * @param max_block_weights Maximum weight for each block of the partition.
   * @param[out] partition Span of length `n` to store the partitioning.
   *
   * @return Expected edge cut of the partition.
   */
  shm::EdgeWeight compute_partition(
      std::vector<shm::BlockWeight> max_block_weights, std::span<shm::BlockID> partition
  );

  /*!
   * Partitions the graph set by `borrow_and_mutate_graph()` or `copy_graph()` such that the
   * weight of each block is upper bounded by `max_block_weight_factors` times the total node weigh
   * of the graph. The number of blocks is given implicitly by the size of the vector.
   *
   * @param max_block_weight_factors Maximum weight factor for each block of the partition.
   * @param[out] partition Span of length `n` to store the partitioning.
   *
   * @return Expected edge cut of the partition.
   */
  shm::EdgeWeight compute_partition(
      std::vector<double> max_block_weight_factors, std::span<shm::BlockID> partition
  );

private:
  void validate_partition_parameters();

  int _num_threads;
  tbb::global_control _gc;

  int _max_timer_depth = std::numeric_limits<int>::max();
  OutputLevel _output_level = OutputLevel::APPLICATION;

  shm::Context _ctx;
  std::unique_ptr<shm::Graph> _graph_ptr;

  shm::BlockID _k = 0;

  double _epsilon = kDefaultEpsilon;
  std::vector<shm::BlockWeight> _absolute_max_block_weights = {};
  std::vector<double> _relative_max_block_weights = {};

  double _min_epsilon = 0.0;
  std::vector<shm::BlockWeight> _absolute_min_block_weights = {};
  std::vector<double> _relative_min_block_weights = {};

  bool _was_rearranged = false;
};

} // namespace kaminpar

#endif
