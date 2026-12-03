/*******************************************************************************
 * Public interface of the distributed partitioner.
 *
 * @file:   dkaminpar.h
 * @author: Daniel Seemaier
 * @date:   30.01.2023
 ******************************************************************************/
#ifndef DKAMINPAR_H
#define DKAMINPAR_H

#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <unordered_set>

#include <kaminpar.h>
#include <mpi.h>
#include <tbb/global_control.h>

namespace kaminpar::mpi {

using PEID = int;
using UPEID = unsigned int;

} // namespace kaminpar::mpi

namespace kaminpar::dist {

using GlobalNodeID = std::uint64_t;
using GlobalNodeWeight = std::int64_t;
using GlobalEdgeID = std::uint64_t;
using GlobalEdgeWeight = std::int64_t;
using BlockWeight = std::int64_t;

using mpi::PEID;
using mpi::UPEID;

using shm::BlockID;
using shm::EdgeID;
using shm::NodeID;

#ifdef KAMINPAR_64BIT_LOCAL_WEIGHTS

using NodeWeight = std::int64_t;
using EdgeWeight = std::int64_t;
using UnsignedEdgeWeight = std::uint64_t;

#else // KAMINPAR_64BIT_LOCAL_WEIGHTS

using NodeWeight = std::int32_t;
using EdgeWeight = std::int32_t;
using UnsignedEdgeWeight = std::uint32_t;

#endif

constexpr NodeID kInvalidNodeID = std::numeric_limits<NodeID>::max();
constexpr GlobalNodeID kInvalidGlobalNodeID = std::numeric_limits<GlobalNodeID>::max();
constexpr NodeWeight kInvalidNodeWeight = std::numeric_limits<NodeWeight>::max();
constexpr GlobalNodeWeight kInvalidGlobalNodeWeight = std::numeric_limits<GlobalNodeWeight>::max();
constexpr EdgeID kInvalidEdgeID = std::numeric_limits<EdgeID>::max();
constexpr GlobalEdgeID kInvalidGlobalEdgeID = std::numeric_limits<GlobalEdgeID>::max();
constexpr EdgeWeight kInvalidEdgeWeight = std::numeric_limits<EdgeWeight>::max();
constexpr GlobalEdgeWeight kInvalidGlobalEdgeWeight = std::numeric_limits<GlobalEdgeWeight>::max();
constexpr BlockID kInvalidBlockID = std::numeric_limits<BlockID>::max();
constexpr BlockWeight kInvalidBlockWeight = std::numeric_limits<BlockWeight>::max();

} // namespace kaminpar::dist

namespace kaminpar::dist {

enum class PartitioningMode {
  KWAY,
  DEEP,
};

enum class ClusteringAlgorithm {
  GLOBAL_NOOP,
  GLOBAL_LP,
  GLOBAL_HEM,
  GLOBAL_HEM_LP,

  LOCAL_NOOP,
  LOCAL_LP,
};

enum class InitialPartitioningAlgorithm {
  KAMINPAR,
  RANDOM,
};

enum class RefinementAlgorithm {
  NOOP,
  BATCHED_LP_REFINER,
  COLORED_LP_REFINER,
  JET_REFINER,
  HYBRID_NODE_BALANCER,
  HYBRID_CLUSTER_BALANCER,
};

enum class GraphOrdering {
  NATURAL,
  DEGREE_BUCKETS,
  COLORING,
};

enum class GraphDistribution {
  BALANCED_NODES,
  BALANCED_EDGES,
  BALANCED_MEMORY_SPACE
};

enum class LabelPropagationMoveExecutionStrategy {
  PROBABILISTIC,
  BEST_MOVES,
  LOCAL_MOVES,
};

enum class ClusterSizeStrategy {
  ZERO,
  ONE,
  MAX_OVERLOAD,
  AVG_OVERLOAD,
  MIN_OVERLOAD,
};

enum class ClusterStrategy {
  SINGLETONS,
  LP,
  GREEDY_BATCH_PREFIX,
};

enum class GainCacheStrategy {
  ON_THE_FLY,
  COMPACT_HASHING,
  LAZY_COMPACT_HASHING,
};

enum class ActiveSetStrategy {
  NONE,
  LOCAL,
  GLOBAL,
};

struct ParallelContext {
  std::size_t num_threads;
  std::size_t num_mpis;
};

struct ChunksContext {
  int total_num_chunks = 128;
  int fixed_num_chunks = 0;
  int min_num_chunks = 8;
  bool scale_chunks_with_threads = false;

  [[nodiscard]] int compute(const ParallelContext &parallel) const;
};

struct LabelPropagationCoarseningContext {
  int num_iterations = 3;
  NodeID passive_high_degree_threshold = 1'000'000;
  NodeID active_high_degree_threshold = 1'000'000;
  NodeID max_num_neighbors = kInvalidNodeID;
  bool merge_singleton_clusters = true;

  ChunksContext chunks{};

  bool sync_cluster_weights = true;
  bool enforce_cluster_weights = true;

  bool prevent_cyclic_moves = false;

  ActiveSetStrategy active_set_strategy = ActiveSetStrategy::NONE;
};

struct LocalLabelPropagationCoarseningContext {
  int num_iterations = 5;
  NodeID active_high_degree_threshold = 1'000'000;
  NodeID max_num_neighbors = kInvalidNodeID;

  bool ignore_ghost_nodes = true;
  bool keep_ghost_clusters = false;
};

struct HEMCoarseningContext {
  ChunksContext chunks{};

  bool ignore_weight_limit = false;
};

struct ColoredLabelPropagationRefinementContext {
  int num_iterations = 5;
  int num_move_execution_iterations = 1;
  int num_probabilistic_move_attempts = 2;
  bool sort_by_rel_gain = true;

  ChunksContext coloring_chunks{};

  double small_color_blacklist = 0;
  bool only_blacklist_input_level = false;

  bool track_local_block_weights = true;
  bool use_active_set = false;

  LabelPropagationMoveExecutionStrategy move_execution_strategy =
      LabelPropagationMoveExecutionStrategy::BEST_MOVES;
};

struct LabelPropagationRefinementContext {
  NodeID active_high_degree_threshold = 1'000'000;
  int num_iterations = 5;

  ChunksContext chunks{};

  int num_move_attempts = 2;
  bool ignore_probabilities = true;
};

struct GlobalContractionContext {
  double max_cnode_imbalance = 1.1;
  bool migrate_cnode_prefix = true;
  bool force_perfect_cnode_balance = false;
};

struct CoarseningContext : GlobalContractionContext {
  // Global clustering
  ClusteringAlgorithm global_clustering_algorithm = ClusteringAlgorithm::GLOBAL_LP;
  LabelPropagationCoarseningContext global_lp{};
  HEMCoarseningContext hem{};

  // Local clustering
  LocalLabelPropagationCoarseningContext local_lp{};

  // Cluster weight limit
  NodeID contraction_limit = 2000;
  shm::ClusterWeightLimit cluster_weight_limit = shm::ClusterWeightLimit::EPSILON_BLOCK_WEIGHT;
  double cluster_weight_multiplier = 1.0;
};

struct InitialPartitioningContext {
  InitialPartitioningAlgorithm algorithm = InitialPartitioningAlgorithm::KAMINPAR;
  shm::Context kaminpar = shm::create_default_context();
};

struct NodeBalancerContext {
  int max_num_rounds = std::numeric_limits<int>::max();

  bool enable_sequential_balancing = true;
  NodeID seq_num_nodes_per_block = 5;

  bool enable_parallel_balancing = true;
  double par_threshold = 0.1;
  int par_num_dicing_attempts = 0;
  bool par_accept_imbalanced_moves = true;
  bool par_enable_positive_gain_buckets = true;
  double par_gain_bucket_base = 1.1;
  bool par_partial_buckets = true;
  bool par_update_pq_gains = false;
  int par_high_degree_update_interval = std::numeric_limits<int>::max();

  EdgeID par_high_degree_insertion_threshold = std::numeric_limits<EdgeID>::max();
  EdgeID par_high_degree_update_thresold = std::numeric_limits<EdgeID>::max();
};

struct ClusterBalancerContext {
  int max_num_rounds = std::numeric_limits<int>::max();

  bool enable_sequential_balancing = true;
  NodeID seq_num_nodes_per_block = 5;

  bool enable_parallel_balancing = true;
  double parallel_threshold = 0.1;
  int par_num_dicing_attempts = 0;
  bool par_accept_imbalanced = true;

  bool par_use_positive_gain_buckets = true;
  double par_gain_bucket_factor = 1.1;

  double par_initial_rebalance_fraction = 1.0;
  double par_rebalance_fraction_increase = 0.01;

  ClusterSizeStrategy cluster_size_strategy = ClusterSizeStrategy::ONE;
  double cluster_size_multiplier = 1.0;

  ClusterStrategy cluster_strategy = ClusterStrategy::SINGLETONS;
  int cluster_rebuild_interval = 0;

  bool switch_to_sequential_after_stallmate = true;
  bool switch_to_singleton_after_stallmate = true;
};

struct JetRefinementContext {
  int num_coarse_rounds = 1;
  int num_fine_rounds = 1;

  int num_iterations = 0;
  int num_fruitless_iterations = 12;
  double fruitless_threshold = 0.999;

  bool dynamic_negative_gain_factor = false;

  double coarse_negative_gain_factor = 0.75;
  double fine_negative_gain_factor = 0.25;

  double initial_negative_gain_factor = 0.75;
  double final_negative_gain_factor = 0.25;

  RefinementAlgorithm balancing_algorithm = RefinementAlgorithm::HYBRID_NODE_BALANCER;

  GainCacheStrategy gain_cache_strategy = GainCacheStrategy::ON_THE_FLY;
};

struct RefinementContext {
  std::vector<RefinementAlgorithm> algorithms;
  bool refine_coarsest_level;

  LabelPropagationRefinementContext lp;
  ColoredLabelPropagationRefinementContext colored_lp;
  NodeBalancerContext node_balancer;
  ClusterBalancerContext cluster_balancer;

  JetRefinementContext jet;

  [[nodiscard]] bool includes_algorithm(RefinementAlgorithm algorithm) const;
};

struct GraphCompressionContext {
  bool enabled;

  // Graph compression statistics
  double avg_compression_ratio = 0.0;
  double min_compression_ratio = 0.0;
  double max_compression_ratio = 0.0;

  std::size_t largest_compressed_graph = 0;
  std::size_t largest_compressed_graph_prev_size = 0;

  std::size_t largest_uncompressed_graph = 0;
  std::size_t largest_uncompressed_graph_after_size = 0;

  std::vector<std::size_t> compressed_graph_sizes = {};
  std::vector<std::size_t> uncompressed_graph_sizes = {};
  std::vector<NodeID> num_nodes = {};
  std::vector<EdgeID> num_edges = {};

  /*!
   * Setups the graph compression statistics of this context.
   *
   * @param graph The compressed graph of this process.
   */
  void setup(const class DistributedCompressedGraph &graph);
};

struct PartitionContext {
  GlobalNodeID global_n = kInvalidGlobalNodeID;
  NodeID n = kInvalidNodeID;
  NodeID total_n = kInvalidNodeID;
  GlobalEdgeID global_m = kInvalidGlobalEdgeID;
  EdgeID m = kInvalidEdgeID;
  GlobalNodeWeight global_total_node_weight = kInvalidGlobalNodeWeight;
  NodeWeight total_node_weight = kInvalidNodeWeight;
  GlobalNodeWeight global_max_node_weight = kInvalidGlobalNodeWeight;
  GlobalEdgeWeight global_total_edge_weight = kInvalidGlobalEdgeWeight;
  EdgeWeight total_edge_weight = kInvalidEdgeWeight;

  BlockID k = kInvalidBlockID;

  [[nodiscard]] BlockWeight perfectly_balanced_block_weight(const BlockID block) const {
    return std::ceil(1.0 * _unrelaxed_max_block_weights[block] / (1 + inferred_epsilon()));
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
      return (1.0 + inferred_epsilon()) *
             std::ceil(1.0 * (end - begin) * global_total_node_weight / k);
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

  [[nodiscard]] double infer_epsilon() const {
    if (_uniform_block_weights) {
      return _epsilon;
    }

    return 1.0 * _total_max_block_weights / global_total_node_weight - 1.0;
  }

  [[nodiscard]] double inferred_epsilon() const {
    return infer_epsilon();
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

  void setup(
      const class AbstractDistributedGraph &graph,
      BlockID k,
      double epsilon,
      bool relax_max_block_weights = false
  );

  void setup(
      const class AbstractDistributedGraph &graph,
      std::vector<BlockWeight> max_block_weights,
      bool relax_max_block_weights = false
  );

private:
  std::vector<BlockWeight> _max_block_weights{};
  std::vector<BlockWeight> _unrelaxed_max_block_weights{};

  BlockWeight _total_max_block_weights = 0;
  double _epsilon = -1.0;
  bool _uniform_block_weights = false;
};

struct PartitioningContext {
  PartitioningMode mode = PartitioningMode::DEEP;

  BlockID initial_k = 2;
  BlockID extension_k = 0;

  bool avoid_toplevel_bipartitioning = false;
  bool enable_pe_splitting = true;
  bool simulate_singlethread = true;
};

struct DebugContext {
  std::string graph_filename;
  bool save_coarsest_graph;
  bool save_coarsest_partition;
  bool print_compression_details;
};

struct Context {
  GraphOrdering rearrange_by;

  PartitioningContext partitioning;
  PartitionContext partition;

  ParallelContext parallel;
  GraphCompressionContext compression;
  CoarseningContext coarsening;
  InitialPartitioningContext initial_partitioning;
  RefinementContext refinement;
  DebugContext debug;
};

std::unordered_set<std::string> get_preset_names();

Context create_context_by_preset_name(const std::string &name);
Context create_default_context();
Context create_strong_context();
Context create_xterapart_context();

} // namespace kaminpar::dist

namespace kaminpar::dist {

class DistributedGraph;

}

namespace kaminpar {

class dKaMinPar {
public:
  // The default imbalance tolerance (epsilon) used for partitioning.
  constexpr static double kDefaultEpsilon = KaMinPar::kDefaultEpsilon;

  // @name Constructors and Lifecycle
  // @{

  dKaMinPar(MPI_Comm comm, int num_threads, dist::Context ctx);

  dKaMinPar(const dKaMinPar &) = delete;
  dKaMinPar &operator=(const dKaMinPar &) = delete;

  dKaMinPar(dKaMinPar &&) noexcept = default;
  dKaMinPar &operator=(dKaMinPar &&) noexcept = default;

  ~dKaMinPar();

  // @}

  // @name Seeding
  // @{

  static void reseed(int seed);

  // @}

  // @name General Configuration
  // @{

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
  dist::Context &context();

  // @}

  // @name Graph Management
  // @{

  /*!
   * Sets the graph to be partitioned by copying the data pointed to by the given pointers.
   *
   * @param[in] node_distribution An array of size `P + 1`, where `P` is the number of MPI ranks,
   * such that the nodes assigned to PE 0 <= p < P are precisely node_distribution[p] <= * <
   * node_distribution[p + 1].
   *
   * @param[in] xadj Array of length `n + 1`, where `n` is the number of nodes assigned to this PE,
   * such that `xadj[u]` points to the first neighbor of node `u` in `adjncy`. In other words, the
   * neighbors of `u` are `adjncy[xadj[u]..xadj[u+1]-1]`.
   *
   * @param[in] adjncy Array of length `xadj[n]` storing the neighbors of all nodes. The neighors
   * may include nodes assigned to other PEs.
   *
   * @param[in] vwgt Array of length `n` storing a node weight for each node assigned to this PE.
   * `nullptr` indicates that the nodes are unweighted (i.e., have unit weights).
   *
   * @param[in] adjwgt Array of length `xadj[n]` storing the weight of each edge. Note that reverse
   * edges must be assigned the same weight. `nullptr` indicates that the edges are unweighted
   * (i.e., have unit weights).
   */
  void copy_graph(
      std::span<const dist::GlobalNodeID> node_distribution,
      std::span<const dist::GlobalEdgeID> nodes,
      std::span<const dist::GlobalNodeID> edges,
      std::span<const dist::GlobalNodeWeight> node_weights = {},
      std::span<const dist::GlobalEdgeWeight> edge_weights = {}
  );

  void set_graph(dist::DistributedGraph graph);

  const dist::DistributedGraph *graph() const;

  dist::DistributedGraph take_graph();

  // @}

  // @name Partition Configuration
  // @{

  void set_k(dist::BlockID k);

  void set_uniform_max_block_weights(double epsilon);

  void
  set_absolute_max_block_weights(std::span<const dist::BlockWeight> absolute_max_block_weights);

  void set_relative_max_block_weights(std::span<const double> relative_max_block_weights);

  void clear_max_block_weights();

  // @}

  // @name Computation
  // @{

  /*!
   * Partitions the graph set by `copy_graph()` or `set_graph()`.
   *
   * @param[out] partition Span of length `n` to store the computed partition.
   *
   * @return Edge cut of the partition.
   */
  dist::GlobalEdgeWeight compute_partition(std::span<dist::BlockID> partition);

  // @}

  // @name Deprecated
  // @{

  dist::GlobalEdgeWeight compute_partition(dist::BlockID k, std::span<dist::BlockID> partition);
  dist::GlobalEdgeWeight
  compute_partition(dist::BlockID k, double epsilon, std::span<dist::BlockID> partition);
  dist::GlobalEdgeWeight compute_partition(
      std::vector<dist::BlockWeight> max_block_weights, std::span<dist::BlockID> partition
  );
  dist::GlobalEdgeWeight compute_partition(
      std::vector<double> max_block_weight_factors, std::span<dist::BlockID> partition
  );

  // @}

private:
  void validate_partition_parameters() const;

  MPI_Comm _comm;
  int _num_threads;
  tbb::global_control _gc;

  int _max_timer_depth = std::numeric_limits<int>::max();
  OutputLevel _output_level = OutputLevel::APPLICATION;
  dist::Context _ctx;

  std::unique_ptr<dist::DistributedGraph> _graph_ptr;

  shm::BlockID _k = 0;

  double _epsilon = kDefaultEpsilon;
  std::vector<shm::BlockWeight> _absolute_max_block_weights = {};
  std::vector<double> _relative_max_block_weights = {};

  bool _was_rearranged = false;
};

} // namespace kaminpar

#endif
