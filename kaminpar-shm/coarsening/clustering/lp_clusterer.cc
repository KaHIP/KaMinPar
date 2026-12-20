/******************************************************************************
 * Label propagation for graph coarsening / clustering.
 *
 * @file:   lp_clusterer.cc
 * @author: Daniel Seemaier
 * @date:   29.09.2021
 ******************************************************************************/
#include "kaminpar-shm/coarsening/clustering/lp_clusterer.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <span>
#include <type_traits>

#include <tbb/concurrent_vector.h>
#include <tbb/task_arena.h>

#include "kaminpar-shm/algorithms/iteration_order.h"
#include "kaminpar-shm/algorithms/label_propagation/clustering_node_processor.h"
#include "kaminpar-shm/algorithms/label_propagation/clustering_postprocessor.h"
#include "kaminpar-shm/algorithms/label_propagation/clustering_selector.h"
#include "kaminpar-shm/algorithms/label_propagation/clustering_state.h"
#include "kaminpar-shm/algorithms/label_propagation/node_processing.h"
#include "kaminpar-shm/algorithms/label_propagation/parallel_rating_map.h"
#include "kaminpar-shm/algorithms/label_propagation/rating_map_pool.h"
#include "kaminpar-shm/coarsening/catalog.h"
#include "kaminpar-shm/graph/graph.h"

#include "kaminpar-common/datastructures/cache_aligned_vector.h"
#include "kaminpar-common/heap_profiler.h"
#include "kaminpar-common/timer.h"

namespace kaminpar::shm {

using ClusteringRatingMaps = lp::RatingMapPool<NodeID, EdgeWeight>;

class LPClusteringWorkspace {
public:
  explicit LPClusteringWorkspace(const LabelPropagationCoarseningContext &config)
      : config(config),
        chunk_shuffled(permutations) {}

  void ensure_capacity(const NodeID num_nodes) {
    rating_maps.ensure_capacity(num_nodes);
    const std::size_t concurrency = tbb::this_task_arena::max_concurrency();
    if (local_selections.size() < concurrency) {
      local_selections.resize(
          concurrency,
          lp::ClusteringSelector::RatedSelection{
              .cluster = 0,
              .rating = -1,
              .favored_cluster = 0,
              .favored_rating = -1,
          }
      );
    }
  }

  void begin_round() {
    statistics.clear();
  }

  void free() {
    chunk_shuffled.free();
    state.free();
    rating_maps.free();
    parallel_ratings.free();
    deferred_nodes.clear();
    deferred_nodes.shrink_to_fit();
    local_selections.clear();
    local_selections.shrink_to_fit();
    statistics.clear();
  }

  lp::ClusteringState state;
  ClusteringRatingMaps rating_maps;
  lp::ParallelRatingMap<NodeID, EdgeWeight> parallel_ratings;
  tbb::concurrent_vector<NodeID> deferred_nodes;
  CacheAlignedVector<lp::ClusteringSelector::RatedSelection> local_selections;
  lp::RoundStatistics statistics;

  const LabelPropagationCoarseningContext &config;
  ChunkShuffledIterationOrder::Permutations permutations;
  InOrderIterationOrder in_order;
  ChunkShuffledIterationOrder chunk_shuffled;
};

namespace {

template <typename Graph> class LPClusteringRunner {
public:
  LPClusteringRunner(const Graph &graph, LPClusteringWorkspace &workspace)
      : _graph(graph),
        _workspace(workspace) {}

  void run(StaticArray<NodeID> &clustering) {
    _workspace.ensure_capacity(_graph.n());
    _workspace.state.reset(clustering, _graph);
    const NodeID skipped_isolates = initialize_iteration_order();

    lp::ClusteringNodeProcessor processor(
        _graph,
        _workspace.state,
        _workspace.rating_maps,
        _workspace.parallel_ratings,
        _workspace.deferred_nodes,
        _workspace.local_selections,
        _workspace.statistics
    );

    const std::size_t fine_cap =
        (_graph.n() >= 1000000 && _graph.m() >= 3 * static_cast<EdgeID>(_graph.n())) ? 3 : 4;
    const std::size_t effective_max_iterations =
        (_graph.n() >= 100000) ? std::min<std::size_t>(_workspace.config.num_iterations, fine_cap)
                               : _workspace.config.num_iterations;
    for (std::size_t iteration = 0; iteration < effective_max_iterations; ++iteration) {
      SCOPED_TIMER(iteration == 0 ? "Initial iteration" : "Remaining iterations");
      _workspace.begin_round();
      const bool is_last_iteration = (iteration + 1 == effective_max_iterations);

      if (_workspace.config.rating_aggregation ==
          LabelPropagationRatingAggregation::DEFERRED_PARALLEL) {
        {
          SCOPED_HEAP_PROFILER("First phase");
          SCOPED_TIMER("First phase");
          if (is_last_iteration) {
            auto kernel = lp::make_first_phase_final_kernel(processor);
            for_each(kernel);
          } else {
            auto kernel = lp::make_first_phase_kernel(processor);
            for_each(kernel);
          }
        }
        if (!_workspace.deferred_nodes.empty()) {
          SCOPED_HEAP_PROFILER("Second phase");
          SCOPED_TIMER("Second phase");
          processor.process_deferred_nodes(!is_last_iteration);
        }
      } else {
        if (is_last_iteration) {
          auto kernel = lp::make_single_phase_final_kernel(processor);
          for_each(kernel);
        } else {
          auto kernel = lp::make_single_phase_kernel(processor);
          for_each(kernel);
        }
      }

      if (_workspace.statistics.totals().moved == 0) {
        break;
      }
    }

    SCOPED_HEAP_PROFILER("Handle two-hop nodes");
    SCOPED_TIMER("Handle two-hop nodes");
    lp::ClusteringPostprocessor(
        _graph,
        _workspace.state,
        _workspace.config.two_hop_strategy,
        _workspace.config.two_hop_threshold
    )
        .run(skipped_isolates);
  }

private:
  NodeID initialize_iteration_order() {
    if (_workspace.config.iteration_order == LabelPropagationIterationOrder::IN_ORDER) {
      _workspace.in_order.initialize(_graph.n());
    } else {
      if constexpr (std::is_same_v<Graph, CompressedGraph>) {
        if (_graph.use_degree_bucket_iteration()) {
          return _workspace.chunk_shuffled.initialize_by_degree(_graph);
        }
      }
      _workspace.chunk_shuffled.initialize(_graph);
    }
    return 0;
  }

  template <typename Kernel> void for_each(Kernel &kernel) {
    if (_workspace.config.iteration_order == LabelPropagationIterationOrder::IN_ORDER) {
      _workspace.in_order.for_each(kernel);
    } else {
      _workspace.chunk_shuffled.for_each(kernel);
    }
  }

  const Graph &_graph;
  LPClusteringWorkspace &_workspace;
};

} // namespace

LPClustering::LPClustering(const LabelPropagationCoarseningContext &config)
    : _workspace(std::make_unique<LPClusteringWorkspace>(config)) {}

LPClustering::LPClustering(LPClustering &&) noexcept = default;

LPClustering &LPClustering::operator=(LPClustering &&) noexcept = default;

LPClustering::~LPClustering() = default;

void LPClustering::set_max_cluster_weight(const NodeWeight max_cluster_weight) {
  _max_cluster_weight = max_cluster_weight;
}

void LPClustering::set_desired_cluster_count(const NodeID count) {
  _desired_cluster_count = count;
}

void LPClustering::set_communities(const std::span<const NodeID> communities) {
  _communities = communities;
}

void LPClustering::compute_clustering(
    StaticArray<NodeID> &clustering, const Graph &graph, const bool free_memory_afterwards
) {
  _workspace->state.set_max_cluster_weight(_max_cluster_weight);
  _workspace->state.set_desired_num_clusters(_desired_cluster_count);
  _workspace->state.set_communities(_communities);

  reified(graph, [&]<typename ConcreteGraph>(const ConcreteGraph &concrete_graph) {
    LPClusteringRunner(concrete_graph, *_workspace).run(clustering);
  });

  if (free_memory_afterwards) {
    SCOPED_HEAP_PROFILER("Deallocation");
    SCOPED_TIMER("Deallocation");
    _workspace->free();
  }
}

constinit const ClusteringComponent lp_clusterer_component{
    .id = ClusteringAlgorithm::LABEL_PROPAGATION,
    .name = "lp",
    .aliases = {},
    .capabilities =
        {.storage = component::Storage::ANY,
         .minimum_weights = component::MinimumWeights::SUPPORTED,
         .restricted_communities = true},
    .make = [](const ClusterCoarseningContext &config) -> std::unique_ptr<Clusterer> {
      return std::make_unique<LPClustering>(config.lp);
    },
};

} // namespace kaminpar::shm
