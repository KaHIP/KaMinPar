/**
 * @file kaminpar-shm/coarsening/components.cc
 * @brief Registers shared-memory coarseners, clusterers and contraction kernels and constructs
 *        the selected workers.
 */
#include "kaminpar-shm/coarsening/components.h"

#include "kaminpar-shm/factories.h"
// Clusterings
#include "kaminpar-shm/coarsening/clustering/hem_clusterer.h"
#include "kaminpar-shm/coarsening/clustering/lp_clusterer.h"
#include "kaminpar-shm/coarsening/clustering/noop_clusterer.h"

// Coarsening
#include "kaminpar-shm/coarsening/basic_cluster_coarsener.h"
#include "kaminpar-shm/coarsening/contraction/buffered_cluster_contraction.h"
#include "kaminpar-shm/coarsening/contraction/naive_unbuffered_cluster_contraction.h"
#include "kaminpar-shm/coarsening/contraction/unbuffered_cluster_contraction.h"
#include "kaminpar-shm/coarsening/noop_coarsener.h"
#include "kaminpar-shm/coarsening/overlay_cluster_coarsener.h"
#include "kaminpar-shm/coarsening/sparsification_cluster_coarsener.h"

namespace kaminpar::shm {
namespace {

using component::MinimumWeights;
using component::Storage;
constexpr component::Capabilities community_capabilities{
    Storage::ANY, MinimumWeights::SUPPORTED, true
};

template <typename CoarsenerType>
std::unique_ptr<Coarsener> make_cluster_coarsener(
    const CoarseningContext &config, const PartitionContext &partition, const int threads
) {
  return std::make_unique<CoarsenerType>(
      config, partition, threads, factory::create_clusterer(config.clustering)
  );
}

} // namespace

std::span<const ClusteringComponent> clustering_components() {
  static constexpr ClusteringComponent components[] = {
      {ClusteringAlgorithm::NOOP,
       "noop",
       {},
       community_capabilities,
       [](const ClusterCoarseningContext &) -> std::unique_ptr<Clusterer> {
         return std::make_unique<NoopClusterer>();
       }},
      {ClusteringAlgorithm::LABEL_PROPAGATION,
       "lp",
       {},
       community_capabilities,
       [](const ClusterCoarseningContext &config) -> std::unique_ptr<Clusterer> {
         return std::make_unique<LPClustering>(config.lp);
       }},
      {ClusteringAlgorithm::HEAVY_EDGE_MATCHING,
       "hem",
       {"heavy-edge-matching"},
       community_capabilities,
       [](const ClusterCoarseningContext &) -> std::unique_ptr<Clusterer> {
         return std::make_unique<HEMClustering>();
       }},
  };
  return components;
}

std::span<const CoarseningComponent> coarsening_components() {
  static constexpr CoarseningComponent components[] = {
      {CoarseningAlgorithm::NOOP,
       "noop",
       {},
       {Storage::ANY, MinimumWeights::SUPPORTED, false},
       [](const CoarseningContext &, const PartitionContext &, int) -> std::unique_ptr<Coarsener> {
         return std::make_unique<NoopCoarsener>();
       }},
      {CoarseningAlgorithm::BASIC_CLUSTERING,
       "basic-clustering",
       {"clustering"},
       community_capabilities,
       make_cluster_coarsener<BasicClusterCoarsener>},
      {CoarseningAlgorithm::OVERLAY_CLUSTERING,
       "overlay-clustering",
       {},
       community_capabilities,
       make_cluster_coarsener<OverlayClusterCoarsener>},
      {CoarseningAlgorithm::SPARSIFICATION_CLUSTERING,
       "sparsification-clustering",
       {},
       {Storage::CSR, MinimumWeights::SUPPORTED, false},
       make_cluster_coarsener<SparsificationClusterCoarsener>},
  };
  return components;
}

std::span<const ContractionComponent> contraction_components() {
  using namespace contraction;
  static constexpr ContractionComponent components[] = {
      {ContractionAlgorithm::BUFFERED,
       "buffered",
       "Partially fill an edge buffer during contraction.",
       community_capabilities,
       [](const Graph &graph,
          StaticArray<NodeID> clustering,
          const ContractionCoarseningContext &config,
          MemoryContext &workspace) {
         return contract_clustering_buffered(
             graph, std::move(clustering), config.edge_buffer_fill_fraction, workspace
         );
       }},
      {ContractionAlgorithm::UNBUFFERED,
       "unbuffered",
       "Remap coarse nodes to contract without an edge buffer.",
       community_capabilities,
       [](const Graph &graph,
          StaticArray<NodeID> clustering,
          const ContractionCoarseningContext &config,
          MemoryContext &workspace) {
         return contract_clustering_unbuffered(
             graph, std::move(clustering), config.unbuffered_implementation, workspace
         );
       }},
      {ContractionAlgorithm::UNBUFFERED_NAIVE,
       "unbuffered-naive",
       "Use the basic unbuffered contraction.",
       community_capabilities,
       [](const Graph &graph,
          StaticArray<NodeID> clustering,
          const ContractionCoarseningContext &,
          MemoryContext &workspace) {
         return contract_clustering_unbuffered_naive(graph, std::move(clustering), workspace);
       }},
  };
  return components;
}

namespace factory {

std::unique_ptr<Clusterer> create_clusterer(const ClusterCoarseningContext &config) {
  return component::lookup(clustering_components(), config.algorithm).make(config);
}

std::unique_ptr<Coarsener> create_coarsener(const Context &ctx, const PartitionContext &p_ctx) {
  const auto &coarsener = component::lookup(coarsening_components(), ctx.coarsening.algorithm);
  return coarsener.make(ctx.coarsening, p_ctx, ctx.parallel.num_threads);
}

std::unique_ptr<Coarsener> create_coarsener(const Context &ctx) {
  return create_coarsener(ctx, ctx.partition);
}

} // namespace factory
} // namespace kaminpar::shm
