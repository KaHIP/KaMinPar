/**
 * @file kaminpar-dist/catalog.cc
 * @brief Collects the linked distributed algorithms into their component catalogs.
 */
#include "kaminpar-dist/catalog.h"

// Partitioning schemes
#include "kaminpar-dist/partitioning/deep_multilevel.h"
#include "kaminpar-dist/partitioning/kway_multilevel.h"

// Initial Partitioning
#include "kaminpar-dist/initial_partitioning/kaminpar_initial_partitioner.h"
#include "kaminpar-dist/initial_partitioning/random_initial_partitioner.h"

// Clustering
#include "kaminpar-dist/coarsening/clustering/hem/hem_clusterer.h"
#include "kaminpar-dist/coarsening/clustering/hem/hem_lp_clusterer.h"
#include "kaminpar-dist/coarsening/clustering/lp/global_lp_clusterer.h"
#include "kaminpar-dist/coarsening/clustering/lp/local_lp_clusterer.h"
#include "kaminpar-dist/coarsening/clustering/noop_clusterer.h"

namespace kaminpar::dist {

std::span<const PartitionerComponent> partitioner_components() {
  using component::MinimumWeights;
  using component::Storage;
  static const PartitionerComponent components[]{
      {PartitioningMode::DEEP,
       "multilevel/deep",
       {},
       {Storage::CSR | Storage::COMPRESSED, MinimumWeights::UNSUPPORTED, false},
       [](const Context &ctx, const DistributedGraph &graph) -> std::unique_ptr<Partitioner> {
         return std::make_unique<DeepMultilevelPartitioner>(graph, ctx);
       }},
      {PartitioningMode::KWAY,
       "multilevel/kway",
       {},
       {Storage::CSR | Storage::COMPRESSED, MinimumWeights::UNSUPPORTED, false},
       [](const Context &ctx, const DistributedGraph &graph) -> std::unique_ptr<Partitioner> {
         return std::make_unique<KWayMultilevelPartitioner>(graph, ctx);
       }},
  };
  return components;
}

std::span<const InitialPartitionerComponent> initial_partitioner_components() {
  using component::MinimumWeights;
  using component::Storage;
  static const InitialPartitionerComponent components[]{
      {InitialPartitioningAlgorithm::KAMINPAR,
       "kaminpar",
       {},
       {Storage::CSR | Storage::COMPRESSED, MinimumWeights::UNSUPPORTED, false},
       [](const InitialPartitioningContext &config) -> std::unique_ptr<InitialPartitioner> {
         return std::make_unique<KaMinParInitialPartitioner>(config.kaminpar);
       }},
      {InitialPartitioningAlgorithm::RANDOM,
       "random",
       {},
       {Storage::ANY, MinimumWeights::UNSUPPORTED, false},
       [](const InitialPartitioningContext &) -> std::unique_ptr<InitialPartitioner> {
         return std::make_unique<RandomInitialPartitioner>();
       }},
  };
  return components;
}

std::span<const RefinerComponent> refiner_components() {
  static const RefinerComponent components[]{
      noop_component,
      batched_lp_component,
      colored_lp_component,
      jet_component,
      node_balancer_component,
      cluster_balancer_component,
  };
  return components;
}

std::span<const ClusteringComponent> clustering_components() {
  using component::MinimumWeights;
  using component::Storage;
  static constexpr ClusteringComponent components[]{
      {ClusteringAlgorithm::GLOBAL_NOOP,
       "global-noop",
       {"noop"},
       "Disable global clustering.",
       {Storage::ANY, MinimumWeights::UNSUPPORTED, false},
       [](const CoarseningContext &, const ParallelContext &) -> std::unique_ptr<Clusterer> {
         return std::make_unique<NoopClustering>();
       }},
      {ClusteringAlgorithm::GLOBAL_LP,
       "global-lp",
       {"lp"},
       "Run distributed label propagation.",
       {Storage::ANY, MinimumWeights::UNSUPPORTED, false},
       [](const CoarseningContext &config,
          const ParallelContext &parallel) -> std::unique_ptr<Clusterer> {
         return std::make_unique<GlobalLPClusterer>(config.global_lp, parallel);
       }},
      {ClusteringAlgorithm::GLOBAL_HEM,
       "global-hem",
       {"hem"},
       "Run distributed heavy edge matching.",
       {Storage::ANY, MinimumWeights::UNSUPPORTED, false},
       [](const CoarseningContext &config,
          const ParallelContext &parallel) -> std::unique_ptr<Clusterer> {
         return std::make_unique<HEMClusterer>(config.hem, parallel);
       }},
      {ClusteringAlgorithm::GLOBAL_HEM_LP,
       "global-hem-lp",
       {"hem-lp"},
       "Run heavy edge matching followed by label propagation.",
       {Storage::ANY, MinimumWeights::UNSUPPORTED, false},
       [](const CoarseningContext &config,
          const ParallelContext &parallel) -> std::unique_ptr<Clusterer> {
         return std::make_unique<HEMLPClusterer>(
             std::make_unique<HEMClusterer>(config.hem, parallel),
             std::make_unique<GlobalLPClusterer>(config.global_lp, parallel)
         );
       }},
      {ClusteringAlgorithm::LOCAL_NOOP,
       "local-noop",
       {},
       "Keep each local node in its own cluster.",
       {Storage::ANY, MinimumWeights::UNSUPPORTED, false},
       [](const CoarseningContext &, const ParallelContext &) -> std::unique_ptr<Clusterer> {
         return std::make_unique<NoopClustering>();
       }},
      {ClusteringAlgorithm::LOCAL_LP,
       "local-lp",
       {},
       "Run label propagation locally on each rank.",
       {Storage::ANY, MinimumWeights::UNSUPPORTED, false},
       [](const CoarseningContext &config, const ParallelContext &) -> std::unique_ptr<Clusterer> {
         return std::make_unique<LocalLPClusterer>(config.local_lp);
       }},
  };
  return components;
}

} // namespace kaminpar::dist
