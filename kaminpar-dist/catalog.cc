/**
 * @file kaminpar-dist/catalog.cc
 * @brief Collects the linked distributed algorithms into their component catalogs.
 */
#include "kaminpar-dist/catalog.h"

// Clustering
#include "kaminpar-dist/coarsening/clustering/noop_clusterer.h"

namespace kaminpar::dist {

std::span<const PartitionerComponent> partitioner_components() {
  static const PartitionerComponent components[]{
      deep_scheme,
      kway_scheme,
  };
  return components;
}

std::span<const InitialPartitionerComponent> initial_partitioner_components() {
  static const InitialPartitionerComponent components[]{
      kaminpar_initial_partitioner_component,
      random_initial_partitioner_component,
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
  static const ClusteringComponent components[]{
      {ClusteringAlgorithm::GLOBAL_NOOP,
       "global-noop",
       {"noop"},
       "Disable global clustering.",
       {Storage::ANY, MinimumWeights::UNSUPPORTED, false},
       [](const CoarseningContext &, const ParallelContext &) -> std::unique_ptr<Clusterer> {
         return std::make_unique<NoopClustering>();
       }},
      global_lp_clusterer_component,
      global_hem_clusterer_component,
      global_hem_lp_clusterer_component,
      {ClusteringAlgorithm::LOCAL_NOOP,
       "local-noop",
       {},
       "Keep each local node in its own cluster.",
       {Storage::ANY, MinimumWeights::UNSUPPORTED, false},
       [](const CoarseningContext &, const ParallelContext &) -> std::unique_ptr<Clusterer> {
         return std::make_unique<NoopClustering>();
       }},
      local_lp_clusterer_component,
  };
  return components;
}

} // namespace kaminpar::dist
