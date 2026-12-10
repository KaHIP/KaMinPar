/**
 * @file kaminpar-shm/coarsening/components.h
 * @brief Declares catalog entries for shared-memory coarseners, clusterers and contraction
 *        kernels.
 */
#pragma once

#include <array>
#include <memory>
#include <span>
#include <string_view>

#include "kaminpar-shm/coarsening/contraction/cluster_contraction.h"

#include "kaminpar-common/component.h"

namespace kaminpar::shm {

class Clusterer;
class Coarsener;

struct ClusteringComponent {
  ClusteringAlgorithm id;
  std::string_view name;
  std::array<std::string_view, 1> aliases;
  component::Capabilities capabilities;
  std::unique_ptr<Clusterer> (*make)(const ClusterCoarseningContext &);
};

struct CoarseningComponent {
  CoarseningAlgorithm id;
  std::string_view name;
  std::array<std::string_view, 1> aliases;
  component::Capabilities capabilities;
  std::unique_ptr<Coarsener> (*make)(const CoarseningContext &, const PartitionContext &, int);
};

struct ContractionComponent {
  ContractionAlgorithm id;
  std::string_view name;
  std::string_view description;
  component::Capabilities capabilities;
  std::unique_ptr<CoarseGraph> (*contract)(
      const Graph &,
      StaticArray<NodeID>,
      const ContractionCoarseningContext &,
      contraction::MemoryContext &
  );
};

extern const ClusteringComponent lp_clusterer_component;
extern const ClusteringComponent hem_clusterer_component;

extern const CoarseningComponent basic_cluster_coarsener_component;
extern const CoarseningComponent overlay_cluster_coarsener_component;
extern const CoarseningComponent sparsification_cluster_coarsener_component;

std::span<const CoarseningComponent> coarsening_components();
std::span<const ClusteringComponent> clustering_components();
std::span<const ContractionComponent> contraction_components();

} // namespace kaminpar::shm
