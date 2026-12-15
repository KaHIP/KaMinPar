/**
 * @file kaminpar-shm/coarsening/catalog.h
 * @brief Declares catalog entries for shared-memory coarseners, clusterers and contraction
 *        kernels.
 */
#pragma once

#include <array>
#include <span>
#include <string_view>

#include "kaminpar-shm/kaminpar.h"

#include "kaminpar-common/component.h"

namespace kaminpar {
template <typename T> class StaticArray;
} // namespace kaminpar

namespace kaminpar::shm {

class Clusterer;
class Coarsener;
class CoarseGraph;
namespace contraction {
struct MemoryContext;
}

struct ClusteringComponent {
  ClusteringAlgorithm id;
  std::string_view name;
  std::array<std::string_view, 1> aliases;
  component::Capabilities capabilities;
  component::Factory<Clusterer, const ClusterCoarseningContext &> make;
};

struct CoarseningComponent {
  using Factory =
      component::Factory<Coarsener, const CoarseningContext &, const PartitionContext &, int>;

  CoarseningAlgorithm id;
  std::string_view name;
  std::array<std::string_view, 1> aliases;
  component::Capabilities capabilities;
  Factory make;
};

struct ContractionComponent {
  ContractionAlgorithm id;
  std::string_view name;
  std::string_view description;
  component::Capabilities capabilities;
  component::Factory<
      CoarseGraph,
      const Graph &,
      StaticArray<NodeID>,
      const ContractionCoarseningContext &,
      contraction::MemoryContext &>
      contract;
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
