/**
 * @file kaminpar-dist/catalog.h
 * @brief Declares the descriptors and factories for distributed partitioning components.
 */
#pragma once

#include <array>
#include <span>
#include <string_view>

#include "kaminpar-dist/dkaminpar.h"

#include "kaminpar-common/component.h"
#include "kaminpar-common/component_instance.h"

namespace kaminpar {
template <typename T> class StaticArray;
} // namespace kaminpar

namespace kaminpar::dist {

class Coarsener;
class CoarseGraph;
class Clusterer;
struct ClusteringComponent;
class Partitioner;
class InitialPartitioner;
class GlobalRefinerFactory;

struct CoarsenerComponent {
  std::string_view name;
  component::Capabilities capabilities;
  component::Factory<
      Coarsener,
      const CoarseningContext &,
      const PartitionContext &,
      component::Instance<ClusteringComponent, Clusterer>>
      make;
};

struct ContractionComponent {
  std::string_view name;
  component::Capabilities capabilities;
  component::Factory<
      CoarseGraph,
      const DistributedGraph &,
      StaticArray<GlobalNodeID> &,
      const CoarseningContext &>
      contract;
};

extern const CoarsenerComponent global_coarsener_component;
extern const ContractionComponent global_contraction_component;

struct PartitionerComponent {
  PartitioningMode id;
  std::string_view name;
  std::array<std::string_view, 2> aliases;
  component::Capabilities capabilities;
  component::Factory<Partitioner, const Context &, const DistributedGraph &> make;
};

extern const PartitionerComponent deep_scheme;
extern const PartitionerComponent kway_scheme;

std::span<const PartitionerComponent> partitioner_components();

struct InitialPartitionerComponent {
  InitialPartitioningAlgorithm id;
  std::string_view name;
  std::array<std::string_view, 2> aliases;
  component::Capabilities capabilities;
  component::Factory<InitialPartitioner, const InitialPartitioningContext &> make;
};

extern const InitialPartitionerComponent kaminpar_initial_partitioner_component;
extern const InitialPartitionerComponent random_initial_partitioner_component;

std::span<const InitialPartitionerComponent> initial_partitioner_components();

struct RefinerComponent {
  RefinementAlgorithm id;
  std::string_view name;
  std::array<std::string_view, 2> aliases;
  component::Capabilities capabilities;
  std::string_view description;
  bool accepts_external_gain_cache;
  component::Factory<GlobalRefinerFactory, const Context &> make;
  void (*print_config)(const RefinementContext &, const ParallelContext &, std::ostream &) =
      nullptr;
};

std::span<const RefinerComponent> refiner_components();

extern const RefinerComponent noop_component;
extern const RefinerComponent batched_lp_component;
extern const RefinerComponent colored_lp_component;
extern const RefinerComponent jet_component;
extern const RefinerComponent node_balancer_component;
extern const RefinerComponent cluster_balancer_component;

struct ClusteringComponent {
  ClusteringAlgorithm id;
  std::string_view name;
  std::array<std::string_view, 2> aliases;
  std::string_view description;
  component::Capabilities capabilities;
  component::Factory<Clusterer, const CoarseningContext &, const ParallelContext &> make;
};

extern const ClusteringComponent global_lp_clusterer_component;
extern const ClusteringComponent global_hem_clusterer_component;
extern const ClusteringComponent global_hem_lp_clusterer_component;
extern const ClusteringComponent local_lp_clusterer_component;

std::span<const ClusteringComponent> clustering_components();

} // namespace kaminpar::dist
