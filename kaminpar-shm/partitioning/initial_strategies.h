/**
 * @file kaminpar-shm/partitioning/initial_strategies.h
 * @brief Describes initial partitioning strategies and their prerequisites for the deep and
 *        k-way schemes.
 */
#pragma once

#include <span>
#include <string_view>

#include "kaminpar-shm/datastructures/partitioned_graph.h"

#include "kaminpar-common/component.h"

namespace kaminpar::shm {

class DeepMultilevelPartitioner;
class KWayMultilevelPartitioner;

template <typename Mode, typename Scheme> struct InitialPartitioningStrategy {
  Mode id;
  std::string_view name;
  component::Capabilities capabilities;
  PartitionedGraph (Scheme::*partition)(const Graph *);
  bool power_of_two_blocks_only = false;
  bool requires_previous_partition = false;
};

using DeepInitialStrategy =
    InitialPartitioningStrategy<DeepInitialPartitioningMode, DeepMultilevelPartitioner>;
using KwayInitialStrategy =
    InitialPartitioningStrategy<KwayInitialPartitioningMode, KWayMultilevelPartitioner>;

std::span<const DeepInitialStrategy> deep_initial_strategies();
std::span<const KwayInitialStrategy> kway_initial_strategies();

} // namespace kaminpar::shm
