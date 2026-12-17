/**
 * @file region_profiles.h
 * @brief Derives and matches transfer profiles from entire boundary regions.
 */
#pragma once

#include <cstddef>

#include "kaminpar-shm/graph/partitioned_graph.h"

namespace kaminpar::shm::relay {

struct RegionSearch {
  std::size_t radius;
  std::size_t rounds;
  // A positive value q also explores transfers costing up to 1/q
  // cut units per unit of mass released.
  unsigned release_denominator = 0;
};

bool improve_by_regions(
    PartitionedGraph &p_graph, const PartitionContext &p_ctx, RegionSearch search
);

} // namespace kaminpar::shm::relay
