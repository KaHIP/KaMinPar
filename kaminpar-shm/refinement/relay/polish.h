/**
 * @file polish.h
 * @brief Searches beyond the sampled Relay lists on a feasible final partition.
 */
#pragma once

#include "kaminpar-shm/graph/partitioned_graph.h"

namespace kaminpar::shm::relay {

bool polish(PartitionedGraph &p_graph, const PartitionContext &p_ctx);

} // namespace kaminpar::shm::relay
