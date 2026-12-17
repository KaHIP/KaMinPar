/**
 * @file balanced_moves.h
 * @brief Searches balanced batches of interacting moves on exposed boundaries.
 */
#pragma once

#include <cstddef>

#include "kaminpar-shm/graph/partitioned_graph.h"

namespace kaminpar::shm::relay {

bool improve_by_batches(
    PartitionedGraph &p_graph, const PartitionContext &p_ctx, std::size_t rounds
);

} // namespace kaminpar::shm::relay
