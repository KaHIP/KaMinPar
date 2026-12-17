/**
 * @file transfer_chain.h
 * @brief Searches for additional transfers when the second destination is also full.
 */
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "kaminpar-shm/refinement/relay/prefix_matcher.h"

namespace kaminpar::shm::relay {

struct Prefix {
  BlockWeight weight;
  Score gain;
};

// Sending the first i + 1 vertices to the same block has the weight and
// gain in profile[i]. Every vertex occurs at most once in this order.
struct Front {
  BlockID from;
  BlockID to;
  std::vector<NodeID> nodes;
  std::vector<Prefix> profile;
};

// Fronts are grouped by source block. Append the vertices of committed
// transfers to changed. The profiles are hints and may become stale.
void extend_transfers(
    PartitionedGraph &p_graph,
    const PartitionContext &p_ctx,
    std::span<const Front> fronts,
    std::span<const std::size_t> offset,
    std::size_t max_hops,
    std::vector<NodeID> &changed
);

} // namespace kaminpar::shm::relay
