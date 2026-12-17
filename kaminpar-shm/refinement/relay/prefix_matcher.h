/**
 * @file prefix_matcher.h
 * @brief Jointly selects two transfers, including their edge interactions.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "kaminpar-shm/graph/partitioned_graph.h"

#include "kaminpar-common/datastructures/dynamic_map.h"

namespace kaminpar::shm::relay {

using Score = std::int64_t;

struct Match {
  std::size_t first = 0;
  std::size_t second = 0;
  Score gain = 0;
};

// A sends x to B, B sends y to C. A == C means a swap. All four bounds are
// inclusive. Expressing them as differences avoids adding a load to a capacity.
struct Limits {
  Limits(
      const PartitionedGraph &p_graph,
      const PartitionContext &p_ctx,
      BlockID a,
      BlockID b,
      BlockID c
  );

  BlockWeight max_first;
  BlockWeight max_second;
  BlockWeight max_incoming;
  BlockWeight max_outgoing;
};

class PrefixMatcher {
public:
  // Both lists must contain distinct nodes. Stop at the first node that no
  // longer belongs to the expected source. Either prefix may be empty.
  Match best_move(
      const PartitionedGraph &p_graph,
      const PartitionContext &p_ctx,
      BlockID a,
      BlockID b,
      BlockID c,
      std::span<const NodeID> first,
      std::span<const NodeID> second
  );

private:
  struct Interval {
    Score sum = 0;
    Score best = 0;
    std::size_t end = 0;
  };

  static Interval join(Interval left, Interval right);
  void build();
  void discount(std::size_t index, Score amount);
  Interval query(std::size_t begin, std::size_t end) const;

  DynamicFlatMap<NodeID, std::size_t> _position;
  std::vector<BlockWeight> _weights;
  std::vector<Interval> _tree;
  std::size_t _base = 0;
};

} // namespace kaminpar::shm::relay
