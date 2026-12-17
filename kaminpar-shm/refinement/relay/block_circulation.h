/**
 * @file block_circulation.h
 * @brief Selects balanced batches of unit transfers with integer marginal gains.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "kaminpar-shm/refinement/relay/prefix_matcher.h"

namespace kaminpar::shm::relay {

struct Offer {
  Score credit;
  NodeID node;
};

// One vertex per block, plus a reservoir for unused capacity. Each ordered
// pair can carry a prefix of a list of transfers, sorted by decreasing credit.
// First maximize total credit, then the number of transfers (to cross ties).
class BlockCirculation {
public:
  using Amount = std::int64_t;

  explicit BlockCirculation(BlockID k);

  // The caller keeps each sorted list alive and unchanged through solve().
  std::size_t offer(BlockID from, BlockID to, std::span<const Offer> list);
  void allow(BlockID block, Amount min_change, Amount max_change);
  void solve();

  [[nodiscard]] Amount selected(std::size_t index) const;
  [[nodiscard]] double price(BlockID block) const;

private:
  // Prices accumulate over paths, including the tie breaker. Use a wider
  // integer even when individual weights fit in 32 bits.
  using Cost = __int128_t;

  struct Link {
    BlockID from;
    BlockID to;
    std::span<const Offer> offers;
    Amount low;
    Amount high;
    Amount sent;

    [[nodiscard]] Amount room(bool back) const;
    [[nodiscard]] Cost cost(bool back, Cost scale) const;
    [[nodiscard]] Amount run(bool back, Amount bound) const;
  };

  struct Arc {
    std::size_t link;
    bool back;
  };

  std::size_t insert(Link link);
  void augment(BlockID source);

  const BlockID _reservoir;
  const Cost _scale;
  std::vector<std::vector<Arc>> _adjacency;
  std::vector<Link> _links;
  std::vector<Amount> _excess;
  std::vector<Cost> _potential;
  std::vector<Cost> _distance;
  std::vector<Arc> _parent;
  std::vector<unsigned char> _closed;
};

} // namespace kaminpar::shm::relay
