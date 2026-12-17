/**
 * @file region_cut.h
 * @brief Binary cut oracle for a directed transfer region.
 */
#pragma once

#include <cstdint>
#include <deque>
#include <limits>
#include <type_traits>
#include <vector>

#include "kaminpar-shm/kaminpar.h"

namespace kaminpar::shm::relay {

// Maximize the sum of rewards on the selected sites minus the cost of
// the undirected links leaving them. A reward may be negative. Scaling
// by an integral load allows us to price mass without rounding.
class RegionCut {
public:
  using Cost = std::conditional_t<sizeof(EdgeWeight) == 4, std::int64_t, __int128_t>;
  using Index = std::uint32_t;
  static constexpr Index kNone = std::numeric_limits<Index>::max();

  // Reset before building a new network. Add all links before solve().
  void reset(Index size);
  void reward(Index u, Cost value);
  void join(Index u, Index v, Cost weight);
  Cost solve();
  [[nodiscard]] bool selected(Index u) const;

  struct Groups {
    std::vector<Index> order;
    // End positions of weak components of the smallest optimizer.
    std::vector<Index> ends;
    // The remaining sites extend it to the largest optimizer, in
    // reverse topological order of residual strongly connected components.
  };

  [[nodiscard]] Groups groups(bool include_ties);

private:
  struct Arc {
    Index to;
    Index reverse;
    Cost residual;
  };

  struct Site {
    Cost excess = 0;
    Index first = 0;
    Index end = 0;
    Index current = 0; // One past the current arc, scanning backwards.
    Index distance = kNone;
  };

  void build_adjacency();
  void relabel(bool initial);
  void append_ties(Groups &groups, std::vector<unsigned char> &seen);
  std::vector<Site> _sites;
  std::vector<Arc> _arcs;
  bool _built = false;
  std::vector<Index> _queue;
  std::deque<Index> _active;
};

} // namespace kaminpar::shm::relay
