#pragma once

#include <utility>

#include "kaminpar-shm/kaminpar.h"

namespace kaminpar::shm {

// The paper balancer updates its cache directly. Also record those moves for
// incremental cut accounting, including vertices moved repeatedly in one pass.
template <typename GainCache, typename MoveTracker> class TrackedGainCache {
public:
  constexpr static bool kIteratesExactGains = GainCache::kIteratesExactGains;

  static constexpr bool kIteratesSourceBlock = [] {
    if constexpr (requires { GainCache::kIteratesSourceBlock; }) {
      return GainCache::kIteratesSourceBlock;
    }
    return false;
  }();

  TrackedGainCache(GainCache &cache, const MoveTracker &track_move)
      : _cache(cache),
        _track_move(track_move) {}

  EdgeWeight conn(const NodeID u, const BlockID block) const {
    return _cache.conn(u, block);
  }

  template <typename Lambda> void gains(const NodeID u, const BlockID from, Lambda &&lambda) const {
    _cache.gains(u, from, std::forward<Lambda>(lambda));
  }

  void move(const NodeID u, const BlockID from, const BlockID to) {
    _cache.move(u, from, to);
    _track_move(u, from, to);
  }

private:
  GainCache &_cache;
  const MoveTracker &_track_move;
};

} // namespace kaminpar::shm
