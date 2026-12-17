/**
 * @file block_circulation.cc
 * @brief Successive shortest paths with bundled moves on the quotient graph.
 */
#include "kaminpar-shm/refinement/relay/block_circulation.h"

#include <algorithm>

#include "kaminpar-common/assert.h"

namespace kaminpar::shm::relay {

BlockCirculation::BlockCirculation(const BlockID k)
    : _reservoir(k),
      // A simple residual cycle contains at most k+1 arcs. One unit of
      // credit must outweigh all ties on that cycle. By cycle decomposition
      // this also maximizes credit over the whole circulation.
      _scale(std::max<Cost>(65536, static_cast<Cost>(k) + 2)),
      _adjacency(k + 1),
      _excess(k + 1),
      _potential(k + 1),
      _distance(k + 1),
      _parent(k + 1),
      _closed(k + 1) {}

BlockCirculation::Amount BlockCirculation::Link::room(const bool back) const {
  return back ? sent - low : high - sent;
}

BlockCirculation::Cost BlockCirculation::Link::cost(const bool back, const Cost scale) const {
  if (offers.empty()) {
    return 0;
  }
  const Cost value = scale * offers[back ? sent - 1 : sent].credit + 1;
  return back ? value : -value;
}

// Send all consecutive offers at this marginal cost in one augmentation.
BlockCirculation::Amount BlockCirculation::Link::run(const bool back, const Amount bound) const {
  Amount high_run = std::min(room(back), bound);
  if (offers.empty() || high_run <= 1) {
    return high_run;
  }
  const auto marginal = [&](const Amount n) {
    return offers[back ? sent - n : sent + n - 1].credit;
  };
  Amount low_run = 1;
  const Score first = marginal(1);
  while (low_run < high_run) {
    const Amount mid = low_run + (high_run - low_run + 1) / 2;
    if (marginal(mid) == first) {
      low_run = mid;
    } else {
      high_run = mid - 1;
    }
  }
  return low_run;
}

std::size_t BlockCirculation::insert(const Link link) {
  const std::size_t id = _links.size();
  _adjacency[link.from].push_back({id, false});
  _adjacency[link.to].push_back({id, true});
  _links.push_back(link);
  _excess[link.from] -= link.sent;
  _excess[link.to] += link.sent;
  return id;
}

std::size_t
BlockCirculation::offer(const BlockID from, const BlockID to, const std::span<const Offer> list) {
  KASSERT(from < _reservoir && to < _reservoir && from != to);
  KASSERT(
      std::is_sorted(list.begin(), list.end(), [](auto a, auto b) { return a.credit > b.credit; }),
      assert::heavy
  );
  // Saturate all profitable arcs, including ties. Every residual cost
  // is now nonnegative, but the flow can violate conservation.
  const auto it =
      std::partition_point(list.begin(), list.end(), [](const Offer &x) { return x.credit >= 0; });
  return insert({from, to, list, 0, static_cast<Amount>(list.size()), it - list.begin()});
}

void BlockCirculation::allow(
    const BlockID block, const Amount min_change, const Amount max_change
) {
  KASSERT(block < _reservoir && min_change <= 0 && max_change >= 0);
  insert({block, _reservoir, {}, min_change, max_change, 0});
}

void BlockCirculation::augment(const BlockID source) {
  constexpr Cost inf = Cost{1} << 120;
  std::fill(_distance.begin(), _distance.end(), inf);
  std::fill(_closed.begin(), _closed.end(), false);
  _distance[source] = 0;
  BlockID sink = source;
  while (true) {
    Cost best = inf;
    for (BlockID v = 0; v <= _reservoir; ++v) {
      if (!_closed[v] && _distance[v] < best) {
        best = _distance[v];
        sink = v;
      }
    }
    KASSERT(best < inf); // Undoing all offers is always feasible.
    if (_excess[sink] < 0) {
      break;
    }
    _closed[sink] = true;
    for (const Arc arc : _adjacency[sink]) {
      const auto &edge = _links[arc.link];
      const auto v = arc.back ? edge.from : edge.to;
      if (_closed[v] || !edge.room(arc.back)) {
        continue;
      }
      const Cost reduced = edge.cost(arc.back, _scale) + _potential[sink] - _potential[v];
      KASSERT(reduced >= 0);
      if (best + reduced < _distance[v]) {
        _distance[v] = best + reduced;
        _parent[v] = arc;
      }
    }
  }

  // Cap the increment at the sink distance, including for unsettled
  // vertices. The reverse of each path arc then has reduced cost zero.
  for (BlockID v = 0; v <= _reservoir; ++v) {
    _potential[v] += std::min(_distance[v], _distance[sink]);
  }
  Amount delta = std::min(_excess[source], -_excess[sink]);
  for (BlockID v = sink; v != source;) {
    const Arc arc = _parent[v];
    const auto &edge = _links[arc.link];
    delta = edge.run(arc.back, delta);
    v = arc.back ? edge.to : edge.from;
  }
  KASSERT(delta > 0);
  for (BlockID v = sink; v != source;) {
    const Arc arc = _parent[v];
    auto &edge = _links[arc.link];
    edge.sent += arc.back ? -delta : delta;
    v = arc.back ? edge.to : edge.from;
  }
  _excess[source] -= delta;
  _excess[sink] += delta;
}

void BlockCirculation::solve() {
  for (BlockID v = 0; v <= _reservoir; ++v) {
    while (_excess[v] > 0) {
      augment(v);
    }
  }
  KASSERT(std::all_of(_excess.begin(), _excess.end(), [](auto x) { return x == 0; }));
}

BlockCirculation::Amount BlockCirculation::selected(const std::size_t index) const {
  return _links[index].sent;
}

double BlockCirculation::price(const BlockID block) const {
  return static_cast<double>(_potential[_reservoir] - _potential[block]) /
         static_cast<double>(_scale);
}

} // namespace kaminpar::shm::relay
