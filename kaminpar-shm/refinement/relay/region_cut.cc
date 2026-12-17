/**
 * @file region_cut.cc
 * @brief FIFO preflow with implicit terminals and extraction of tied transfers.
 */
#include "kaminpar-shm/refinement/relay/region_cut.h"

#include <algorithm>

#include "kaminpar-common/assert.h"

namespace kaminpar::shm::relay {

void RegionCut::reset(const Index size) {
  _sites.clear();
  _sites.resize(size);
  _arcs.clear();
  _built = false;
  _queue.reserve(size);
}

void RegionCut::reward(const Index u, const Cost value) {
  _sites[u].excess = value;
}

void RegionCut::join(const Index u, const Index v, const Cost weight) {
  KASSERT(!_built && u != v && weight > 0 && _arcs.size() < kNone / 2);
  // Until build_adjacency(), each slot holds an undirected link.
  ++_sites[u].end;
  ++_sites[v].end;
  _arcs.push_back({u, v, weight});
}

// Expand the link list into contiguous rows of residual arcs. A reverse
// scan of a row visits the most recently added neighbor first.
void RegionCut::build_adjacency() {
  const auto links = static_cast<Index>(_arcs.size());
  _arcs.resize(2 * links);
  Index size = 0;
  for (auto &x : _sites) {
    size += x.end;
    x.end = x.first = size;
  }
  KASSERT(size == _arcs.size());
  std::vector<Arc> pending;
  for (Index i = links; i > 0;) {
    --i;
    const auto [u, v, w] = pending.empty() ? _arcs[i] : pending[i];
    const Index a = --_sites[u].first;
    const Index b = --_sites[v].first;
    // The region builder uses u < v and nondecreasing u. Every earlier
    // link occupies a slot in u or a preceding row, so a and b are at
    // least i. For other orders save the unread prefix before overwriting it.
    if ((a < i || b < i) && pending.empty()) {
      pending.assign(_arcs.begin(), _arcs.begin() + i);
    }
    _arcs[a] = {v, b, w};
    _arcs[b] = {u, a, w};
  }
  _built = true;
}

// Exact distances to an unsatisfied demand, following residual arcs in
// reverse. Excess stranded outside this set need not return to a source.
void RegionCut::relabel(const bool initial) {
  _queue.clear();
  _active.clear();
  for (Index u = 0; u < _sites.size(); ++u) {
    auto &x = _sites[u];
    x.current = x.end;
    x.distance = kNone;
    if (x.excess < 0) {
      x.distance = 0;
      _queue.push_back(u);
    }
  }
  for (std::size_t i = 0; i < _queue.size(); ++i) {
    const auto &x = _sites[_queue[i]];
    for (Index e = x.end; e != x.first;) {
      const auto &arc = _arcs[--e];
      const auto v = arc.to;
      auto &y = _sites[v];
      // Every link has positive capacity in both directions initially.
      if (y.distance == kNone && (initial || _arcs[arc.reverse].residual > 0)) {
        y.distance = x.distance + 1;
        _queue.push_back(v);
        if (y.excess > 0) {
          _active.push_back(v);
        }
      }
    }
  }
}

RegionCut::Cost RegionCut::solve() {
  const bool initial = !_built;
  if (initial) {
    build_adjacency();
  }
  // With no price, positive rewards are on the target boundary. Push
  // from that thin set so excess on the wider outer rim stays local.
  const std::size_t interval = _sites.size() + _arcs.size();
  relabel(initial);
  while (!_active.empty()) {
    std::size_t work = 0;
    while (!_active.empty() && work <= interval) {
      auto &x = _sites[_active.front()];
      _active.pop_front();
      while (x.excess > 0) {
        for (; x.current != x.first; --x.current) {
          ++work;
          auto &arc = _arcs[x.current - 1];
          auto &y = _sites[arc.to];
          if (arc.residual == 0 || y.distance >= x.distance) {
            continue;
          }
          const Cost amount = std::min(x.excess, arc.residual);
          if (y.excess <= 0 && y.excess + amount > 0) {
            _active.push_back(arc.to);
          }
          arc.residual -= amount;
          _arcs[arc.reverse].residual += amount;
          y.excess += amount;
          x.excess -= amount;
          if (!x.excess) {
            break;
          }
        }
        if (!x.excess) {
          break;
        }
        Index low = kNone;
        for (Index e = x.end; e != x.first;) {
          ++work;
          const auto &arc = _arcs[--e];
          if (arc.residual > 0 && _sites[arc.to].distance < low) {
            low = _sites[arc.to].distance;
            x.current = e + 1;
          }
        }
        if (low >= _sites.size() - 1) {
          x.distance = kNone;
          break;
        }
        x.distance = low + 1;
      }
    }
    if (!_active.empty()) {
      relabel(false);
    }
  }
  // For any set S its reward minus cut equals its remaining excess
  // minus residual capacity leaving S. The sites reachable from positive
  // excess attain the upper bound. Every optimum must contain them.
  Cost value = 0;
  _queue.clear();
  for (Index u = 0; u < _sites.size(); ++u) {
    auto &x = _sites[u];
    x.distance = kNone;
    if (x.excess > 0) {
      value += x.excess;
      x.distance = 0;
      _queue.push_back(u);
    }
  }
  for (std::size_t i = 0; i < _queue.size(); ++i) {
    for (Index e = _sites[_queue[i]].end; e != _sites[_queue[i]].first;) {
      const auto &arc = _arcs[--e];
      auto &y = _sites[arc.to];
      if (arc.residual > 0 && y.distance == kNone) {
        KASSERT(y.excess >= 0);
        y.distance = 0;
        _queue.push_back(arc.to);
      }
    }
  }
  return value;
}

bool RegionCut::selected(const Index u) const {
  return _sites[u].distance != kNone;
}

RegionCut::Groups RegionCut::groups(const bool include_ties) {
  Groups groups;
  std::vector<unsigned char> seen(_sites.size());
  for (Index u = 0; u < _sites.size(); ++u) {
    if (!selected(u) || seen[u]) {
      continue;
    }
    const auto start = groups.order.size();
    seen[u] = 1;
    groups.order.push_back(u);
    for (auto i = start; i < groups.order.size(); ++i) {
      for (Index e = _sites[groups.order[i]].end; e != _sites[groups.order[i]].first;) {
        const Index v = _arcs[--e].to;
        if (selected(v) && !seen[v]) {
          seen[v] = 1;
          groups.order.push_back(v);
        }
      }
    }
    groups.ends.push_back(static_cast<Index>(groups.order.size()));
  }
  if (include_ties) {
    append_ties(groups, seen);
  }
  return groups;
}

void RegionCut::append_ties(Groups &groups, std::vector<unsigned char> &seen) {
  // No optimal set can include a site that can reach a demand. What
  // remains after both reachability searches can move at zero cost.
  _queue.clear();
  for (Index u = 0; u < _sites.size(); ++u) {
    _sites[u].current = _sites[u].end;
    if (_sites[u].excess < 0) {
      seen[u] = 1;
      _queue.push_back(u);
    }
  }
  for (std::size_t i = 0; i < _queue.size(); ++i) {
    for (Index e = _sites[_queue[i]].end; e != _sites[_queue[i]].first;) {
      const auto &arc = _arcs[--e];
      if (!seen[arc.to] && _arcs[arc.reverse].residual > 0) {
        seen[arc.to] = 1;
        _queue.push_back(arc.to);
      }
    }
  }

  // Iterative Kosaraju on the optional sites. After each component,
  // the prefix is closed under successors and still optimal.
  std::vector<Index> finish;
  _queue.clear();
  for (Index u = 0; u < _sites.size(); ++u) {
    if (seen[u]) {
      continue;
    }
    seen[u] = 2;
    _queue.push_back(u);
    while (!_queue.empty()) {
      const auto v = _queue.back();
      auto &e = _sites[v].current;
      while (e != _sites[v].first) {
        const auto &arc = _arcs[e - 1];
        if (!seen[arc.to] && _arcs[arc.reverse].residual > 0) {
          break;
        }
        --e;
      }
      if (e == _sites[v].first) {
        finish.push_back(v);
        _queue.pop_back();
      } else {
        const auto w = _arcs[--e].to;
        seen[w] = 2;
        _queue.push_back(w);
      }
    }
  }
  for (auto it = finish.rbegin(); it != finish.rend(); ++it) {
    if (seen[*it] != 2) {
      continue;
    }
    auto start = groups.order.size();
    seen[*it] = 1;
    groups.order.push_back(*it);
    for (auto i = start; i < groups.order.size(); ++i) {
      for (Index e = _sites[groups.order[i]].end; e != _sites[groups.order[i]].first;) {
        const auto &arc = _arcs[--e];
        const auto v = arc.to;
        if (seen[v] == 2 && arc.residual > 0) {
          seen[v] = 1;
          groups.order.push_back(v);
        }
      }
    }
  }
}

} // namespace kaminpar::shm::relay
