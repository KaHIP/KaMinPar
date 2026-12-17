/**
 * @file region_profiles.cc
 * @brief Orders cooperative moves using a sequence of nested cuts.
 */
#include "kaminpar-shm/refinement/relay/region_profiles.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include <tbb/blocked_range.h>
#include <tbb/enumerable_thread_specific.h>
#include <tbb/parallel_for.h>

#include "kaminpar-shm/graph/graph.h"
#include "kaminpar-shm/refinement/relay/prefix_matcher.h"
#include "kaminpar-shm/refinement/relay/region_cut.h"
#include "kaminpar-shm/refinement/relay/transfer_chain.h"

#include "kaminpar-common/assert.h"
#include "kaminpar-common/datastructures/fast_reset_array.h"
#include "kaminpar-common/timer.h"

namespace kaminpar::shm::relay {
namespace {

using Index = RegionCut::Index;
using Cost = RegionCut::Cost;
constexpr Index kOutside = RegionCut::kNone;
constexpr Index kMoved = kOutside - 1;

struct Site {
  NodeID node;
  BlockID to;
};

template <typename Graph>
std::vector<std::vector<Site>> boundary(const Graph &graph, const PartitionedGraph &p_graph) {
  struct Local {
    FastResetArray<Score> scores;
    std::vector<std::vector<Site>> rows;
  };
  tbb::enumerable_thread_specific<Local> locals([&] {
    return Local{FastResetArray<Score>(p_graph.k()), std::vector<std::vector<Site>>(p_graph.k())};
  });
  tbb::parallel_for(tbb::blocked_range<NodeID>(0, graph.n(), 2048), [&](const auto &range) {
    auto &[scores, rows] = locals.local();
    for (NodeID u = range.begin(); u != range.end(); ++u) {
      const BlockID from = p_graph.block(u);
      BlockID to = from;
      Score best = 0;
      graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
        const BlockID b = p_graph.block(v);
        if (b != from && w > 0) {
          const Score rating = scores[b] += w;
          if (rating > best) {
            best = rating;
            to = b;
          }
        }
      });
      if (to != from) {
        rows[from].push_back({u, to});
      }
      scores.clear();
    }
  });
  std::vector<std::vector<Site>> rows(p_graph.k());
  for (const auto &local : locals) {
    for (const BlockID a : p_graph.blocks()) {
      const auto &v = local.rows[a];
      rows[a].insert(rows[a].end(), v.begin(), v.end());
    }
  }
  return rows;
}

// Searches in different source blocks never touch the same slot. A
// search may read slot[v] only after checking that v belongs to its source.
template <typename Graph> class Region {
public:
  Region(
      const Graph &graph,
      const PartitionedGraph &p_graph,
      const BlockID from,
      std::vector<Index> &slot,
      RegionCut &cut
  )
      : _graph(graph),
        _p_graph(p_graph),
        _from(from),
        _slot(slot),
        _cut(cut) {}

  std::vector<Front>
  build(std::vector<Site> &row, const RegionSearch search, const std::size_t volume) {
    if (row.empty()) {
      return {};
    }
    constexpr std::size_t max_sites = 1u << 20;
    constexpr std::size_t max_arcs = 1u << 23;
    if (search.radius <= 1) {
      return profiles(row, search, {volume, max_sites, max_arcs});
    }

    // At a junction the closest part of the interface need not be the
    // best recipient of a connected group. Allow the same interior site
    // to participate in several alternative cuts. Divide the source
    // budget among the recipients in proportion to their seed counts.
    std::vector<std::vector<Site>> seeds(_p_graph.k());
    for (const Site s : row) {
      seeds[s.to].push_back(s);
    }
    std::vector<Front> result;
    for (auto &roots : seeds) {
      if (roots.empty()) {
        continue;
      }
      const auto share = [&](const std::size_t n) {
        return n * roots.size() / row.size();
      };
      const Budget budget{share(std::min(volume, max_sites)), share(max_sites), share(max_arcs)};
      auto list = profiles(roots, search, budget);
      KASSERT(list.size() <= 1u);
      if (!list.empty()) {
        result.push_back(std::move(list.front()));
      }
    }
    return result;
  }

private:
  struct Budget {
    std::size_t target;
    std::size_t sites;
    std::size_t arcs;
  };

  std::vector<Front>
  profiles(std::vector<Site> &row, const RegionSearch search, const Budget budget) {
    expand(row, search.radius, budget);
    if (row.empty()) {
      return {};
    }

    // Components never cross a target boundary. For a transfer S to b,
    // the cut reward is w(S,b) - w(S,from \\ S). All other blocks cancel.
    const auto q = search.release_denominator;
    solve(row, q ? static_cast<Cost>(q) : 1, q ? -1 : 0, true);
    const auto groups = _cut.groups(q == 0);
    std::vector<Site> order;
    order.reserve(groups.order.size());
    for (const auto id : groups.order) {
      order.push_back(row[id]);
    }

    std::vector<Piece> pieces;
    Index first = 0;
    for (const Index last : groups.ends) {
      auto sites = std::span(order).subspan(first, last - first);
      const auto [weight, gain] = measure(sites);
      split(sites, weight, gain, 8, pieces);
      for (const auto &s : sites) {
        _slot[s.node] = kOutside;
      }
      first = last;
    }
    // Merge the component orders by marginal gain per unit of mass.
    // Earlier pieces of a price split have strictly greater density.
    std::stable_sort(pieces.begin(), pieces.end(), [](const Piece &x, const Piece &y) {
      return static_cast<__int128_t>(x.gain) * std::max<BlockWeight>(y.weight, 1) >
             static_cast<__int128_t>(y.gain) * std::max<BlockWeight>(x.weight, 1);
    });
    std::vector<Front> by_target(_p_graph.k());
    for (const auto &piece : pieces) {
      for (const auto &s : piece.sites) {
        by_target[s.to].nodes.push_back(s.node);
      }
    }
    // Optional components follow every profitable component of the same
    // orientation. Each whole component adds zero to the unpriced cut.
    for (const auto &s : std::span(order).subspan(first)) {
      by_target[s.to].nodes.push_back(s.node);
    }
    std::vector<Front> result;
    for (const auto b : _p_graph.blocks()) {
      auto &front = by_target[b];
      if (front.nodes.empty()) {
        continue;
      }
      front.from = _from;
      front.to = b;
      front.profile.reserve(front.nodes.size());
      Prefix x{};
      for (const auto u : front.nodes) {
        x.weight += _graph.node_weight(u);
        x.gain += marginal(u, b);
        _slot[u] = kMoved;
        front.profile.push_back(x);
      }
      for (const auto u : front.nodes) {
        _slot[u] = kOutside;
      }
      result.push_back(std::move(front));
    }
    return result;
  }

  struct Piece {
    std::span<Site> sites;
    BlockWeight weight;
    Score gain;
  };

  void expand(std::vector<Site> &row, const std::size_t radius, Budget budget) {
    std::sort(row.begin(), row.end(), [](const Site &x, const Site &y) { return x.node < y.node; });
    const auto add = [&](const Site s, const Index index) {
      const auto degree = _graph.degree(s.node);
      if (degree > budget.arcs || index >= budget.sites) {
        return false;
      }
      budget.arcs -= degree;
      _slot[s.node] = index;
      return true;
    };
    Index count = 0;
    for (const Site s : row) {
      if (add(s, count)) {
        row[count++] = s;
      }
    }
    row.resize(count);
    const auto target = std::min(budget.sites, std::max<std::size_t>(128, budget.target));
    std::size_t first = 0;
    for (std::size_t d = 0; d < radius && first < row.size() && row.size() < target; ++d) {
      const std::size_t end = row.size();
      for (; first < end && row.size() < target; ++first) {
        const auto [u, to] = row[first];
        _graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
          if (w > 0 && _p_graph.block(v) == _from && _slot[v] == kOutside && row.size() < target &&
              add({v, to}, static_cast<Index>(row.size()))) {
            row.push_back({v, to});
          }
        });
      }
    }
    // Keep the index for the first cut. solve() releases the slots.
  }

  Score marginal(const NodeID u, const BlockID to) const {
    Score result = 0;
    _graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
      if (u == v) {
        return;
      }
      const auto b = _p_graph.block(v);
      if (b == _from) {
        result += _slot[v] == kMoved ? w : -w;
      } else if (b == to) {
        result += w;
      }
    });
    return result;
  }

  Prefix measure(const std::span<Site> sites) {
    Prefix x{};
    for (const auto &s : sites) {
      x.weight += _graph.node_weight(s.node);
      x.gain += marginal(s.node, s.to);
      _slot[s.node] = kMoved;
    }
    for (const auto &s : sites) {
      _slot[s.node] = kOutside;
    }
    return x;
  }

  Cost solve(
      const std::span<Site> sites, const Cost scale, const Cost price, const bool indexed = false
  ) {
    _cut.reset(static_cast<Index>(sites.size()));
    if (!indexed) {
      for (Index i = 0; i < sites.size(); ++i) {
        _slot[sites[i].node] = i;
      }
    }
    for (Index i = 0; i < sites.size(); ++i) {
      const auto [u, to] = sites[i];
      Score reward = 0;
      _graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
        if (u == v || !w) {
          return;
        }
        const auto b = _p_graph.block(v);
        if (b == to) {
          reward += w;
        }
        if (b != _from) {
          return;
        }
        const Index j = _slot[v];
        if (j == kMoved) {
          reward += w;
        } else if (j == kOutside || sites[j].to != to) {
          reward -= w;
        } else if (i < j) {
          _cut.join(i, j, scale * w);
        }
      });
      _cut.reward(i, scale * reward - price * _graph.node_weight(u));
    }
    for (const auto &s : sites) {
      _slot[s.node] = kOutside;
    }
    return _cut.solve();
  }

  // At price gain/weight, taking the entire group and taking nothing
  // both score zero. A strictly better subset gives a new breakpoint.
  // Optimize the rest with the first portion already across the boundary.
  void split(
      std::span<Site> sites,
      const BlockWeight weight,
      const Score gain,
      const unsigned depth,
      std::vector<Piece> &pieces
  ) {
    if (depth > 0 && weight > 0 && sites.size() > 1) {
      const Cost margin = solve(sites, weight, gain);
      if (margin > 0) {
        Index left = 0;
        BlockWeight mass = 0;
        for (Index i = 0; i < sites.size(); ++i) {
          if (_cut.selected(i)) {
            mass += _graph.node_weight(sites[i].node);
            std::swap(sites[i], sites[left++]);
          }
        }
        KASSERT(left > 0u && left < sites.size());
        const auto score = static_cast<Score>((margin + static_cast<Cost>(gain) * mass) / weight);
        split(sites.first(left), mass, score, depth - 1, pieces);
        split(sites.subspan(left), weight - mass, gain - score, depth - 1, pieces);
        return;
      }
    }
    pieces.push_back({sites, weight, gain});
    for (const auto &s : sites) {
      _slot[s.node] = kMoved;
    }
  }

  const Graph &_graph;
  const PartitionedGraph &_p_graph;
  const BlockID _from;
  std::vector<Index> &_slot;
  RegionCut &_cut;
};

// Paths and pairs may consume sites shared with other lists. A path
// checks every original label. PrefixMatcher stops at the first site
// no longer in its source block. Gain estimates only order and prune.
bool match_profiles(
    PartitionedGraph &p_graph,
    const PartitionContext &p_ctx,
    const std::vector<Front> &fronts,
    const std::vector<std::size_t> &offset
) {
  std::vector<NodeID> changed;
  extend_transfers(p_graph, p_ctx, fronts, offset, RelayRefinementContext::kMaxHops, changed);
  std::vector<std::size_t> head(fronts.size()), queue(fronts.size());
  std::vector<Score> peak(fronts.size());
  const auto skip_consumed = [&](const std::size_t i) {
    const auto &f = fronts[i];
    while (head[i] < f.nodes.size() && p_graph.block(f.nodes[head[i]]) != f.from) {
      ++head[i];
    }
  };
  for (std::size_t i = 0; i < fronts.size(); ++i) {
    const auto &f = fronts[i];
    skip_consumed(i);
    for (const auto x : f.profile) {
      peak[i] = std::max(peak[i], x.gain);
    }
    queue[i] = i;
  }
  const auto left = [&](const std::size_t i) {
    return std::span(fronts[i].nodes).subspan(head[i]);
  };
  const auto profit = [&](const std::size_t i) {
    return peak[i] - (head[i] ? fronts[i].profile[head[i] - 1].gain : 0);
  };
  std::sort(queue.begin(), queue.end(), [&](const auto i, const auto j) {
    return std::pair{profit(i), i} > std::pair{profit(j), j};
  });

  PrefixMatcher matcher;
  for (unsigned pass = 0; pass < 2; ++pass) {
    const auto before = changed.size();
    for (const auto i : queue) {
      if (profit(i) <= 0 || left(i).empty()) {
        continue;
      }
      const auto &first = fronts[i];
      const auto a = first.from, b = first.to;
      Match best = matcher.best_move(p_graph, p_ctx, a, b, a, left(i), {});
      auto mate = fronts.size();
      if (best.gain < profit(i)) {
        for (auto j = offset[b]; j < offset[b + 1]; ++j) {
          if (left(j).empty()) {
            continue;
          }
          const auto trial =
              matcher.best_move(p_graph, p_ctx, a, b, fronts[j].to, left(i), left(j));
          if (trial.gain > best.gain) {
            best = trial;
            mate = j;
          }
        }
      }
      if (best.gain > 0) {
        const auto apply = [&](const auto j, const auto n) {
          for (const auto u : left(j).first(n)) {
            KASSERT(p_graph.block(u) == fronts[j].from);
            p_graph.set_block(u, fronts[j].to);
            changed.push_back(u);
          }
          head[j] += n;
          skip_consumed(j);
        };
        apply(i, best.first);
        if (best.second) {
          apply(mate, best.second);
        }
      }
    }
    if (before == changed.size()) {
      break;
    }
  }
  return !changed.empty();
}

template <typename Graph>
bool pass(
    const Graph &graph,
    PartitionedGraph &p_graph,
    const PartitionContext &p_ctx,
    const RegionSearch search,
    const std::size_t volume
) {
  std::vector<std::vector<Front>> groups(p_graph.k());
  {
    auto rows = boundary(graph, p_graph);
    std::vector<Index> slot(p_graph.n(), kOutside);
    tbb::enumerable_thread_specific<RegionCut> cuts;
    tbb::parallel_for(BlockID{0}, p_graph.k(), [&](const BlockID a) {
      Region region(graph, p_graph, a, slot, cuts.local());
      groups[a] = region.build(rows[a], search, volume);
    });
  }
  std::vector<Front> fronts;
  std::vector<std::size_t> offset(p_graph.k() + 1);
  for (const auto a : p_graph.blocks()) {
    auto &list = groups[a];
    fronts.insert(
        fronts.end(), std::make_move_iterator(list.begin()), std::make_move_iterator(list.end())
    );
    offset[a + 1] = fronts.size();
  }
  return match_profiles(p_graph, p_ctx, fronts, offset);
}

} // namespace

bool improve_by_regions(
    PartitionedGraph &p_graph, const PartitionContext &p_ctx, const RegionSearch search
) {
  SCOPED_TIMER("Regional transfers");
  return reified(p_graph.graph(), [&](const auto &graph) {
    bool improved = false;
    // The first pass can discover profitable regions well behind a
    // nearly stationary interface. Revisit the changed boundary with
    // a smaller interior budget to repair the new junctions.
    const std::size_t average = p_graph.n() / p_graph.k();
    for (std::size_t i = 0; i < search.rounds; ++i) {
      auto current = search;
      std::size_t volume = average;
      if (search.radius <= 1) {
        volume -= volume / 8;
      } else if (i > 0) {
        volume /= 4;
        current.radius = std::min<std::size_t>(current.radius, 96);
      }
      if (!pass(graph, p_graph, p_ctx, current, volume)) {
        break;
      }
      improved = true;
    }
    return improved;
  });
}

} // namespace kaminpar::shm::relay
