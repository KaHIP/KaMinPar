/**
 * @file balanced_moves.cc
 * @brief Combines cut-safe transfer offers using block prices and circulation.
 */
#include "kaminpar-shm/refinement/relay/balanced_moves.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include <tbb/blocked_range.h>
#include <tbb/enumerable_thread_specific.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>

#include "kaminpar-shm/graph/graph.h"
#include "kaminpar-shm/refinement/gains/dense_gain_cache.h"
#include "kaminpar-shm/refinement/relay/block_circulation.h"

#include "kaminpar-common/assert.h"
#include "kaminpar-common/datastructures/fast_reset_array.h"
#include "kaminpar-common/random.h"
#include "kaminpar-common/timer.h"

namespace kaminpar::shm::relay {
namespace {

struct Bid {
  Score gain;
  BlockID to;
  std::uint32_t priority;
};

std::uint64_t mix(std::uint64_t x) {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

template <typename Graph> using Connections = DenseGainCache<Graph, GenericDeltaGainCache, false>;

// Each vertex offers one move. Prices only decide which alternatives to
// explore. The acceptance and balance tests use exact integers.
template <typename Graph>
Bid bid(
    const Graph &graph,
    const PartitionedGraph &p_graph,
    const NodeID u,
    const std::uint64_t salt,
    const double cheapest,
    const std::vector<double> &prices,
    const std::optional<Connections<Graph>> &cache,
    FastResetArray<Score> &scores
) {
  const BlockID from = p_graph.block(u);
  constexpr double margin = 1.125;
  const auto rank = static_cast<std::uint32_t>(mix(salt + u));
  BlockID to = from;
  Score stay = 0, best = 0;
  double value = 0;
  const auto consider = [&](const BlockID b, const Score rating) {
    const double candidate = rating - prices[b];
    if (to == from || candidate > value || (candidate == value && mix(rank + b) < mix(rank + to))) {
      to = b;
      best = rating;
      value = candidate;
    }
  };
  if (cache) {
    stay = cache->conn(u, from);
    if (!graph.is_edge_weighted()) {
      // Even if all external neighbors were in the cheapest block,
      // neither test for making an offer could succeed.
      const Score outside = static_cast<Score>(graph.degree(u)) - stay;
      if (outside == 0 || (outside <= stay && outside - cheapest + margin < stay - prices[from])) {
        return {0, from, 0};
      }
    } else if (!cache->is_border_node(u, from)) {
      return {0, from, 0};
    }
    // Constructing a mask avoids a branch for every empty cache entry.
    // Visit its set bits in the same order as the ordinary cache scan.
    const auto k = p_graph.k();
    if (k <= std::numeric_limits<std::uint64_t>::digits) {
      std::uint64_t mask = 0;
      for (BlockID b = 0; b < k; ++b) {
        mask |= static_cast<std::uint64_t>(cache->conn(u, b) > 0) << b;
      }
      mask &= ~(std::uint64_t{1} << from);
      while (mask) {
        const auto b = static_cast<BlockID>(std::countr_zero(mask));
        mask &= mask - 1;
        consider(b, cache->conn(u, b));
      }
    } else {
      cache->gains(u, from, [&](const BlockID b, const auto rating) { consider(b, rating()); });
    }
  } else {
    graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
      if (u == v || w == 0) {
        return;
      }
      const BlockID b = p_graph.block(v);
      if (b == from) {
        stay += w;
      } else {
        consider(b, scores[b] += w);
      }
    });
    scores.clear();
  }
  // An almost indifferent vertex can make room for a profitable move.
  if (to != from && (best > stay || value + margin >= stay - prices[from])) {
    return {best - stay, to, rank};
  }
  return {0, from, 0};
}

enum class Estimate {
  LOWER_BOUND,
  SHARED,
  RESPONSE
};

template <typename Graph>
Score credit(
    const Graph &graph,
    const PartitionedGraph &p_graph,
    const NodeID u,
    const std::vector<Bid> &bids,
    const std::vector<unsigned char> &chosen,
    const Estimate estimate
) {
  const BlockID a = p_graph.block(u);
  const auto [gain, b, priority] = bids[u];
  Score result = gain;
  graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
    if (v == u) {
      return;
    }
    const auto [other, d, rank] = bids[v];
    const auto c = p_graph.block(v);
    if (c == d) {
      return;
    }
    // Actual joint gain minus both individual gains on this edge.
    const Score delta = static_cast<Score>(w) * ((a == c) + (b == d) - (a == d) - (b == c));
    if (estimate == Estimate::RESPONSE) {
      // Reprice a move against the winners of a conservative auction.
      if (chosen[v]) {
        result += delta;
      }
    } else if (delta < 0 && std::tie(gain, priority, u) < std::tie(other, rank, v)) {
      // Charging every potential conflict to one endpoint gives a
      // lower bound for any subset, even if its partner stays put.
      result += delta;
    } else if (estimate == Estimate::SHARED && delta > 0) {
      result += delta / 2;
    }
  });
  return result;
}

struct Route {
  std::vector<Offer> offers;
  std::size_t link = 0;
};

// One list per directed block pair. All offers have the same weight.
// A signed reservoir arc accounts for the admissible net load change.
void clear_market(
    const PartitionedGraph &p_graph,
    const PartitionContext &p_ctx,
    const std::vector<Bid> &bids,
    std::vector<Route> &routes,
    std::vector<double> &prices,
    std::vector<NodeID> &selected
) {
  const auto k = p_graph.k();
  const auto by_credit = [](const Offer &x, const Offer &y) {
    return x.credit > y.credit;
  };
  tbb::parallel_for(std::size_t{0}, routes.size(), [&](const std::size_t i) {
    auto &list = routes[i].offers;
    std::sort(list.begin(), list.end(), by_credit);
  });
  BlockCirculation flow(k);
  for (const BlockID a : p_graph.blocks()) {
    flow.allow(
        a,
        p_ctx.min_block_weight(a) - p_graph.block_weight(a),
        p_ctx.max_block_weight(a) - p_graph.block_weight(a)
    );
    for (const BlockID b : p_graph.blocks()) {
      auto &route = routes[a * k + b];
      if (!route.offers.empty()) {
        route.link = flow.offer(a, b, route.offers);
      }
    }
  }
  flow.solve();
  for (const BlockID a : p_graph.blocks()) {
    // Smooth marginal block prices so near-equivalent destinations can
    // exchange roles without redirecting every bid in the same round.
    prices[a] += 0.75 * (flow.price(a) - prices[a]);
  }

  // The flow only needs marginal costs. Resolve ties by priority just
  // where the selected prefix cuts through a run of equal credits.
  tbb::parallel_for(std::size_t{0}, routes.size(), [&](const std::size_t i) {
    auto &list = routes[i].offers;
    if (list.empty()) {
      return;
    }
    const auto count = static_cast<std::size_t>(flow.selected(routes[i].link));
    if (count && count < list.size() && list[count - 1].credit == list[count].credit) {
      const auto [first, last] = std::equal_range(list.begin(), list.end(), list[count], by_credit);
      std::nth_element(first, list.begin() + count, last, [&](const Offer &x, const Offer &y) {
        return std::tie(bids[x.node].priority, x.node) > std::tie(bids[y.node].priority, y.node);
      });
    }
  });

  selected.clear();
  for (auto &route : routes) {
    if (!route.offers.empty()) {
      const auto count = flow.selected(route.link);
      for (BlockCirculation::Amount i = 0; i < count; ++i) {
        selected.push_back(route.offers[i].node);
      }
      route.offers.clear();
    }
  }
}

// Telescope the true gain in vertex ID order without writing any labels.
template <typename Graph>
Score joint_gain(
    const Graph &graph,
    const PartitionedGraph &p_graph,
    const std::vector<Bid> &bids,
    const std::vector<unsigned char> &chosen,
    const std::vector<NodeID> &selected
) {
  return tbb::parallel_reduce(
      tbb::blocked_range<std::size_t>(0, selected.size(), 256),
      Score{0},
      [&](const auto &range, Score sum) {
        for (auto i = range.begin(); i != range.end(); ++i) {
          const auto u = selected[i];
          const auto source = p_graph.block(u), target = bids[u].to;
          graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
            if (v == u) {
              return;
            }
            const auto b = v < u && chosen[v] ? bids[v].to : p_graph.block(v);
            sum += b == target ? w : b == source ? -w : 0;
          });
        }
        return sum;
      },
      std::plus<Score>{}
  );
}

// A proposal never mutates the partition. Only the exact gain can
// decide between it and another solution of the same circulation.
struct Batch {
  std::vector<NodeID> nodes;
  std::vector<double> prices;
  Score gain = 0;
};

template <typename Graph>
bool search(
    const Graph &graph,
    PartitionedGraph &p_graph,
    const PartitionContext &p_ctx,
    const std::size_t rounds
) {
  const auto k = p_graph.k();
  // Share the dense gain cache used by FM when its size is comparable
  // to the graph. Use direct neighbor scans outside this budget.
  std::optional<Connections<Graph>> cache;
  constexpr std::size_t max_entries = (std::size_t{2} << 30) / sizeof(EdgeWeight);
  if (graph.n() <= max_entries / k &&
      static_cast<std::size_t>(k) * graph.n() <= 2ull * graph.m() + 8ull * graph.n()) {
    cache.emplace(GainCacheParameters{}, graph.n(), k);
    cache->initialize(graph, p_graph);
  }

  std::vector<Bid> bids(graph.n());
  std::vector<unsigned char> chosen(graph.n());
  std::vector<double> prices(k);
  std::vector<Route> routes(static_cast<std::size_t>(k) * k);
  std::vector<Offer> offers;
  std::vector<std::pair<NodeID, BlockID>> tentative;
  struct Local {
    FastResetArray<Score> scores;
    std::vector<NodeID> nodes;
  };
  tbb::enumerable_thread_specific<Local> locals([&] {
    return Local{FastResetArray<Score>(k), {}};
  });

  const auto mark = [&](const Batch &batch, const unsigned char value) {
    for (const auto u : batch.nodes) {
      chosen[u] = value;
    }
  };
  const auto propose = [&](const Estimate estimate, Batch &out, const Batch *previous) {
    tbb::parallel_for(
        tbb::blocked_range<std::size_t>(0, offers.size(), 256), [&](const auto &range) {
          for (auto i = range.begin(); i != range.end(); ++i) {
            auto &offer = offers[i];
            offer.credit = credit(graph, p_graph, offer.node, bids, chosen, estimate);
          }
        }
    );
    for (const auto offer : offers) {
      const auto from = p_graph.block(offer.node);
      routes[from * k + bids[offer.node].to].offers.push_back(offer);
    }
    out.prices = prices;
    clear_market(p_graph, p_ctx, bids, routes, out.prices, out.nodes);
    if (previous) {
      mark(*previous, 0);
    }
    mark(out, 1);
    out.gain = joint_gain(graph, p_graph, bids, chosen, out.nodes);
    KASSERT(estimate != Estimate::LOWER_BOUND || out.gain >= 0);
  };

  Batch first, second;
  bool improved = false;
  unsigned stalled = 0;
  for (std::size_t round = 0; round < rounds; ++round) {
    const auto [lo, hi] = std::minmax_element(prices.begin(), prices.end());
    const auto salt = mix(static_cast<unsigned>(Random::get_seed()) + round);
    for (auto &local : locals) {
      local.nodes.clear();
    }
    tbb::parallel_for(tbb::blocked_range<NodeID>(0, graph.n(), 512), [&](const auto &range) {
      auto &local = locals.local();
      for (NodeID u = range.begin(); u != range.end(); ++u) {
        const auto from = p_graph.block(u);
        // Lock a profitable batch for one round. A neutral batch may
        // instead need a different orientation of the same conflicts.
        const bool locked = chosen[u] && tentative.empty();
        chosen[u] = 0;
        if (locked || graph.node_weight(u) != 1) {
          bids[u] = {0, from, 0};
          continue;
        }
        bids[u] = bid(graph, p_graph, u, salt, *lo, prices, cache, local.scores);
        if (bids[u].to != from) {
          local.nodes.push_back(u);
        }
      }
    });

    offers.clear();
    for (const auto &local : locals) {
      for (const auto u : local.nodes) {
        offers.push_back({0, u});
      }
    }
    // When load prices differ by more than the two ends of a unit
    // edge can jointly contribute, identify likely winners first.
    // Otherwise let neighboring bidders share a potential saving.
    if (*hi - *lo > 2.0) {
      propose(Estimate::LOWER_BOUND, first, nullptr);
      propose(Estimate::RESPONSE, second, &first);
      if (second.gain > first.gain) {
        std::swap(first, second);
      } else {
        mark(second, 0);
        mark(first, 1);
      }
    } else {
      propose(Estimate::SHARED, first, nullptr);
      if (first.gain <= 0) {
        mark(first, 0);
        propose(Estimate::LOWER_BOUND, first, nullptr);
      }
    }
    prices.swap(first.prices);
    const auto &selected = first.nodes;
    const auto gain = first.gain;
    if (gain < 0 || (gain == 0 && (++stalled == 4 || round + 1 == rounds))) {
      break;
    }
    if (gain > 0) {
      improved = true;
      stalled = 0;
      tentative.clear();
    } else if (!tentative.empty() || selected.empty()) {
      // Roll back before retrying with fresh tie priorities.
      for (const auto &[u, from] : tentative) {
        if (cache) {
          cache->move(u, p_graph.block(u), from);
        }
        p_graph.set_block(u, from);
      }
      tentative.clear();
      mark(first, 0);
      continue;
    }
    if (cache) {
      tbb::parallel_for(
          tbb::blocked_range<std::size_t>(0, selected.size(), 256), [&](const auto &range) {
            for (auto i = range.begin(); i != range.end(); ++i) {
              const auto u = selected[i];
              cache->move(u, p_graph.block(u), bids[u].to);
            }
          }
      );
    }
    for (const NodeID u : selected) {
      if (gain == 0) {
        tentative.emplace_back(u, p_graph.block(u));
      }
      p_graph.set_block(u, bids[u].to);
    }
  }
  // One neutral step is speculative. Keep it only if the following
  // step strictly improves the cut. In particular a failed call is a no-op.
  for (const auto &[u, from] : tentative) {
    p_graph.set_block(u, from);
  }
  return improved;
}

} // namespace

bool improve_by_batches(
    PartitionedGraph &p_graph, const PartitionContext &p_ctx, const std::size_t rounds
) {
  SCOPED_TIMER("Balanced batches");
  return reified(p_graph.graph(), [&](const auto &graph) {
    return search(graph, p_graph, p_ctx, rounds);
  });
}

} // namespace kaminpar::shm::relay
