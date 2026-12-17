/**
 * @file relay_polish_test.cc
 * @brief Oracles for the two optimization problems and end-to-end move checks.
 */
#include <algorithm>
#include <bit>
#include <cstdint>
#include <numeric>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <tbb/task_arena.h>

#include "tests/shm/graph_builder.h"
#include "tests/shm/graph_helpers.h"

#include "kaminpar-shm/component_selection.h"
#include "kaminpar-shm/graph/compressed_graph_builder.h"
#include "kaminpar-shm/metrics.h"
#include "kaminpar-shm/refinement/refiner.h"
#include "kaminpar-shm/refinement/relay/balanced_moves.h"
#include "kaminpar-shm/refinement/relay/block_circulation.h"
#include "kaminpar-shm/refinement/relay/polish.h"
#include "kaminpar-shm/refinement/relay/region_cut.h"
#include "kaminpar-shm/refinement/relay/region_profiles.h"

namespace kaminpar::shm::testing {
namespace {

TEST(RelayRegionTest, FindsBothExtremeOptimizersAndOrdersTheOptionalSites) {
  std::mt19937 rng(193);
  relay::RegionCut cut;
  for (unsigned trial = 0; trial < 500; ++trial) {
    SCOPED_TRACE(trial);
    const unsigned n = 1 + rng() % 9;
    cut.reset(n);
    std::vector<int> reward(n);
    std::vector<std::tuple<unsigned, unsigned, int>> edges;
    for (unsigned u = 0; u < n; ++u) {
      reward[u] = static_cast<int>(rng() % 11) - 5;
      cut.reward(u, reward[u]);
      for (unsigned v = 0; v < u; ++v) {
        if (rng() % 3 != 0) {
          continue;
        }
        const int weight = 1 + rng() % 6;
        cut.join(u, v, weight);
        edges.emplace_back(u, v, weight);
      }
    }
    int best = 0;
    unsigned required = 0, possible = 0;
    std::vector<unsigned> optima;
    for (unsigned mask = 0; mask < 1u << n; ++mask) {
      int value = 0;
      for (unsigned u = 0; u < n; ++u) {
        if ((mask >> u) & 1u) {
          value += reward[u];
        }
      }
      for (const auto &[u, v, w] : edges) {
        if (((mask >> u) ^ (mask >> v)) & 1u) {
          value -= w;
        }
      }
      if (value > best) {
        best = value;
        required = mask;
        possible = 0;
        optima.clear();
      }
      if (value == best) {
        required &= mask;
        possible |= mask;
        optima.push_back(mask);
      }
    }
    ASSERT_EQ(cut.solve(), best);
    const auto groups = cut.groups(true);
    EXPECT_EQ(groups.order, cut.groups(true).order);
    const auto compulsory = groups.ends.empty() ? 0 : groups.ends.back();
    unsigned included = 0;
    std::vector<std::size_t> position(n, n);
    for (std::size_t i = 0; i < groups.order.size(); ++i) {
      const auto u = groups.order[i];
      ASSERT_LT(u, n);
      EXPECT_EQ(position[u], n);
      position[u] = i;
      included |= 1u << u;
      EXPECT_EQ(cut.selected(u), i < compulsory);
    }
    EXPECT_EQ(included, possible);
    for (unsigned u = 0; u < n; ++u) {
      EXPECT_EQ(cut.selected(u), bool((required >> u) & 1u));
      if (cut.selected(u) || position[u] == n) {
        continue;
      }
      for (unsigned v = 0; v < n; ++v) {
        if (cut.selected(v) || position[v] == n) {
          continue;
        }
        bool only_u = false, only_v = false;
        for (const auto mask : optima) {
          const bool a = mask & (1u << u), b = mask & (1u << v);
          only_u |= a && !b;
          only_v |= b && !a;
        }
        // Every optimum containing v requires u, but not conversely.
        if (only_u && !only_v) {
          EXPECT_LT(position[u], position[v]);
        }
      }
    }
  }
}

TEST(RelayRegionTest, PreservesUnorderedLinksAndAllowsRepeatedSolves) {
  relay::RegionCut cut;
  // Writing the last link straight into rows 0 and 1 would overwrite
  // both unread links in the first component.
  for (int repeat = 0; repeat < 2; ++repeat) {
    cut.reset(6);
    cut.reward(0, 3);
    cut.reward(1, -2);
    cut.reward(3, -4);
    cut.reward(5, 6);
    cut.join(4, 5, 5);
    cut.join(3, 4, 2);
    cut.join(0, 1, 4);
    for (int solve = 0; solve < 2; ++solve) {
      // The least optimum consists of {0, 1} and {4, 5}. Site 2 is free.
      EXPECT_EQ(cut.solve(), 5);
      for (unsigned u = 0; u < 6; ++u) {
        EXPECT_EQ(cut.selected(u), u != 2 && u != 3);
      }
      const auto groups = cut.groups(true);
      ASSERT_EQ(groups.order.size(), 5u);
      EXPECT_EQ(groups.order.back(), 2u);
    }
    cut.reset(2);
    cut.reward(0, -1);
    cut.reward(1, 3);
    EXPECT_EQ(cut.solve(), 3);
    EXPECT_FALSE(cut.selected(0));
    EXPECT_TRUE(cut.selected(1));
  }
}

TEST(RelayRegionTest, MatchesDynamicProgrammingAcrossLongNarrowCuts) {
  // A path admits an independent two-state recurrence. Large rewards
  // exercise products of mass and gain in the priced cut.
  using Cost = relay::RegionCut::Cost;
  constexpr unsigned n = 4096;
  constexpr Cost scale = Cost{1} << (sizeof(EdgeWeight) == 4 ? 36 : 86);
  std::mt19937 rng(173);
  relay::RegionCut cut;
  for (unsigned trial = 0; trial < 8; ++trial) {
    SCOPED_TRACE(trial);
    cut.reset(n);
    Cost out = 0, in = 0;
    for (unsigned u = 0; u < n; ++u) {
      const Cost reward = (static_cast<int>(rng() % 3) - 1) * scale;
      const Cost weight = (2 + rng() % 17) * scale;
      cut.reward(u, reward);
      if (u) {
        cut.join(u - 1, u, weight);
      }
      const Cost next = std::max(out, in - weight);
      in = reward + std::max(in, out - weight);
      out = next;
    }
    EXPECT_EQ(cut.solve(), std::max(out, in));
  }
}

TEST(RelayCirculationTest, SelectsTheBestBalancedSubsetIncludingTies) {
  std::mt19937 rng(491);
  for (unsigned trial = 0; trial < 400; ++trial) {
    SCOPED_TRACE(trial);
    const BlockID k = 2 + rng() % 5;
    const unsigned n = 1 + rng() % 11;
    std::vector<int> lower(k), upper(k);
    std::vector<std::vector<relay::Offer>> lists(k * k);
    std::vector<BlockID> from(n), to(n);
    std::vector<relay::Score> credit(n);
    relay::BlockCirculation flow(k);
    for (BlockID a = 0; a < k; ++a) {
      lower[a] = -static_cast<int>(rng() % 3);
      upper[a] = rng() % 3;
      flow.allow(a, lower[a], upper[a]);
    }
    for (unsigned i = 0; i < n; ++i) {
      from[i] = rng() % k;
      to[i] = (from[i] + 1 + rng() % (k - 1)) % k;
      credit[i] = static_cast<int>(rng() % 7) - 3;
      lists[from[i] * k + to[i]].push_back({credit[i], i});
    }
    std::vector<std::size_t> ids(lists.size());
    for (BlockID i = 0; i < lists.size(); ++i) {
      auto &list = lists[i];
      if (list.empty()) {
        continue;
      }
      std::sort(list.begin(), list.end(), [](auto l, auto r) { return l.credit > r.credit; });
      ids[i] = flow.offer(i / k, i % k, list);
    }
    flow.solve();
    unsigned chosen = 0;
    for (std::size_t i = 0; i < lists.size(); ++i) {
      if (lists[i].empty()) {
        continue;
      }
      const auto count = flow.selected(ids[i]);
      ASSERT_GE(count, 0);
      ASSERT_LE(count, static_cast<std::int64_t>(lists[i].size()));
      for (std::int64_t j = 0; j < count; ++j) {
        chosen |= 1u << lists[i][j].node;
      }
    }
    std::pair<relay::Score, int> best{}, actual{};
    for (unsigned mask = 0; mask < (1u << n); ++mask) {
      std::vector<int> load(k);
      relay::Score value = 0;
      for (unsigned i = 0; i < n; ++i) {
        if ((mask >> i) & 1u) {
          --load[from[i]];
          ++load[to[i]];
          value += credit[i];
        }
      }
      bool feasible = true;
      for (BlockID a = 0; a < k; ++a) {
        feasible &= lower[a] <= load[a] && load[a] <= upper[a];
      }
      if (mask == chosen) {
        ASSERT_TRUE(feasible);
        actual = {value, std::popcount(mask)};
      }
      if (feasible) {
        best = std::max(best, std::pair{value, std::popcount(mask)});
      }
    }
    EXPECT_EQ(actual, best);
  }
}

TEST(RelayPolishTest, MovesAnEntireRegionBeyondTheCompactLengthLimit) {
  // A path touches the other block at its two ends. Moving a proper
  // nonempty prefix gains one edge but cuts an edge of weight two.
  constexpr NodeID n = 1024, length = 170;
  GraphBuilder builder;
  std::vector<BlockID> labels(n);
  for (NodeID u = 0; u < n; ++u) {
    builder.new_node();
    if (u < length) {
      builder.new_edge(u == 0 ? length : u - 1, u == 0 ? 1 : 2);
      builder.new_edge(u == length - 1 ? length + 1 : u + 1, u == length - 1 ? 1 : 2);
    } else if (u == length || u == length + 1) {
      labels[u] = 1;
      builder.new_edge(u == length ? 0 : length - 1, 1);
      builder.new_edge(u == length ? length + 1 : length, 10);
    }
  }
  const Graph graph = builder.build();
  auto ctx = create_default_context();
  ctx.refinement.algorithms = {RefinementAlgorithm::RELAY};
  ctx.partition.setup(graph, std::vector<BlockWeight>{n - 2, length + 2});
  ctx.partition.setup_min_block_weights({1, 2});
  auto pg = make_p_graph(graph, 2, labels);
  const auto run = [&] {
    auto refiner = selection::create_refiner(ctx);
    refiner->initialize(graph);
    return refiner->refine(pg, ctx.partition);
  };
  ASSERT_FALSE(ctx.refinement.relay.polish);
  EXPECT_FALSE(run());
  EXPECT_EQ(metrics::edge_cut_seq(pg), 2);
  ctx.refinement.relay.polish = true;
  EXPECT_TRUE(run());
  EXPECT_EQ(metrics::edge_cut_seq(pg), 0);
  EXPECT_EQ(pg.block_weight(1), length + 2);
  EXPECT_FALSE(run());
}

TEST(RelayPolishTest, CompetingDestinationsCanExploreTheSameJunction) {
  // The two middle sites prefer different recipients. Neither can
  // cross the interface alone without cutting their weight-ten link.
  // Both regions can offer the pair, but only one can spend it.
  const Graph graph = make_graph(
      {0, 3, 5, 6, 8, 9, 11, 12},
      {1, 2, 3, 0, 5, 0, 0, 4, 3, 1, 6, 5},
      {},
      {10, 1, 4, 10, 3, 1, 4, 20, 20, 3, 20, 20}
  );
  const auto compressed = compress(graph.csr_graph());
  PartitionContext ctx;
  ctx.setup(graph, std::vector<BlockWeight>{3, 4, 4});
  ctx.setup_min_block_weights({1, 2, 2});
  for (const Graph *g : {&graph, &compressed}) {
    auto pg = make_p_graph(*g, 3, {0, 0, 0, 1, 1, 2, 2});
    EXPECT_EQ(metrics::edge_cut_seq(pg), 7);
    EXPECT_TRUE(relay::improve_by_regions(pg, ctx, {.radius = 2, .rounds = 1}));
    EXPECT_EQ(metrics::edge_cut_seq(pg), 4);
    EXPECT_EQ(pg.block(0), 1u);
    EXPECT_EQ(pg.block(1), 1u);
    EXPECT_EQ(pg.block_weight(0), 1);
    EXPECT_EQ(pg.block_weight(1), 4);
    EXPECT_EQ(pg.block_weight(2), 2);
  }
}

TEST(RelayPolishTest, CannotCollectTheSameEdgeTwiceOrLeaveATieBehind) {
  // The anchors 4 and 5 give 0 and 3 priority over the opposite
  // endpoints. One exchange can join both pairs for any tie seed.
  const Graph graph =
      make_graph({0, 1, 3, 5, 6, 7, 8}, {1, 0, 4, 3, 5, 2, 1, 2}, {}, {2, 2, 1, 2, 1, 2, 1, 1});
  PartitionContext ctx;
  ctx.setup(graph, 2, 0.0);
  ctx.setup_min_block_weights({3, 3});
  auto pg = make_p_graph(graph, 2, {0, 1, 0, 1, 1, 0});
  EXPECT_TRUE(relay::improve_by_batches(pg, ctx, 12));
  EXPECT_EQ(metrics::edge_cut_seq(pg), 0);
  EXPECT_EQ(pg.block_weight(0), 3);
  EXPECT_EQ(pg.block_weight(1), 3);
  const Graph pair = make_graph({0, 1, 2}, {1, 0});
  ctx.setup(pair, 2, 0.0);
  ctx.setup_min_block_weights({1, 1});
  auto stuck = make_p_graph(pair, 2, {0, 1});
  EXPECT_FALSE(relay::improve_by_batches(stuck, ctx, 12));
  EXPECT_EQ(stuck.block(0), 0u);
  EXPECT_EQ(stuck.block(1), 1u);
}

TEST(RelayPolishTest, ReproducesBalancedBatchesAcrossThreadsAndRepresentations) {
  constexpr NodeID n = 4096;
  GraphBuilder builder;
  for (NodeID u = 0; u < n; ++u) {
    builder.new_node();
    for (const NodeID step : {NodeID{1}, NodeID{17}, n - 17, n - 1}) {
      const NodeID v = (u + step) % n;
      builder.new_edge(v, 1 + (u + v) % 7);
    }
  }
  const auto graph = builder.build();
  const auto compressed = compress(graph.csr_graph());
  // Exercise both the dense cache and the direct adjacency scans.
  for (const BlockID k : {8u, 32u}) {
    PartitionContext ctx;
    ctx.setup(graph, k, 0.0);
    ctx.setup_min_block_weights(std::vector<BlockWeight>(k, n / k));
    std::vector<BlockID> labels(n), reference;
    for (NodeID u = 0; u < n; ++u) {
      labels[u] = u % k;
    }
    for (const auto *g : {&graph, &compressed}) {
      for (const int threads : {1, 4}) {
        auto pg = make_p_graph(*g, k, labels);
        const auto before = metrics::edge_cut_seq(pg);
        tbb::task_arena arena(threads);
        EXPECT_TRUE(arena.execute([&] { return relay::improve_by_batches(pg, ctx, 10); }));
        EXPECT_LT(metrics::edge_cut_seq(pg), before);
        std::vector<BlockID> result(pg.raw_partition().begin(), pg.raw_partition().end());
        if (reference.empty()) {
          reference = result;
        }
        EXPECT_EQ(result, reference);
        for (const auto b : pg.blocks()) {
          EXPECT_EQ(std::count(result.begin(), result.end(), b), n / k);
          EXPECT_EQ(pg.block_weight(b), static_cast<BlockWeight>(n / k));
        }
      }
    }
  }
}

TEST(RelayPolishTest, OffersMovesToTheHighestBlockAtAndBeyondTheMaskWidth) {
  // One misplaced vertex per clique. All k offers must move together.
  // Degree 31 makes the dense cache available on both sides of k = 64.
  constexpr NodeID width = 32;
  for (const BlockID k : {64u, 65u}) {
    for (const EdgeWeight weight : {1, 2}) {
      GraphBuilder builder;
      std::vector<BlockID> labels;
      for (BlockID b = 0; b < k; ++b) {
        for (NodeID i = 0; i < width; ++i) {
          builder.new_node();
          labels.push_back(i == 0 ? (b + 1) % k : b);
          for (NodeID j = 0; j < width; ++j) {
            if (j != i) {
              builder.new_edge(b * width + j, weight);
            }
          }
        }
      }
      const auto graph = builder.build();
      PartitionContext ctx;
      ctx.setup(graph, k, 0.0);
      ctx.setup_min_block_weights(std::vector<BlockWeight>(k, width));
      auto pg = make_p_graph(graph, k, labels);
      EXPECT_TRUE(relay::improve_by_batches(pg, ctx, 1));
      EXPECT_EQ(metrics::edge_cut_seq(pg), 0);
      for (NodeID u = 0; u < graph.n(); ++u) {
        EXPECT_EQ(pg.block(u), u / width);
      }
    }
  }
}

TEST(RelayPolishTest, PreservesEveryLoadAndRollsBackNeutralSteps) {
  std::mt19937 rng(50);
  for (unsigned trial = 0; trial < 120; ++trial) {
    SCOPED_TRACE(trial);
    const BlockID k = 2 + rng() % 7;
    const NodeID n = 30 + rng() % 80;
    std::vector<BlockID> labels(n);
    std::vector<BlockWeight> loads(k);
    GraphBuilder builder;
    for (NodeID u = 0; u < n; ++u) {
      const NodeWeight mass = trial % 2 == 0 ? 1 : 1 + rng() % 13;
      labels[u] = u < k ? u : rng() % k;
      loads[labels[u]] += mass;
      builder.new_node(mass);
      for (NodeID v = 0; v < n; ++v) {
        const auto d = std::max(u, v) - std::min(u, v);
        if (d == 1 || d == n - 1 || d == 5 || d == n - 5) {
          builder.new_edge(v, 1 + (u * v + trial) % 9);
        }
      }
    }
    const auto graph = builder.build();
    const auto compressed = compress(graph.csr_graph());
    PartitionContext ctx;
    auto lo = loads, hi = loads;
    if (trial % 3 != 0) {
      for (BlockID b = 0; b < k; ++b) {
        hi[b] += rng() % 7;
        lo[b] -= rng() % std::min<BlockWeight>(loads[b], 7);
      }
    }
    ctx.setup(graph, hi);
    ctx.setup_min_block_weights(lo);
    for (const Graph *g : {&graph, &compressed}) {
      auto pg = make_p_graph(*g, k, labels);
      for (const int method : {0, 1, 2}) {
        const std::vector<BlockID> old(pg.raw_partition().begin(), pg.raw_partition().end());
        const auto before = metrics::edge_cut_seq(pg);
        const bool changed =
            method == 0
                ? relay::polish(pg, ctx)
                : relay::improve_by_regions(
                      pg,
                      ctx,
                      {.radius = 2, .rounds = 2, .release_denominator = method == 1 ? 0u : 4u}
                  );
        const auto after = metrics::edge_cut_seq(pg);
        EXPECT_LE(after, before);
        EXPECT_EQ(changed, after < before);
        std::fill(loads.begin(), loads.end(), 0);
        for (NodeID u = 0; u < n; ++u) {
          ASSERT_LT(pg.block(u), k);
          if (!changed) {
            EXPECT_EQ(pg.block(u), old[u]);
          }
          loads[pg.block(u)] += pg.node_weight(u);
        }
        for (BlockID b = 0; b < k; ++b) {
          EXPECT_EQ(pg.block_weight(b), loads[b]);
          EXPECT_LE(lo[b], loads[b]);
          EXPECT_LE(loads[b], hi[b]);
        }
      }
    }
  }
}

} // namespace
} // namespace kaminpar::shm::testing
