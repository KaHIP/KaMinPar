/**
 * @file relay_refiner_test.cc
 * @brief Compares coupled prefix selection with exhaustive weighted cuts.
 */
#include <algorithm>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include <tbb/task_arena.h>

#include "tests/shm/graph_builder.h"
#include "tests/shm/graph_helpers.h"

#include "kaminpar-shm/component_selection.h"
#include "kaminpar-shm/graph/compressed_graph_builder.h"
#include "kaminpar-shm/metrics.h"
#include "kaminpar-shm/refinement/refiner.h"
#include "kaminpar-shm/refinement/relay/prefix_matcher.h"
#include "kaminpar-shm/refinement/relay/transfer_chain.h"

namespace kaminpar::shm::testing {
namespace {

TEST(RelayRefinerTest, RelayPlusLimitsFlowAndPolishesTheFinestPartition) {
  EXPECT_TRUE(get_preset_names().contains("relay-plus"));
  const auto ctx = create_context_by_preset_name("relay-plus");
  auto expected = create_strong_context().refinement.algorithms;
  EXPECT_EQ(std::count(expected.begin(), expected.end(), RefinementAlgorithm::RELAY), 0);
  expected.push_back(RefinementAlgorithm::RELAY);
  EXPECT_EQ(ctx.refinement.algorithms, expected);
  EXPECT_EQ(ctx.refinement.twoway_flow.construction.border_region_scaling_factor, 4);
  EXPECT_EQ(ctx.refinement.twoway_flow.max_num_rounds, 2u);
  EXPECT_EQ(ctx.refinement.relay.num_seed_nodes, 32u);
  EXPECT_EQ(ctx.refinement.relay.max_prefix_length, 128u);
  EXPECT_EQ(ctx.refinement.relay.max_scattered_candidates, 2048u);
  EXPECT_FALSE(ctx.refinement.relay.final_only);
  EXPECT_TRUE(ctx.refinement.relay.polish);
  EXPECT_FALSE(create_default_context().refinement.includes_algorithm(RefinementAlgorithm::RELAY));
}

TEST(RelayPrefixTest, DoesNotCountTheSameCutEdgeTwiceWhenSwapping) {
  const Graph graph = make_graph({0, 1, 2}, {1, 0});
  PartitionContext ctx;
  ctx.setup(graph, 2, 0.0);
  ctx.setup_min_block_weights({1, 1});
  const auto pg = make_p_graph(graph, 2, {0, 1});
  relay::PrefixMatcher matcher;
  const std::vector<NodeID> first{0}, second{1};
  const auto move = matcher.best_move(pg, ctx, 0, 1, 0, first, second);
  EXPECT_EQ(move.gain, 0);
  EXPECT_EQ(move.first, 0u);
  EXPECT_EQ(move.second, 0u);
}

TEST(RelayPrefixTest, StopsAtTheFirstStaleVertex) {
  const Graph graph = make_graph({0, 1, 2, 3, 4}, {1, 0, 3, 2});
  PartitionContext ctx;
  ctx.setup(graph, 2, 1.0);
  const auto pg = make_p_graph(graph, 2, {0, 1, 0, 1});
  relay::PrefixMatcher matcher;
  const std::vector<NodeID> first{0, 1, 2};
  const auto move = matcher.best_move(pg, ctx, 0, 1, 0, first, {});
  EXPECT_EQ(move.first, 1u);
  EXPECT_EQ(move.gain, 1);
}

TEST(RelayPrefixTest, MatchesEveryFeasiblePairOfWeightedPrefixes) {
  std::mt19937 rng(4815);
  relay::PrefixMatcher matcher;
  for (int trial = 0; trial < 300; ++trial) {
    SCOPED_TRACE(trial);
    const NodeID n = 4 + rng() % 24;
    std::vector<BlockID> labels(n);
    std::vector<BlockWeight> loads(3);
    std::vector<NodeID> first, second;
    GraphBuilder builder;
    std::vector<std::vector<EdgeWeight>> edges(n, std::vector<EdgeWeight>(n));
    for (NodeID u = 0; u < n; ++u) {
      labels[u] = u < 3 ? u : rng() % 3;
      if (labels[u] == 0) {
        first.push_back(u);
      } else if (labels[u] == 1) {
        second.push_back(u);
      }
      const NodeWeight weight = 1 + rng() % 7;
      builder.new_node(weight);
      loads[labels[u]] += weight;
      for (NodeID v = u + 1; v < n; ++v) {
        if (rng() % 3 == 0) {
          edges[u][v] = edges[v][u] = 1 + rng() % 29;
        }
      }
      for (NodeID v = 0; v < n; ++v) {
        if (edges[u][v] > 0) {
          builder.new_edge(v, edges[u][v]);
        }
      }
    }
    const Graph graph = builder.build();
    std::shuffle(first.begin(), first.end(), rng);
    std::shuffle(second.begin(), second.end(), rng);
    const auto pg = make_p_graph(graph, 3, labels);
    auto max = loads, min = loads;
    for (BlockID b = 0; b < 3; ++b) {
      max[b] += rng() % 9;
      min[b] -= rng() % loads[b];
    }
    PartitionContext ctx;
    ctx.setup(graph, max);
    ctx.setup_min_block_weights(min);
    const auto initial = metrics::edge_cut_seq(pg);
    for (const BlockID target : {0u, 2u}) {
      const auto move = matcher.best_move(pg, ctx, 0, 1, target, first, second);
      relay::Score best = 0;
      bool found = false;
      for (std::size_t i = 0; i <= first.size(); ++i) {
        for (std::size_t j = 0; j <= second.size(); ++j) {
          auto next = labels;
          for (std::size_t t = 0; t < i; ++t) {
            next[first[t]] = 1;
          }
          for (std::size_t t = 0; t < j; ++t) {
            next[second[t]] = target;
          }
          std::vector<BlockWeight> weights(3);
          for (NodeID u = 0; u < n; ++u) {
            weights[next[u]] += pg.node_weight(u);
          }
          bool feasible = true;
          for (BlockID b = 0; b < 3; ++b) {
            feasible &= min[b] <= weights[b] && weights[b] <= max[b];
          }
          if (feasible) {
            const relay::Score gain = initial - metrics::edge_cut_seq(graph.csr_graph(), next);
            best = std::max(best, gain);
            found |= i == move.first && j == move.second && gain == move.gain;
          }
        }
      }
      ASSERT_TRUE(found);
      ASSERT_EQ(move.gain, best);
    }
  }
}

Graph make_relay_graph() {
  // 0 wants to join 3, but block 1 is full. 2 can make room by moving
  // to block 2, at a loss of two. Both moves are individually infeasible.
  return make_graph(
      {0, 2, 3, 5, 7, 9, 10},
      {1, 3, 0, 3, 4, 0, 2, 2, 5, 4},
      {1, 2, 1, 2, 1, 2},
      {2, 10, 2, 3, 1, 10, 3, 1, 5, 5}
  );
}

TEST(RelayRefinerTest, PaysForACostlySecondTransferAndPreservesBothBounds) {
  const Graph csr = make_relay_graph();
  const Graph compressed = compress(csr.csr_graph());
  auto ctx = create_default_context();
  ctx.refinement.algorithms = {RefinementAlgorithm::RELAY};
  ctx.partition.setup(csr, {3, 3, 4});
  ctx.partition.setup_min_block_weights({2, 3, 3});
  auto refiner = selection::create_refiner(ctx);
  for (const Graph *graph : {&csr, &compressed}) {
    auto pg = make_p_graph(*graph, 3, {0, 0, 1, 1, 2, 2});
    const auto before = metrics::edge_cut_seq(pg);
    refiner->initialize(*graph);
    EXPECT_TRUE(refiner->refine(pg, ctx.partition));
    EXPECT_EQ(before - metrics::edge_cut_seq(pg), 6);
    EXPECT_EQ(pg.block(0), 1u);
    EXPECT_EQ(pg.block(2), 2u);
    EXPECT_EQ(pg.block_weight(0), 2);
    EXPECT_EQ(pg.block_weight(1), 3);
    EXPECT_EQ(pg.block_weight(2), 4);
    EXPECT_FALSE(refiner->refine(pg, ctx.partition));
  }
}

TEST(RelayRefinerTest, TwoSeparatedLossesMakeRoomForOneHeavyVertex) {
  // The receiving block {2,3,4} has both bounds set to five. Vertex 0
  // weighs two and gains ten. Its move requires both unit-weight leaves
  // to move to block 2, at a loss of three each. They do not touch.
  const Graph csr = make_graph(
      {0, 2, 3, 5, 8, 10, 12},
      {1, 3, 0, 3, 5, 0, 2, 4, 3, 5, 2, 4},
      {2, 3, 1, 3, 1, 3},
      {2, 12, 2, 4, 1, 12, 4, 4, 4, 1, 1, 1}
  );
  const Graph compressed = compress(csr.csr_graph());
  for (const Graph *graph : {&csr, &compressed}) {
    auto ctx = create_default_context();
    ctx.refinement.algorithms = {RefinementAlgorithm::RELAY};
    ctx.partition.setup(*graph, {5, 5, 5});
    ctx.partition.setup_min_block_weights({3, 5, 3});
    auto pg = make_p_graph(*graph, 3, {0, 0, 1, 1, 1, 2});
    const auto before = metrics::edge_cut_seq(pg);

    ctx.refinement.relay.max_scattered_candidates = 0;
    auto connected = selection::create_refiner(ctx);
    connected->initialize(*graph);
    EXPECT_FALSE(connected->refine(pg, ctx.partition));
    EXPECT_EQ(metrics::edge_cut_seq(pg), before);

    ctx.refinement.relay.max_scattered_candidates = 3;
    auto both = selection::create_refiner(ctx);
    both->initialize(*graph);
    ASSERT_TRUE(both->refine(pg, ctx.partition));
    EXPECT_EQ(before - metrics::edge_cut_seq(pg), 4);
    EXPECT_EQ(pg.block(0), 1u);
    EXPECT_EQ(pg.block(2), 2u);
    EXPECT_EQ(pg.block(4), 2u);
    EXPECT_EQ(pg.block_weight(0), 3);
    EXPECT_EQ(pg.block_weight(1), 5);
    EXPECT_EQ(pg.block_weight(2), 5);
  }
}

Graph make_chain_graph() {
  // Each even vertex can move to the next block. Gains around the ring
  // are +10, -2, -3, -2. Odd vertices are twice as heavy.
  return make_graph(
      {0, 2, 4, 6, 8, 10, 12, 14, 16},
      {1, 3, 0, 6, 3, 5, 0, 2, 5, 7, 2, 4, 1, 7, 4, 6},
      {1, 2, 1, 2, 1, 2, 1, 2},
      {2, 12, 2, 2, 4, 2, 12, 4, 5, 2, 2, 5, 2, 4, 2, 4}
  );
}

TEST(RelayRefinerTest, ForwardsTheDeficitTwiceOrClosesAnExactlyBalancedCycle) {
  const Graph csr = make_chain_graph();
  const Graph compressed = compress(csr.csr_graph());
  for (const Graph *graph : {&csr, &compressed}) {
    for (const bool cycle : {false, true}) {
      auto ctx = create_default_context();
      ctx.refinement.algorithms = {RefinementAlgorithm::RELAY};
      ctx.partition.setup(*graph, {3, 3, 3, cycle ? 3 : 4});
      ctx.partition.setup_min_block_weights({cycle ? 3 : 2, 3, 3, 3});
      auto pg = make_p_graph(*graph, 4, {0, 0, 1, 1, 2, 2, 3, 3});
      const auto before = metrics::edge_cut_seq(pg);
      ctx.refinement.relay.max_hops = cycle ? 3 : 2;
      auto short_search = selection::create_refiner(ctx);
      short_search->initialize(*graph);
      ASSERT_FALSE(short_search->refine(pg, ctx.partition));
      ASSERT_EQ(metrics::edge_cut_seq(pg), before);
      ++ctx.refinement.relay.max_hops;
      auto search = selection::create_refiner(ctx);
      search->initialize(*graph);
      ASSERT_TRUE(search->refine(pg, ctx.partition));
      EXPECT_EQ(before - metrics::edge_cut_seq(pg), cycle ? 3 : 5);
      for (BlockID b = 0; b < 4; ++b) {
        EXPECT_EQ(pg.block(2 * b), b == 3 && !cycle ? 3u : (b + 1) % 4);
        EXPECT_EQ(pg.block(2 * b + 1), b);
        EXPECT_EQ(pg.block_weight(b), ctx.partition.max_block_weight(b) - (b == 0 && !cycle));
      }
    }
  }
}

TEST(RelayRefinerTest, RejectsAnOptimisticChainIfItsTransfersTouch) {
  // Edge {0,2} stays cut when both endpoints move. It contributes nine
  // to the first independent profile, enough to flip the sign.
  const Graph graph = make_graph(
      {0, 3, 4, 7, 9, 11, 13, 14, 16},
      {1, 2, 3, 0, 0, 3, 5, 0, 2, 5, 7, 2, 4, 7, 4, 6},
      {1, 2, 1, 2, 1, 2, 1, 2},
      {2, 9, 1, 2, 9, 3, 1, 1, 3, 4, 2, 1, 4, 4, 2, 4}
  );
  PartitionContext ctx;
  ctx.setup(graph, {3, 3, 3, 4});
  ctx.setup_min_block_weights({2, 3, 3, 3});
  const std::vector<BlockID> labels{0, 0, 1, 1, 2, 2, 3, 3};
  auto pg = make_p_graph(graph, 4, labels);
  const std::vector<relay::Front> fronts{
      {0, 1, {0}, {{1, 8}}}, {1, 2, {2}, {{1, -2}}}, {2, 3, {4}, {{1, -2}}}
  };
  const std::vector<std::size_t> offset{0, 1, 2, 3, 3};
  std::vector<NodeID> changed;
  relay::extend_transfers(pg, ctx, fronts, offset, 3, changed);
  EXPECT_TRUE(changed.empty());
  for (NodeID u = 0; u < labels.size(); ++u) {
    EXPECT_EQ(pg.block(u), labels[u]);
  }
}

TEST(RelayRefinerTest, SkipsInfeasibleStartsAndDisabledSearches) {
  const Graph graph = make_relay_graph();
  auto ctx = create_default_context();
  ctx.refinement.algorithms = {RefinementAlgorithm::RELAY};
  auto pg = make_p_graph(graph, 3, {0, 0, 1, 1, 2, 2});
  const auto cut = metrics::edge_cut_seq(pg);
  const auto check = [&] {
    auto refiner = selection::create_refiner(ctx);
    refiner->initialize(graph);
    EXPECT_FALSE(refiner->refine(pg, ctx.partition));
    EXPECT_EQ(metrics::edge_cut_seq(pg), cut);
  };
  ctx.partition.setup(graph, {2, 3, 4});
  check();
  ctx.partition.setup(graph, {3, 3, 4});
  ctx.partition.setup_min_block_weights({2, 3, 4});
  check();
  ctx.partition.setup_min_block_weights({2, 3, 3});
  ctx.refinement.relay.num_rounds = 0;
  check();
  ctx.refinement.relay.num_rounds = 1;
  ctx.refinement.relay.num_seed_nodes = 0;
  check();
  ctx.refinement.relay.num_seed_nodes = 1;
  ctx.refinement.relay.max_prefix_length = 0;
  check();
}

TEST(RelayRefinerTest, RepeatedWeightedMovesPreserveNonuniformBoundsAndStoredLoads) {
  std::mt19937 rng(12345);
  for (int trial = 0; trial < 64; ++trial) {
    SCOPED_TRACE(trial);
    const BlockID k = 2 + rng() % 9;
    const NodeID n = 30 + rng() % 100;
    std::vector<BlockID> labels(n);
    std::vector<BlockWeight> loads(k);
    GraphBuilder builder;
    for (NodeID u = 0; u < n; ++u) {
      labels[u] = u < k ? u : rng() % k;
      const NodeWeight weight = 1 + rng() % 8;
      loads[labels[u]] += weight;
      builder.new_node(weight);
      for (NodeID v = 0; v < n; ++v) {
        const auto diff = std::max(u, v) - std::min(u, v);
        if (diff == 1 || diff == n - 1 || diff == 7 || diff == n - 7) {
          builder.new_edge(v, 1 + (u * v + trial) % 17);
        }
      }
    }
    const Graph graph = builder.build();
    auto pg = make_p_graph(graph, k, labels);
    auto upper = loads, lower = loads;
    for (BlockID b = 0; b < k; ++b) {
      upper[b] += rng() % 8;
      lower[b] -= rng() % std::min<BlockWeight>(loads[b], 8);
    }
    auto ctx = create_default_context();
    ctx.refinement.algorithms = {RefinementAlgorithm::RELAY};
    ctx.partition.setup(graph, upper);
    ctx.partition.setup_min_block_weights(lower);
    auto refiner = selection::create_refiner(ctx);
    for (int repeat = 0; repeat < 2; ++repeat) {
      const auto before = metrics::edge_cut_seq(pg);
      refiner->initialize(graph);
      const bool moved = refiner->refine(pg, ctx.partition);
      const auto after = metrics::edge_cut_seq(pg);
      ASSERT_LE(after, before);
      EXPECT_EQ(moved, before > after);
      std::fill(loads.begin(), loads.end(), 0);
      for (NodeID u = 0; u < n; ++u) {
        ASSERT_LT(pg.block(u), k);
        loads[pg.block(u)] += pg.node_weight(u);
      }
      for (BlockID b = 0; b < k; ++b) {
        EXPECT_EQ(pg.block_weight(b), loads[b]);
        EXPECT_LE(lower[b], loads[b]);
        EXPECT_LE(loads[b], upper[b]);
      }
    }
  }
}

TEST(RelayRefinerTest, ReusesBoundarySampleIndependentlyOfWorkerCount) {
  constexpr NodeID n = 7 * 2048;
  constexpr BlockID k = 4;
  std::vector<BlockID> labels(n);
  GraphBuilder builder;
  for (NodeID u = 0; u < n; ++u) {
    builder.new_node();
    builder.new_edge((u + n - 1) % n);
    builder.new_edge((u + 1) % n);
    labels[u] = (u / 7) % k;
  }
  const Graph graph = builder.build();
  auto ctx = create_default_context();
  ctx.partition.setup(graph, k, 0.03);
  ctx.refinement.algorithms = {RefinementAlgorithm::RELAY};
  ctx.refinement.relay.num_seed_nodes = 8;
  const auto run = [&](const int threads) {
    tbb::task_arena arena(threads);
    return arena.execute([&] {
      auto pg = make_p_graph(graph, k, labels);
      auto refiner = selection::create_refiner(ctx);
      refiner->initialize(graph);
      const auto before = metrics::edge_cut_seq(pg);
      EXPECT_TRUE(refiner->refine(pg, ctx.partition));
      EXPECT_LT(metrics::edge_cut_seq(pg), before);
      return std::vector<BlockID>(pg.raw_partition().begin(), pg.raw_partition().end());
    });
  };
  EXPECT_EQ(run(1), run(4));
}

TEST(RelayRefinerTest, RespectsLevelAndCommunityRestrictions) {
  Graph graph = make_relay_graph();
  auto ctx = create_default_context();
  ctx.refinement.algorithms = {RefinementAlgorithm::RELAY};
  ctx.refinement.relay.final_only = true;
  ctx.partition.setup(graph, {3, 3, 4});
  ctx.partition.setup_min_block_weights({2, 3, 3});
  auto refiner = selection::create_refiner(ctx);
  auto pg = make_p_graph(graph, 3, {0, 0, 1, 1, 2, 2});
  graph.set_level(1);
  refiner->initialize(graph);
  EXPECT_FALSE(refiner->refine(pg, ctx.partition));
  graph.set_level(0);
  const std::vector<NodeID> communities{0, 0, 1, 1, 2, 2};
  refiner->set_communities(communities);
  refiner->initialize(graph);
  EXPECT_FALSE(refiner->refine(pg, ctx.partition));
  refiner->set_communities({});
  refiner->initialize(graph);
  EXPECT_TRUE(refiner->refine(pg, ctx.partition));
}

} // namespace
} // namespace kaminpar::shm::testing
