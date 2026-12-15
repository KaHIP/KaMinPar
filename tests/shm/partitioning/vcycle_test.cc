#include <gtest/gtest.h>
#include <tbb/task_arena.h>

#include "tests/shm/graph_factories.h"

#include "kaminpar-shm/component_selection.h"
#include "kaminpar-shm/partitioning/deep/vcycle_deep_multilevel.h"
#include "kaminpar-shm/partitioning/partitioner.h"

namespace kaminpar::shm::testing {

TEST(VcycleTest, AggregatesCapacitiesAlongTheSamePartialTreeAsExtension) {
  const Graph graph = make_path_graph(32);
  PartitionContext partition;
  partition.setup(graph, {1, 2, 3, 4, 5, 6, 7, 8});
  const auto steps = compute_vcycle_block_weights(partition, std::array<BlockID, 2>{6, 6});
  ASSERT_EQ(steps.size(), 3u);
  EXPECT_EQ(steps[0].max, (std::vector<BlockWeight>{1, 2, 7, 5, 6, 15}));
  EXPECT_EQ(steps[1].max, steps[0].max);
  EXPECT_EQ(steps[2].max, (std::vector<BlockWeight>{1, 2, 3, 4, 5, 6, 7, 8}));
}

TEST(VcycleTest, AggregatesMinimumWeightsAtEveryScheduledStep) {
  const Graph graph = make_path_graph(32);
  PartitionContext partition;
  partition.setup(graph, 4, 0.1);
  const std::array<BlockID, 2> schedule{2, 3};
  for (const auto &step : compute_vcycle_block_weights(partition, schedule)) {
    EXPECT_TRUE(step.min.empty());
  }

  partition.setup_min_block_weights({2, 3, 5, 7});
  const auto steps = compute_vcycle_block_weights(partition, schedule);
  EXPECT_EQ(steps[0].min, (std::vector<BlockWeight>{5, 12}));
  EXPECT_EQ(steps[1].min, (std::vector<BlockWeight>{2, 3, 12}));
  EXPECT_EQ(steps[2].min, (std::vector<BlockWeight>{2, 3, 5, 7}));
}

#ifdef KAMINPAR_64BIT_WEIGHTS
TEST(VcycleTest, AggregatedLimitsCanExceedIntMax) {
  const Graph graph = make_path_graph(32);
  PartitionContext partition;
  partition.setup(graph, {2'000'000'000, 2'000'000'000, 1, 1});
  const auto steps = compute_vcycle_block_weights(partition, std::array<BlockID, 1>{2});
  EXPECT_EQ(steps.front().max, (std::vector<BlockWeight>{4'000'000'000, 2}));
}
#endif

TEST(VcycleTest, RejectsInvalidBlockCountsBeforeBuildingTheCycle) {
  const Graph graph = make_path_graph(32);
  PartitionContext partition;
  partition.setup(graph, 4, 0.03);
  for (const auto &steps : std::vector<std::vector<BlockID>>{{0}, {1}, {5}, {3, 2}}) {
    EXPECT_THROW(compute_vcycle_block_weights(partition, steps), std::invalid_argument);
  }
}

TEST(VcycleTest, TwoHopCoarseningPreservesEveryPreviousBlock) {
  const Graph graph = make_star_graph(4);
  const std::vector<NodeID> communities{0, 1, 2, 1, 2};
  auto ctx = create_vcycle_context(true);
  ctx.partition.setup(graph, {2, 2, 2});
  ctx.partitioning.deep_initial_partitioning_mode = DeepInitialPartitioningMode::COMMUNITIES;
  ctx.coarsening.contraction_limit = 1;
  ctx.coarsening.clustering.cluster_weight_limit = ClusterWeightLimit::ONE;
  ctx.coarsening.clustering.cluster_weight_multiplier = 2;

  tbb::task_arena(1).execute([&] {
    for (const auto strategy :
         {TwoHopStrategy::MATCH_THREADWISE,
          TwoHopStrategy::CLUSTER_THREADWISE,
          TwoHopStrategy::MATCH,
          TwoHopStrategy::CLUSTER}) {
      SCOPED_TRACE(static_cast<int>(strategy));
      ctx.coarsening.clustering.lp.two_hop_strategy = strategy;
      auto cycle = selection::create_deep_partitioner(graph, ctx, {communities, ctx.partition});
      const auto result = cycle->partition();
      for (NodeID u = 0; u < graph.n(); ++u) {
        EXPECT_EQ(result.block(u), communities[u]);
      }
    }
  });
}

TEST(VcycleTest, CompletesTheUnsplitParentsOfAPartialLevel) {
  const Graph graph = make_path_graph(32);
  // Six old blocks span eight equal-sized final blocks. Blocks 2 and 5 split.
  const std::vector<NodeID> parents{0, 1, 2, 2, 3, 4, 5, 5};
  std::vector<NodeID> communities(graph.n());
  for (NodeID u = 0; u < graph.n(); ++u) {
    communities[u] = parents[u / 4];
  }
  auto ctx = create_vcycle_context(true);
  ctx.partition.setup(graph, std::vector<BlockWeight>(8, 4));
  ctx.partitioning.deep_initial_partitioning_mode = DeepInitialPartitioningMode::COMMUNITIES;
  PartitionContext previous;
  previous.setup(graph, {4, 4, 8, 4, 4, 8});

  tbb::task_arena(1).execute([&] {
    for (const bool lazy : {true, false}) {
      ctx.partitioning.use_lazy_subgraph_memory = lazy;
      auto cycle = selection::create_deep_partitioner(graph, ctx, {communities, previous});
      const auto result = cycle->partition();
      ASSERT_EQ(result.k(), 8u);
      for (NodeID u = 0; u < graph.n(); ++u) {
        ASSERT_LT(result.block(u), parents.size());
        EXPECT_EQ(parents[result.block(u)], communities[u]);
      }
    }
  });
}

} // namespace kaminpar::shm::testing
