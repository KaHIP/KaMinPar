#include <cmath>

#include <gtest/gtest.h>

#include "tests/shm/graph_helpers.h"

#include "kaminpar-shm/partitioning/helper.h"
#include "kaminpar-shm/partitioning/partition_utils.h"

namespace {
using namespace kaminpar::shm;
using namespace kaminpar::shm::partitioning;

TEST(PartitionUtilsTest, TargetsFinalLimitsWhenSplittingAHeavyParent) {
  // A final block may weigh 103. The parent of weight 204 admits 102 + 102.
  // Relaxing for the heaviest vertex would also admit 112 + 92.
  const auto graph =
      kaminpar::shm::testing::make_graph({0, 0, 0, 0, 0}, {}, {100, 100, 100, 100}, {});
  PartitionContext ctx;
  ctx.setup(graph, 4, 0.03);
  const auto subgraph =
      kaminpar::shm::testing::make_graph({0, 0, 0, 0, 0, 0}, {}, {70, 32, 60, 32, 10}, {});
  const auto split = create_twoway_context(ctx, true, 0, 2, subgraph);
  EXPECT_EQ(split.max_block_weight(0), 103);
  EXPECT_EQ(split.max_block_weight(1), 103);
}

TEST(PartitionUtilsTest, KeepsRelaxationWhenTheParentExceedsTheFinalLimits) {
  const auto graph =
      kaminpar::shm::testing::make_graph({0, 0, 0, 0, 0}, {}, {100, 100, 100, 100}, {});
  PartitionContext ctx;
  ctx.setup(graph, 4, 0.03);
  const auto subgraph =
      kaminpar::shm::testing::make_graph({0, 0, 0, 0, 0}, {}, {52, 52, 52, 52}, {});
  const auto split = create_twoway_context(ctx, true, 0, 2, subgraph);
  EXPECT_GT(split.max_block_weight(0), 103);
  EXPECT_GT(split.max_block_weight(1), 103);
}

TEST(PartitionUtilsTest, RespectsTheCombinedCapacityOfEachPairBeforeTheLastSplit) {
  // Both children will split again. A child above 206 cannot fit in two final blocks of 103.
  const auto graph = kaminpar::shm::testing::make_graph(
      {0, 0, 0, 0, 0, 0, 0, 0, 0}, {}, {100, 100, 100, 100, 100, 100, 100, 100}, {}
  );
  PartitionContext ctx;
  ctx.setup(graph, 8, 0.03);
  const auto subgraph = kaminpar::shm::testing::make_graph(
      {0, 0, 0, 0, 0, 0, 0, 0, 0}, {}, {51, 51, 51, 51, 51, 51, 51, 51}, {}
  );
  const auto split = create_twoway_context(ctx, true, 0, 2, subgraph);
  EXPECT_EQ(split.max_block_weight(0), 206);
  EXPECT_EQ(split.max_block_weight(1), 206);
}

TEST(PartitionUtilsTest, PreservesTighterAdaptiveLimitsBeforeTheLastSplit) {
  const auto graph = kaminpar::shm::testing::make_graph(
      {0, 0, 0, 0, 0, 0, 0, 0, 0}, {}, {100, 100, 100, 100, 100, 100, 100, 100}, {}
  );
  PartitionContext ctx;
  ctx.setup(graph, 8, 0.03);
  const auto subgraph = kaminpar::shm::testing::make_graph(
      {0, 0, 0, 0, 0, 0, 0, 0, 0}, {}, {32, 32, 32, 32, 32, 32, 32, 32}, {}
  );
  const auto split = create_twoway_context(ctx, true, 0, 2, subgraph);
  EXPECT_EQ(split.max_block_weight(0), 162);
  EXPECT_EQ(split.max_block_weight(1), 162);
}

TEST(PartitionUtilsTest, TwoBlocks) {
  EXPECT_EQ(compute_final_k(0, 1, 2), 2);
}

TEST(PartitionUtilsTest, FourBlocks) {
  EXPECT_EQ(compute_final_k(0, 1, 4), 4);

  EXPECT_EQ(compute_final_k(0, 2, 4), 2);
  EXPECT_EQ(compute_final_k(1, 2, 4), 2);
}

TEST(PartitionUtilsTest, ElevenBlocks) {
  EXPECT_EQ(compute_final_k(0, 1, 11), 11);

  EXPECT_EQ(compute_final_k(0, 2, 11), 6);
  EXPECT_EQ(compute_final_k(1, 2, 11), 5);

  EXPECT_EQ(compute_final_k(0, 4, 11), 3);
  EXPECT_EQ(compute_final_k(1, 4, 11), 3);
  EXPECT_EQ(compute_final_k(2, 4, 11), 3);
  EXPECT_EQ(compute_final_k(3, 4, 11), 2);

  EXPECT_EQ(compute_final_k(0, 8, 11), 2);
  EXPECT_EQ(compute_final_k(1, 8, 11), 1);
  EXPECT_EQ(compute_final_k(2, 8, 11), 2);
  EXPECT_EQ(compute_final_k(3, 8, 11), 1);
  EXPECT_EQ(compute_final_k(4, 8, 11), 2);
  EXPECT_EQ(compute_final_k(5, 8, 11), 1);
  EXPECT_EQ(compute_final_k(6, 8, 11), 1);
  EXPECT_EQ(compute_final_k(7, 8, 11), 1);
}

TEST(PartitionUtilsTest, PartiallySplitLevelsCoverEachDescendantExactlyOnce) {
  // At three blocks the left half is already split. At six blocks, both halves
  // have split their left child.
  for (const auto &[target, sizes] : std::vector<std::pair<BlockID, std::vector<BlockID>>>{
           {4, {1, 1, 2}}, {8, {1, 1, 2, 1, 1, 2}}, {11, {1, 1, 1, 2, 1, 1, 1, 1, 1, 1}}
       }) {
    const BlockID current = sizes.size();
    BlockID begin = 0;
    for (BlockID b = 0; b < current; ++b) {
      EXPECT_EQ(compute_final_k(b, current, target), sizes[b]);
      EXPECT_EQ(compute_first_sub_block(b, current, target), begin);
      begin += sizes[b];
      EXPECT_EQ(compute_first_invalid_sub_block(b, current, target), begin);
    }
    EXPECT_EQ(begin, target);
  }
}

BlockID compute_final_k_naive(const BlockID block, const BlockID current_k, const BlockID input_k) {
  if (current_k == 1) {
    return input_k;
  } else if (current_k == input_k) {
    return 1;
  }

  if (block >= current_k / 2) {
    return compute_final_k(block - current_k / 2, current_k / 2, std::floor(1.0 * input_k / 2));
  } else {
    return compute_final_k(block, current_k / 2, std::ceil(1.0 * input_k / 2));
  }
}

TEST(PartitionUtilsTest, TwoToTenThousendBlocks) {
  for (BlockID input_k = 2; input_k < 10'000; ++input_k) {
    EXPECT_EQ(compute_final_k_naive(0, 1, input_k), compute_final_k(0, 1, input_k));
    for (BlockID current_k = 1; current_k < input_k; current_k *= 2) {
      for (BlockID block = 0; block < current_k; ++block) {
        EXPECT_EQ(
            compute_final_k_naive(block, current_k, input_k),
            compute_final_k(block, current_k, input_k)
        );
      }
    }
    for (BlockID block = 0; block < input_k; ++block) {
      EXPECT_EQ(
          compute_final_k_naive(block, input_k, input_k), compute_final_k(block, input_k, input_k)
      );
    }
  }
}

} // namespace
