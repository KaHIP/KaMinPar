#include <gtest/gtest.h>
#include <tbb/task_arena.h>

#include "tests/shm/graph_factories.h"

#include "kaminpar-shm/partitioning/deep/deep_multilevel.h"

namespace kaminpar::shm::testing {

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
      DeepMultilevelPartitioner cycle(graph, ctx);
      cycle.use_communities(communities, previous);
      const auto result = cycle.partition();
      ASSERT_EQ(result.k(), 8u);
      for (NodeID u = 0; u < graph.n(); ++u) {
        ASSERT_LT(result.block(u), parents.size());
        EXPECT_EQ(parents[result.block(u)], communities[u]);
      }
    }
  });
}

} // namespace kaminpar::shm::testing
