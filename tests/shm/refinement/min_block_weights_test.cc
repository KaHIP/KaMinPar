/**
 * @file tests/shm/refinement/min_block_weights_test.cc
 * @brief Tests minimum block weight enforcement in shared-memory refinement.
 */
#include <vector>

#include <gtest/gtest.h>
#include <tbb/task_arena.h>

#include "tests/shm/graph_factories.h"
#include "tests/shm/graph_helpers.h"

#include "kaminpar-shm/component_selection.h"
#include "kaminpar-shm/graph/compressed_graph_builder.h"
#include "kaminpar-shm/metrics.h"
#include "kaminpar-shm/partitioning/partitioner.h"
#include "kaminpar-shm/refinement/balancer/multi_queue_overload_balancer.h"
#include "kaminpar-shm/refinement/balancer/overload_balancer.h"
#include "kaminpar-shm/refinement/catalog.h"
#include "kaminpar-shm/refinement/jet/jet_refiner.h"
#include "kaminpar-shm/refinement/refiner.h"

namespace kaminpar::shm::testing {
namespace {

TEST(RefinerCapabilitiesTest, RestrictedVCycleAcceptsAMixedRefinementPipeline) {
  const Graph graph = make_grid_graph(4, 4);
  Context ctx = create_vcycle_context(true);
  ctx.partitioning.deep_initial_partitioning_mode = DeepInitialPartitioningMode::COMMUNITIES;
  ctx.refinement.algorithms = {
      RefinementAlgorithm::KWAY_FM, RefinementAlgorithm::LABEL_PROPAGATION
  };
  ctx.partition.setup(graph, 4, 0.1);
  PartitionContext community_ctx;
  community_ctx.setup(graph, 2, 0.1);
  std::vector<NodeID> communities(graph.n());
  for (NodeID u = 0; u < graph.n(); ++u) {
    communities[u] = u / 8;
  }
  tbb::task_arena(1).execute([&] {
    auto partitioner = selection::create_deep_partitioner(graph, ctx, {communities, community_ctx});
    const auto result = partitioner->partition();
    for (NodeID u = 0; u < graph.n(); ++u) {
      EXPECT_EQ(result.block(u) / 2, communities[u]);
    }
  });
}

TEST(RefinerCapabilitiesTest, OptedOutStageResumesWhenCommunitiesAreCleared) {
  const Graph graph = make_graph({0, 1, 3, 4}, {1, 0, 2, 1}, {3, 2, 5}, {1, 1, 10, 10});
  auto ctx = create_default_context();
  ctx.partition.setup(graph, {10, 10});
  ctx.partition.setup_min_block_weights({3, 1});
  auto stage = component::lookup(refiner_components(), RefinementAlgorithm::LABEL_PROPAGATION);
  stage.capabilities.restricted_communities = false;
  auto refiner = selection::create_refiner(stage, {ctx.refinement, ctx.partition, ctx.parallel});
  auto result = make_p_graph(graph, 2, {0, 0, 1});
  const std::vector<NodeID> communities{0, 0, 0};

  tbb::task_arena(1).execute([&] {
    refiner->set_communities(communities);
    refiner->initialize(graph);
    EXPECT_FALSE(refiner->refine(result, ctx.partition));
    EXPECT_EQ(result.block(1), 0u);

    refiner->set_communities({});
    refiner->initialize(graph);
    refiner->refine(result, ctx.partition);
    EXPECT_EQ(result.block(1), 1u);
  });
}

TEST(RefinerCapabilitiesTest, SkipsTwoWayFlowOnCompressedLevel) {
  const Graph csr = make_grid_graph(4, 4);
  const Graph graph = compress(csr.csr_graph());
  Context ctx = create_default_context();
  ctx.refinement.algorithms = {RefinementAlgorithm::TWOWAY_FLOW};
  ctx.partition.setup(graph, 2, 0.1);
  std::vector<BlockID> partition(graph.n());
  for (NodeID u = 0; u < graph.n(); ++u) {
    partition[u] = u % 2;
  }
  auto p_graph = make_p_graph(graph, 2, partition);
  const auto &flow = component::lookup(refiner_components(), RefinementAlgorithm::TWOWAY_FLOW);
  EXPECT_TRUE(flow.capabilities.supports_storage(component::Storage::CSR));
  EXPECT_FALSE(flow.capabilities.supports_storage(component::Storage::COMPRESSED));
  for (int pipeline_size = 1; pipeline_size <= 2; ++pipeline_size) {
    ctx.refinement.algorithms.resize(pipeline_size, RefinementAlgorithm::TWOWAY_FLOW);
    auto refiner = selection::create_refiner(ctx);
    refiner->initialize(p_graph.graph());
    EXPECT_FALSE(refiner->refine(p_graph, ctx.partition));
  }
  for (NodeID u = 0; u < graph.n(); ++u) {
    EXPECT_EQ(p_graph.block(u), partition[u]);
  }
}

TEST(RefinerCapabilitiesTest, RejectsUnsupportedActiveMinimumBeforeCallingRefiner) {
  const Graph graph = make_grid_graph(4, 4);
  Context ctx = create_default_context();
  ctx.partition.setup(graph, 2, 0.1);
  auto partition = make_p_graph(graph, 2, std::vector<BlockID>(graph.n(), 0));
  auto entry = component::lookup(refiner_components(), RefinementAlgorithm::NOOP);
  entry.capabilities.minimum_weights = component::MinimumWeights::UNSUPPORTED;
  auto refiner = selection::create_refiner(entry, {ctx.refinement, ctx.partition, ctx.parallel});
  refiner->initialize(partition.graph());
  EXPECT_NO_THROW(refiner->refine(partition, ctx.partition));
  ctx.partition.setup_min_block_weights({1, 1});
  EXPECT_THROW(refiner->refine(partition, ctx.partition), std::invalid_argument);
}

TEST(RefinerPreparationTest, LpStagesUseTheCurrentPartitionAfterPreparingEitherStorage) {
  const Graph csr = make_graph({0, 1, 3, 4}, {1, 0, 2, 1}, {3, 2, 5}, {1, 1, 10, 10});
  const Graph compressed = compress(csr.csr_graph());
  tbb::task_arena arena(1);
  arena.execute([&] {
    for (const auto algorithm :
         {RefinementAlgorithm::LABEL_PROPAGATION,
          RefinementAlgorithm::UNCONSTRAINED_LABEL_PROPAGATION}) {
      Context ctx = create_default_context();
      ctx.parallel.num_threads = 1;
      ctx.refinement.algorithms = {algorithm};
      auto refiner = selection::create_refiner(ctx);
      for (const Graph *graph : {&csr, &compressed, &csr}) {
        for (const BlockID source : {0u, 1u}) {
          const BlockID target = 1 - source;
          refiner->initialize(*graph);
          auto partition = make_p_graph(*graph, 2, {source, source, target});
          ctx.partition.setup(*graph, {10, 10});
          ctx.partition.setup_min_block_weights(
              source == 0 ? std::vector<BlockWeight>{3, 1} : std::vector<BlockWeight>{1, 3}
          );
          refiner->refine(partition, ctx.partition);
          EXPECT_EQ(partition.block(1), target);
          EXPECT_EQ(metrics::edge_cut(partition), 1);
          EXPECT_TRUE(metrics::is_min_balanced(partition, ctx.partition));
        }
      }
    }
  });
}

TEST(MinBlockWeightsPresetTest, ClearingMinimaTakesEffectOnTheNextPartition) {
  KaMinPar partitioner(1, create_vcycle_context());
  partitioner.set_output_level(OutputLevel::QUIET);
  partitioner.set_graph(make_grid_graph(8, 8));
  std::vector<BlockID> labels(64);
  partitioner.set_absolute_min_block_weights(std::vector<BlockWeight>{12, 16});
  partitioner.compute_partition(2, labels);
  ASSERT_TRUE(partitioner.context().partition.has_min_block_weights());

  partitioner.clear_min_block_weights();
  partitioner.compute_partition(2, labels);
  ASSERT_FALSE(partitioner.context().partition.has_min_block_weights());
  partitioner.compute_partition(4, labels);
  for (BlockID b = 0; b < 4; ++b) {
    EXPECT_EQ(partitioner.context().partition.min_block_weight(b), 0);
  }
}

TEST(MinBlockWeightsPresetTest, PresetsProducePartitionsWithinConfiguredBounds) {
  const Graph graph = make_grid_graph(16, 16);
  const CSRGraph &csr = graph.csr_graph();
  const std::vector<BlockWeight> minima = {48, 50, 52, 54};
  int preset = 0;
  for (Context ctx : {
           create_eco_context(),
           create_strong_context(),
           create_largek_eco_context(),
           create_largek_strong_context(),
           create_jet_context(2),
       }) {
    SCOPED_TRACE(preset++);
    KaMinPar partitioner(4, std::move(ctx));
    partitioner.set_output_level(OutputLevel::QUIET);
    partitioner.copy_graph(csr.raw_nodes().view(), csr.raw_edges().view());
    partitioner.set_k(4);
    partitioner.set_uniform_max_block_weights(0.25);
    partitioner.set_absolute_min_block_weights(minima);
    std::vector<BlockID> partition(graph.n());
    partitioner.compute_partition(partition);

    std::vector<BlockWeight> weights(4, 0);
    for (const BlockID block : partition) {
      ++weights[block];
    }
    for (BlockID block = 0; block < 4; ++block) {
      EXPECT_GE(weights[block], minima[block]);
      EXPECT_LE(weights[block], 80);
    }
  }
}

TEST(JetMinBlockWeightsTest, RejectsUnderloadingMovesAndUsesAvailableSlack) {
  constexpr NodeID kLeaves = 128;
  tbb::task_arena arena(4);
  for (const bool compressed : {false, true}) {
    const Graph csr = make_star_graph(kLeaves);
    const Graph graph = compressed ? compress(csr.csr_graph()) : make_star_graph(kLeaves);
    std::vector<BlockID> partition(graph.n(), 1);
    partition[0] = 0;
    for (const auto cache : {GainCacheStrategy::SPARSE, GainCacheStrategy::ON_THE_FLY}) {
      for (const auto balancer : {JetBalancingAlgorithm::OVERLOAD, JetBalancingAlgorithm::JET}) {
        Context ctx = create_default_context();
        ctx.parallel.num_threads = 4;
        ctx.refinement.jet.gain_cache_strategy = cache;
        ctx.refinement.jet.balancing_algorithm = balancer;
        ctx.refinement.jet.num_iterations = 2;
        ctx.refinement.jet.num_rounds_on_fine_level = 2;
        ctx.partition.setup(graph, {kLeaves + 1, kLeaves + 1});

        // All leaves want the center's block. The last-slot case makes their
        // source-bound transactions contend for the available donor weight.
        for (const BlockWeight leaf_minimum : {128, 127, 64}) {
          for (int repetition = 0; repetition < 4; ++repetition) {
            SCOPED_TRACE(
                ::testing::Message()
                << "compressed=" << compressed << " cache=" << static_cast<int>(cache)
                << " balancer=" << static_cast<int>(balancer) << " minimum=" << leaf_minimum
                << " repetition=" << repetition
            );
            ctx.partition.setup_min_block_weights({1, leaf_minimum});
            auto p_graph = make_p_graph(graph, 2, partition);
            arena.execute([&] {
              JetRefiner refiner(
                  ctx.refinement.jet, ctx.refinement.kway_fm.gain_cache_parameters()
              );
              refiner.initialize(p_graph.graph());
              refiner.refine(p_graph, ctx.partition);
            });

            EXPECT_TRUE(metrics::is_balanced(p_graph, ctx.partition));
            EXPECT_TRUE(metrics::is_min_balanced(p_graph, ctx.partition));
            if (leaf_minimum == kLeaves) {
              EXPECT_EQ(p_graph.block(0), 0);
              EXPECT_EQ(p_graph.block_weight(1), kLeaves);
              EXPECT_EQ(metrics::edge_cut(p_graph), kLeaves);
              for (NodeID node = 1; node < graph.n(); ++node) {
                EXPECT_EQ(p_graph.block(node), 1);
              }
            } else {
              EXPECT_LT(metrics::edge_cut(p_graph), kLeaves);
            }
            std::vector<BlockWeight> weights(2, 0);
            for (NodeID node = 0; node < graph.n(); ++node) {
              ASSERT_LT(p_graph.block(node), 2);
              weights[p_graph.block(node)] += p_graph.node_weight(node);
            }
            EXPECT_EQ(p_graph.block_weight(0), weights[0]);
            EXPECT_EQ(p_graph.block_weight(1), weights[1]);
          }
        }
      }
    }
  }
}

template <typename RefinerType> class OverloadMinBlockWeightsTest : public ::testing::Test {};
using OverloadBalancers =
    ::testing::Types<BlockParallelOverloadBalancer, MultiQueueOverloadBalancer>;
TYPED_TEST_SUITE(OverloadMinBlockWeightsTest, OverloadBalancers);

TYPED_TEST(OverloadMinBlockWeightsTest, SkipsHeavyDonorsAndRebalancesWithLighterNodes) {
  const Graph graph = make_graph({0, 1, 2, 4}, {2, 2, 0, 1}, {4, 2, 4}, {100, 1, 100, 1});
  Context ctx = create_default_context();
  ctx.parallel.num_threads = 4;
  ctx.partition.setup(graph, {4, 10});
  ctx.partition.setup_min_block_weights({3, 1});
  auto p_graph = make_p_graph(graph, 2, {0, 0, 1});

  auto refiner = [&] {
    if constexpr (std::is_same_v<TypeParam, BlockParallelOverloadBalancer>) {
      return BlockParallelOverloadBalancer{};
    } else {
      return MultiQueueOverloadBalancer{ctx.parallel.num_threads};
    }
  }();
  refiner.initialize(p_graph.graph());
  refiner.refine(p_graph, ctx.partition);

  EXPECT_EQ(p_graph.block(0), 0);
  EXPECT_EQ(p_graph.block(1), 1);
  EXPECT_TRUE(metrics::is_min_balanced(p_graph, ctx.partition));
  EXPECT_TRUE(metrics::is_balanced(p_graph, ctx.partition));
}

} // namespace
} // namespace kaminpar::shm::testing
