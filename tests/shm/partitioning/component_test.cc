/**
 * @file tests/shm/partitioning/component_test.cc
 * @brief Tests the partitioning catalogs and initial strategy prerequisites.
 */
#include <algorithm>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>

#include "tests/shm/graph_factories.h"

#include "kaminpar-shm/ckaminpar.h"
#include "kaminpar-shm/component_selection.h"
#include "kaminpar-shm/context.h"
#include "kaminpar-shm/graph/compressed_graph_builder.h"
#include "kaminpar-shm/initial_partitioning/bipartitioning/catalog.h"
#include "kaminpar-shm/initial_partitioning/bipartitioning/initial_flat_bipartitioner.h"
#include "kaminpar-shm/initial_partitioning/bipartitioning/initial_pool_bipartitioner.h"
#include "kaminpar-shm/initial_partitioning/initial_bipartitioner_worker_pool.h"
#include "kaminpar-shm/initial_partitioning/refinement/catalog.h"
#include "kaminpar-shm/initial_partitioning/refinement/initial_refiner.h"
#include "kaminpar-shm/metrics.h"
#include "kaminpar-shm/partitioning/catalog.h"
#include "kaminpar-shm/partitioning/partitioner.h"
#include "kaminpar-shm/refinement/catalog.h"

namespace kaminpar::shm::testing {

static_assert(!std::is_invocable_v<
              decltype(PartitionerComponent::create),
              const Graph &,
              const Context &,
              const PreviousPartition *>);

TEST(PartitioningComponentsTest, StorageCapabilitiesDistinguishAnyFromAnExplicitMask) {
  using component::Storage;
  const Graph csr = make_grid_graph(4, 4);
  const Graph compressed = compress(csr.csr_graph());
  ASSERT_EQ(csr.storage(), Storage::CSR);
  ASSERT_EQ(compressed.storage(), Storage::COMPRESSED);

  constexpr auto future_storage = static_cast<Storage>(1u << 2);
  const component::Capabilities explicit_formats{
      .storage = Storage::CSR | Storage::COMPRESSED,
      .minimum_weights = component::MinimumWeights::SUPPORTED,
      .restricted_communities = false,
  };
  EXPECT_TRUE(explicit_formats.supports_storage(csr.storage()));
  EXPECT_TRUE(explicit_formats.supports_storage(compressed.storage()));
  EXPECT_FALSE(explicit_formats.supports_storage(future_storage));

  for (const auto id : {RefinementAlgorithm::LABEL_PROPAGATION, RefinementAlgorithm::KWAY_FM}) {
    const auto &entry = component::lookup(refiner_components(), id);
    SCOPED_TRACE(entry.name);
    EXPECT_EQ(entry.capabilities.storage, Storage::ANY);
    EXPECT_TRUE(entry.capabilities.supports_storage(csr.storage()));
    EXPECT_TRUE(entry.capabilities.supports_storage(compressed.storage()));
    EXPECT_TRUE(entry.capabilities.supports_storage(future_storage));
    EXPECT_FALSE(entry.capabilities.supports_storage(Storage{}));
  }
}

TEST(PartitioningComponentsTest, BuiltinNamesResolveToTheConstructedScheme) {
  const auto names = get_partitioning_modes();
  const Graph graph = make_grid_graph(4, 4);
  Context ctx = create_default_context();
  ctx.parallel.num_threads = 1;
  ctx.partition.setup(graph, 4, 0.1);
  for (const auto &scheme : partitioner_components()) {
    SCOPED_TRACE(scheme.name);
    ctx.partitioning.mode = names.at(std::string(scheme.name));
    EXPECT_EQ(ctx.partitioning.mode, scheme.id);
    ASSERT_NE(selection::create_partitioner(graph, ctx), nullptr);
  }
  ctx.partition.setup(graph, 3, 0.1);
  EXPECT_THROW(
      selection::create_partitioner(graph, ctx, PartitioningMode::RB), std::invalid_argument
  );
}

TEST(PartitioningComponentsTest, InitialPortfolioUsesLegacySwitchesOrExplicitMembers) {
  using Algorithm = InitialBipartitioningAlgorithm;
  auto pool = create_default_context().initial_partitioning.pool;
  pool.enable_bfs_bipartitioner = false;
  EXPECT_EQ(
      selected_initial_bipartitioners(pool),
      (std::vector{Algorithm::GREEDY_GRAPH_GROWING, Algorithm::RANDOM})
  );

  pool.algorithms = {Algorithm::BFS_SHORTER_QUEUE, Algorithm::RANDOM};
  EXPECT_EQ(selected_initial_bipartitioners(pool), pool.algorithms);
  pool.algorithms.push_back(Algorithm::RANDOM);
  EXPECT_THROW((void)InitialPoolBipartitioner(pool), std::invalid_argument);
}

TEST(PartitioningComponentsTest, ReusedInitialPortfolioChecksTheCurrentSubproblem) {
  const Graph graph = make_grid_graph(4, 4);
  const Graph compressed = compress(graph.csr_graph());
  auto config = create_default_context().initial_partitioning.pool;
  config.algorithms = {InitialBipartitioningAlgorithm::RANDOM};
  InitialPoolBipartitioner pool(config);
  PartitionContext partition;
  partition.setup(graph, 2, 0.1);
  EXPECT_NO_THROW(pool.init(graph, partition));
  EXPECT_THROW(pool.init(compressed, partition), std::invalid_argument);
  partition.setup_min_block_weights({1, 1});
  EXPECT_THROW(pool.init(graph, partition), std::invalid_argument);
}

TEST(PartitioningComponentsTest, BindingRechecksTheInputsOfEachInvocation) {
  const Graph graph = make_grid_graph(4, 4);
  const Graph compressed = compress(graph.csr_graph());
  auto config = create_default_context().initial_partitioning.pool;
  config.algorithms = {InitialBipartitioningAlgorithm::RANDOM};
  const auto candidates = selection::create_initial_bipartitioners(config);
  ASSERT_EQ(candidates.size(), 1u);
  const auto &candidate = candidates.front();

  PartitionContext partition;
  partition.setup(graph, 2, 0.1);
  std::vector<NodeID> communities(graph.n(), 0);
  EXPECT_THROW(candidate.bind(compressed), std::invalid_argument);
  EXPECT_THROW(candidate.bind(graph, partition, communities), std::invalid_argument);
  communities.clear();
  EXPECT_EQ(&candidate.bind(graph, partition, communities), candidate.worker.get());
  partition.setup_min_block_weights({1, 1});
  EXPECT_THROW(candidate.bind(graph, partition), std::invalid_argument);
  EXPECT_THROW(candidate.bind(graph, partition, communities), std::invalid_argument);
  EXPECT_EQ(&candidate.bind(graph), candidate.worker.get());
}

TEST(PartitioningComponentsTest, StandaloneLargeKPresetIsRemoved) {
  EXPECT_FALSE(get_preset_names().contains("largek"));
  EXPECT_THROW(create_context_by_preset_name("largek"), std::runtime_error);
  EXPECT_EQ(kaminpar_create_context_by_preset_name("largek"), nullptr);
}

TEST(PartitioningComponentsTest, PoolBudgetsFollowTheRequestedBlockCount) {
  for (const auto &ctx :
       {create_default_context(),
        create_eco_context(),
        create_strong_context(),
        create_terapart_context()}) {
    const auto &pool = ctx.initial_partitioning.pool;
    auto prev = initial_pool_repetition_limits(pool, 2);
    EXPECT_EQ(prev.min, 10);
    EXPECT_EQ(prev.max, 50);
    EXPECT_EQ(prev.non_adaptive, 5);
    for (BlockID k = 3; k <= 8192; ++k) {
      const auto curr = initial_pool_repetition_limits(pool, k);
      ASSERT_LE(curr.non_adaptive, curr.min);
      ASSERT_LE(curr.min, curr.max);
      ASSERT_LE(curr.min, prev.min);
      ASSERT_LE(curr.max, prev.max);
      ASSERT_LE(curr.non_adaptive, prev.non_adaptive);
      ASSERT_LE(prev.min - curr.min, 1);
      ASSERT_LE(prev.max - curr.max, 1);
      ASSERT_LE(prev.non_adaptive - curr.non_adaptive, 1);
      prev = curr;
    }
    const auto large = initial_pool_repetition_limits(pool, 1 << 20);
    EXPECT_EQ(large.min, 4);
    EXPECT_EQ(large.max, 4);
    EXPECT_EQ(large.non_adaptive, 2);
  }
}

TEST(PartitioningComponentsTest, FixedPoolBudgetsAndExplicitOverridesDoNotScale) {
  for (const BlockID k : {2, 512, 1 << 20}) {
    auto limits = [k](const Context &ctx) {
      return initial_pool_repetition_limits(ctx.initial_partitioning.pool, k);
    };
    EXPECT_EQ(limits(create_fast_context()).max, 1);
    EXPECT_EQ(limits(create_largek_fast_context()).max, 2);
    for (const auto &fixed :
         {create_largek_eco_context(),
          create_largek_strong_context(),
          create_terapart_largek_context(),
          create_esa21_largek_context()}) {
      EXPECT_EQ(limits(fixed).min, 4);
      EXPECT_EQ(limits(fixed).max, 4);
      EXPECT_EQ(limits(fixed).non_adaptive, 2);
    }
    EXPECT_EQ(limits(create_esa21_smallk_context()).min, 10);

    auto ctx = create_default_context();
    auto &pool = ctx.initial_partitioning.pool;
    pool.max_num_repetitions = 3;
    EXPECT_EQ(limits(ctx).min, 3);
    pool.min_num_repetitions = 7;
    EXPECT_THROW(limits(ctx), std::invalid_argument);
    pool.max_num_repetitions = 0;
    EXPECT_EQ(limits(ctx).max, 50);
    pool.max_num_repetitions = 11;
    pool.min_num_non_adaptive_repetitions = 6;
    EXPECT_EQ(limits(ctx).min, 7);
    EXPECT_EQ(limits(ctx).max, 11);
    EXPECT_EQ(limits(ctx).non_adaptive, 6);
  }
}

TEST(PartitioningComponentsTest, PoolClampsActualTrialsToTheFinalKBudget) {
  const Graph graph = make_grid_graph(6, 6);
  PartitionContext partition;
  partition.setup(graph, 2, 0.1);
  auto config = create_default_context().initial_partitioning.pool;
  config.use_adaptive_bipartitioner_selection = false;
  config.algorithms = {InitialBipartitioningAlgorithm::RANDOM};
  for (const BlockID k : {2, 512, 1024, 1 << 20}) {
    InitialPoolBipartitioner pool(config, k);
    const auto limits = initial_pool_repetition_limits(config, k);
    for (const int requested : {1, 9, 100}) {
      pool.set_num_repetitions(requested);
      pool.init(graph, partition);
      pool.bipartition();
      const auto &stats = pool.statistics().per_bipartitioner.front();
      EXPECT_EQ(
          stats.num_feasible_partitions + stats.num_infeasible_partitions,
          static_cast<std::size_t>(std::clamp(requested, limits.min, limits.max))
      );
    }
  }
}

TEST(PartitioningComponentsTest, EachInitialAlgorithmBuildsABipartition) {
  const Graph graph = make_grid_graph(6, 6);
  PartitionContext partition;
  partition.setup(graph, 2, 0.1);
  auto pool = create_default_context().initial_partitioning.pool;
  pool.min_num_repetitions = pool.max_num_repetitions = 1;
  for (const auto &algorithm : initial_bipartitioner_components()) {
    SCOPED_TRACE(algorithm.name);
    pool.algorithms = {algorithm.id};
    InitialPoolBipartitioner bipartitioner(pool);
    bipartitioner.set_num_repetitions(1);
    bipartitioner.init(graph, partition);
    const auto result = bipartitioner.bipartition();
    const auto &stats = bipartitioner.statistics();
    EXPECT_EQ(stats.best_bipartitioner, 0u);
    EXPECT_EQ(stats.best_cut, metrics::edge_cut_seq(result));
    EXPECT_EQ(stats.best_feasible, metrics::is_feasible(result, partition));
    EXPECT_DOUBLE_EQ(stats.best_imbalance, metrics::imbalance(result));
    EXPECT_EQ(result.block_weight(0) + result.block_weight(1), graph.total_node_weight());
    for (const NodeID u : graph.csr_graph().nodes()) {
      EXPECT_LT(result.block(u), 2u);
    }
  }
}

TEST(PartitioningComponentsTest, ParallelTrialsPreserveCutsAndAdaptiveStatistics) {
  const Graph large = make_grid_graph(40, 40);
  const Graph small = make_grid_graph(12, 12);
  auto config = create_default_context().initial_partitioning.pool;
  config.min_num_repetitions = 1;
  config.max_num_repetitions = 10;
  config.min_num_non_adaptive_repetitions = 5;
  InitialPoolBipartitioner::Workers workers([&] { return InitialPoolBipartitioner(config); });

  tbb::task_arena(4).execute([&] {
    tbb::parallel_for(0, 4, [&](const int) {
      InitialPoolBipartitioner pool(config);
      for (const int rounds : {5, 1, 10}) {
        const Graph &graph = rounds == 1 ? small : large;
        PartitionContext partition;
        partition.setup(graph, 2, 0.1);
        pool.set_num_repetitions(rounds);
        pool.init(graph, partition);
        const auto result = pool.bipartition(&workers);
        const auto &stats = pool.statistics();
        ASSERT_TRUE(stats.best_feasible);
        EXPECT_TRUE(metrics::is_feasible(result, partition));
        EXPECT_EQ(metrics::edge_cut_seq(result), stats.best_cut);
        EXPECT_DOUBLE_EQ(metrics::imbalance(result), stats.best_imbalance);
        EXPECT_EQ(stats.per_bipartitioner.size(), selected_initial_bipartitioners(config).size());
        EdgeWeight best = std::numeric_limits<EdgeWeight>::max();
        for (const auto &algorithm : stats.per_bipartitioner) {
          const auto trials =
              algorithm.num_feasible_partitions + algorithm.num_infeasible_partitions;
          EXPECT_GE(trials, static_cast<std::size_t>(std::min(rounds, 5)));
          EXPECT_LE(trials, static_cast<std::size_t>(rounds));
          EXPECT_EQ(algorithm.num_feasible_partitions, algorithm.cuts.size());
          if (!algorithm.cuts.empty()) {
            const auto &cuts = algorithm.cuts;
            best = std::min(best, *std::min_element(cuts.begin(), cuts.end()));
            EXPECT_DOUBLE_EQ(
                algorithm.cut_mean, std::accumulate(cuts.begin(), cuts.end(), 0.0) / cuts.size()
            );
          }
        }
        EXPECT_EQ(stats.best_cut, best);
      }
    });
  });
  EXPECT_FALSE(workers.empty());
}

TEST(PartitioningComponentsTest, ParallelTrialsRespectTheArcThreshold) {
  auto config = create_default_context().initial_partitioning.pool;
  InitialPoolBipartitioner::Workers workers([&] { return InitialPoolBipartitioner(config); });
  tbb::task_arena(4).execute([&] {
    InitialPoolBipartitioner pool(config);
    pool.set_num_repetitions(10);
    for (const NodeID n : {512, 513, 512}) {
      workers.clear();
      const Graph graph = make_path_graph(n);
      ASSERT_EQ(graph.m(), 2 * (n - 1));
      PartitionContext partition;
      partition.setup(graph, 2, 0.1);
      pool.init(graph, partition);
      const auto result = pool.bipartition(&workers);
      EXPECT_EQ(!workers.empty(), graph.m() >= 1024);
      EXPECT_EQ(metrics::edge_cut_seq(result), pool.statistics().best_cut);
      EXPECT_TRUE(metrics::is_feasible(result, partition));
    }
  });
}

TEST(PartitioningComponentsTest, ParallelTrialsReplayAdaptiveAdmissionsInOrder) {
  using Pool = InitialPoolBipartitioner;
  const Graph graph = make_grid_graph(40, 40);
  PartitionContext partition;
  partition.setup(graph, 2, 0.1);
  auto config = create_default_context().initial_partitioning.pool;
  config.min_num_non_adaptive_repetitions = 3;
  config.min_num_repetitions = config.max_num_repetitions = 10;
  config.use_adaptive_bipartitioner_selection = true;
  Pool::Workers workers([&] { return Pool(config); });

  tbb::task_arena(4).execute([&] {
    Pool pool(config);
    pool.set_num_repetitions(config.max_num_repetitions);
    for (int repeat = 0; repeat < 4; ++repeat) {
      pool.init(graph, partition);
      const auto result = pool.bipartition(&workers);
      const auto &stats = pool.statistics().per_bipartitioner;
      std::vector<Pool::RunningVariance> history(stats.size());
      EdgeWeight incumbent = std::numeric_limits<EdgeWeight>::max();
      for (int round = 0; round < config.max_num_repetitions; ++round) {
        for (std::size_t i = 0; i < stats.size(); ++i) {
          // All trials on this unit-weight grid are feasible, so cuts are in trial order.
          ASSERT_EQ(stats[i].num_infeasible_partitions, 0u);
          const auto [mean, variance] = history[i].get();
          if (round >= config.min_num_non_adaptive_repetitions) {
            const double gap = (mean - incumbent) / 2;
            if (variance <= gap * gap) {
              continue;
            }
          }
          ASSERT_LT(history[i]._count, stats[i].cuts.size());
          const auto cut = stats[i].cuts[history[i]._count];
          history[i].update(cut);
          incumbent = std::min(incumbent, cut);
        }
      }
      for (std::size_t i = 0; i < stats.size(); ++i) {
        EXPECT_EQ(history[i]._count, stats[i].cuts.size());
      }
      EXPECT_EQ(metrics::edge_cut_seq(result), incumbent);
    }
  });
  EXPECT_FALSE(workers.empty());
}

TEST(PartitioningComponentsTest, OwnedExtensionSurvivesParallelTrialWorkerReuse) {
  const Graph input = make_grid_graph(40, 40);
  const Graph block = make_grid_graph(20, 40);
  auto ctx = create_default_context();
  ctx.partition.setup(input, 4, 0.1);
  ctx.initial_partitioning.coarsening.contraction_limit = block.n();
  InitialBipartitionerWorkerPool pool(ctx.partition, ctx.initial_partitioning, true);

  tbb::task_arena(4).execute([&] {
    const auto first = pool.bipartition(&block, 0, 2, true);
    const auto labels = first.raw_partition().view();
    const std::vector<BlockID> saved(labels.begin(), labels.end());
    {
      const auto second = pool.bipartition(&block, 1, 2, false);
      EXPECT_EQ(second.block_weight(0) + second.block_weight(1), block.total_node_weight());
    }
    pool.free();
    for (const NodeID u : block.csr_graph().nodes()) {
      EXPECT_EQ(first.block(u), saved[u]);
    }
  });
}

TEST(PartitioningComponentsTest, EagerExtractionSurvivesTwoExtensionsOnTheFinestLevel) {
  const Graph graph = make_grid_graph(16, 16);
  const CSRGraph &csr = graph.csr_graph();
  auto ctx = create_default_context();
  ctx.coarsening.contraction_limit = 64;
  ctx.partitioning.use_lazy_subgraph_memory = false;
  // The finest level first extends to n / 64 = 4 blocks, then to the requested seven.
  KaMinPar partitioner(1, std::move(ctx));
  partitioner.set_output_level(OutputLevel::QUIET);
  partitioner.copy_graph(csr.raw_nodes().view(), csr.raw_edges().view());
  std::vector<BlockID> labels(graph.n());
  const EdgeWeight cut = partitioner.compute_partition(7, 0.1, labels);

  EdgeWeight crossing_arcs = 0;
  std::vector<NodeID> sizes(7);
  for (const NodeID u : csr.nodes()) {
    ASSERT_LT(labels[u], sizes.size());
    ++sizes[labels[u]];
    csr.adjacent_nodes(u, [&](const NodeID v) { crossing_arcs += labels[u] != labels[v]; });
  }
  EXPECT_EQ(2 * cut, crossing_arcs);
  for (const NodeID size : sizes) {
    EXPECT_GT(size, 0u);
    EXPECT_LE(size, 40u);
  }
}

TEST(PartitioningComponentsTest, OwnedBipartitionSurvivesCompressedWorkspaceReuse) {
  GraphBuilder builder;
  constexpr NodeID n = 64;
  for (NodeID u = 0; u < n; ++u) {
    builder.new_node(1 + u % 3);
    builder.new_edge((u + n - 1) % n);
    builder.new_edge((u + 1) % n);
  }
  const Graph csr = builder.build();
  const Graph compressed = compress(csr.csr_graph());
  const CSRGraph copy(compressed);
  EXPECT_EQ(copy.max_node_weight(), 3);
  EXPECT_EQ(copy.sorted(), compressed.sorted());

  auto ctx = create_default_context();
  ctx.partition.setup(compressed, 2, 0.1);
  ctx.initial_partitioning.coarsening.contraction_limit = 8;
  InitialBipartitionerWorkerPool pool(ctx.partition, ctx.initial_partitioning);
  const auto owned = pool.bipartition(&compressed, 0, 1, true);
  ASSERT_EQ(&owned.graph(), &compressed);
  const std::vector<BlockID> labels(
      owned.raw_partition().begin(), owned.raw_partition().begin() + n
  );
  const auto next = pool.bipartition(&csr, 0, 1, false);
  EXPECT_EQ(&next.graph(), &csr);
  EXPECT_EQ(next.block_weight(0) + next.block_weight(1), csr.total_node_weight());
  pool.free();

  std::array<BlockWeight, 2> weights{};
  for (NodeID u = 0; u < n; ++u) {
    ASSERT_LT(owned.block(u), 2u);
    EXPECT_EQ(owned.block(u), labels[u]);
    weights[owned.block(u)] += 1 + u % 3;
  }
  for (BlockID b : owned.blocks()) {
    EXPECT_EQ(owned.block_weight(b), weights[b]);
    EXPECT_LE(weights[b], ctx.partition.max_block_weight(b));
  }
}

TEST(PartitioningComponentsTest, InitialRefinerNamesAndSequentialFlowDefaults) {
  auto config = create_default_context().initial_partitioning;
  for (auto *refinement : {&config.pool.refinement, &config.refinement}) {
    EXPECT_TRUE(refinement->twoway_flow.run_sequentially);
    EXPECT_FALSE(refinement->twoway_flow.scheduler.parallel);
    for (const auto &entry : initial_refiner_components()) {
      EXPECT_EQ(get_initial_refinement_algorithms().at(std::string(entry.name)), entry.id);
      refinement->algorithms = {entry.id};
      EXPECT_NE(selection::create_initial_refiner(*refinement), nullptr);
    }
  }
}

TEST(PartitioningComponentsTest, ReplicatedDeepPartitionSurvivesWorkerReuseInASmallArena) {
  const Graph graph = make_grid_graph(24, 16);
  auto ctx = create_default_context();
  ctx.parallel.num_threads = 16;
  ctx.coarsening.contraction_limit = 24;
  ctx.partition.setup(graph, {80, 72, 64, 64, 64, 64, 72});

  // Several replicas must reuse the same workers before their parent chooses a partition.
  tbb::task_arena(2).execute([&] {
    for (const bool lazy : {true, false}) {
      SCOPED_TRACE(lazy);
      ctx.partitioning.use_lazy_subgraph_memory = lazy;
      const auto result = selection::create_partitioner(graph, ctx)->partition();
      ASSERT_EQ(&result.graph(), &graph);
      ASSERT_EQ(result.k(), ctx.partition.k);

      std::vector<BlockWeight> weights(result.k());
      for (const NodeID u : graph.csr_graph().nodes()) {
        ASSERT_LT(result.block(u), result.k());
        ++weights[result.block(u)];
      }
      for (const BlockID b : result.blocks()) {
        EXPECT_EQ(weights[b], result.block_weight(b));
        EXPECT_LE(weights[b], ctx.partition.max_block_weight(b));
      }
    }
  });
}

TEST(PartitioningComponentsTest, CoarsenConcurrentReplicasAndReturnToTheParentArena) {
  const Graph graph = make_grid_graph(24, 16);
  auto ctx = create_default_context();
  ctx.parallel.num_threads = 8;
  ctx.coarsening.contraction_limit = 96;
  ctx.partition.setup(graph, 7, 0.2);

  // The root splits into two replicas with four workers each.
  tbb::task_arena(8).execute([&] {
    for (const bool lazy : {true, false}) {
      SCOPED_TRACE(lazy);
      ctx.partitioning.use_lazy_subgraph_memory = lazy;
      const auto result = selection::create_partitioner(graph, ctx)->partition();
      EXPECT_EQ(tbb::this_task_arena::max_concurrency(), 8);
      ASSERT_EQ(&result.graph(), &graph);
      ASSERT_EQ(result.k(), ctx.partition.k);

      for (const BlockID b : result.blocks()) {
        EXPECT_GT(result.block_weight(b), 0);
        EXPECT_LE(result.block_weight(b), ctx.partition.max_block_weight(b));
      }
    }
  });
}

TEST(PartitioningComponentsTest, NestedInitialPrerequisitesAreCheckedBeforeConstruction) {
  const Graph graph = make_grid_graph(4, 4);
  auto ctx = create_default_context();
  ctx.partition.setup(graph, 3, 0.1);
  EXPECT_THROW(
      selection::create_partitioner(graph, ctx, PartitioningMode::KWAY), std::invalid_argument
  );
  ctx.partitioning.kway_initial_partitioning_mode = KwayInitialPartitioningMode::SEQUENTIAL;
  EXPECT_NO_THROW(selection::create_partitioner(graph, ctx, PartitioningMode::KWAY));
  ctx.partitioning.deep_initial_partitioning_mode = DeepInitialPartitioningMode::COMMUNITIES;
  EXPECT_THROW(
      selection::create_partitioner(graph, ctx, PartitioningMode::DEEP), std::invalid_argument
  );
}

} // namespace kaminpar::shm::testing
