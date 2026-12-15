/**
 * @file tests/shm/coarsening/component_test.cc
 * @brief Tests coarsener and contraction selection and capability checks.
 */
#include <gtest/gtest.h>

#include "tests/shm/graph_factories.h"

#include "kaminpar-shm/coarsening/catalog.h"
#include "kaminpar-shm/coarsening/coarsener.h"
#include "kaminpar-shm/component_selection.h"
#include "kaminpar-shm/context.h"
#include "kaminpar-shm/graph/compressed_graph_builder.h"

namespace kaminpar::shm::testing {

TEST(CoarseningComponentsTest, LegacyAliasesSelectTheSameComponents) {
  const auto algorithms = get_coarsening_algorithms();
  EXPECT_EQ(algorithms.at("clustering"), algorithms.at("basic-clustering"));

  const auto clusterers = get_clustering_algorithms();
  EXPECT_EQ(clusterers.at("hem"), clusterers.at("heavy-edge-matching"));

  const auto samplers = get_sparsification_algorithms();
  EXPECT_EQ(samplers.at("wur"), samplers.at("weighted-uniform-random"));

  for (const auto &component : contraction_components()) {
    EXPECT_EQ(get_contraction_algorithms().at(std::string(component.name)), component.id);
  }
}

TEST(CoarseningComponentsTest, WeightedUniformSamplingReweightsBothOrientations) {
  const Graph graph = make_complete_graph(4, [](const NodeID u, const NodeID v) {
    return (u == 0 && v == 1) || (u == 1 && v == 0) ? 100 : 1;
  });
  Context ctx = create_default_context();
  ctx.partition.setup(graph, 2, 0.03);
  ctx.coarsening.algorithm = CoarseningAlgorithm::SPARSIFICATION_CLUSTERING;
  ctx.coarsening.clustering.algorithm = ClusteringAlgorithm::NOOP;
  ctx.coarsening.sparsification_clustering.laziness_factor = 1.0;
  ctx.coarsening.sparsification_clustering.algorithm =
      SparsificationAlgorithm::WEIGHTED_UNIFORM_RANDOM_SAMPLING;

  auto coarsener = selection::create_coarsener(ctx);
  coarsener->initialize(&graph);
  coarsener->coarsen();
  const auto &coarse = coarsener->current().csr_graph();

  // The target is six directed edges. Each heavy arc has expected weight 600 / 210.
  EdgeID heavy_arcs = 0;
  for (const NodeID u : coarse.nodes()) {
    coarse.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight weight) {
      EXPECT_TRUE(weight == 1 || weight == 3);
      heavy_arcs += weight == 3;
      bool has_reverse = false;
      coarse.adjacent_nodes(v, [&](const NodeID to, const EdgeWeight reverse_weight) {
        has_reverse |= to == u && reverse_weight == weight;
      });
      EXPECT_TRUE(has_reverse);
    });
  }
  EXPECT_EQ(heavy_arcs, 2);

  ctx.coarsening.sparsification_clustering.edge_target_factor = 0.0;
  coarsener->initialize(&graph);
  coarsener->coarsen();
  EXPECT_EQ(coarsener->current().m(), 0);
}

TEST(CoarseningComponentsTest, ChecksStorageOnTheActualGraph) {
  Context ctx = create_default_context();
  const Graph csr = make_grid_graph(8, 8);
  const Graph compressed = compress(csr.csr_graph());

  ctx.coarsening.algorithm = CoarseningAlgorithm::SPARSIFICATION_CLUSTERING;
  auto sparsifier = selection::create_coarsener(ctx);
  EXPECT_NO_THROW(sparsifier->initialize(&csr));
  EXPECT_THROW(sparsifier->initialize(&compressed), std::invalid_argument);

  ctx.coarsening.algorithm = CoarseningAlgorithm::BASIC_CLUSTERING;
  auto basic = selection::create_coarsener(ctx);
  EXPECT_NO_THROW(basic->initialize(&compressed));
}

TEST(CoarseningComponentsTest, RejectsUnsupportedCommunityProjection) {
  Context ctx = create_default_context();
  const Graph graph = make_grid_graph(2, 2);
  std::vector<NodeID> communities(graph.n(), 0);

  for (const auto algorithm :
       {CoarseningAlgorithm::NOOP, CoarseningAlgorithm::SPARSIFICATION_CLUSTERING}) {
    ctx.coarsening.algorithm = algorithm;
    auto coarsener = selection::create_coarsener(ctx);
    coarsener->initialize(&graph);
    EXPECT_THROW(coarsener->use_communities(communities), std::invalid_argument);
  }
}

} // namespace kaminpar::shm::testing
