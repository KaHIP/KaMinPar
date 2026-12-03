/**
 * @file tests/shm/coarsening/component_test.cc
 * @brief Tests coarsener and contraction selection and capability checks.
 */
#include <gtest/gtest.h>

#include "tests/shm/graph_factories.h"

#include "kaminpar-shm/coarsening/components.h"
#include "kaminpar-shm/context.h"
#include "kaminpar-shm/factories.h"
#include "kaminpar-shm/graphutils/compressed_graph_builder.h"

namespace kaminpar::shm::testing {

TEST(CoarseningComponentsTest, LegacyAliasesSelectTheSameComponents) {
  const auto algorithms = get_coarsening_algorithms();
  EXPECT_EQ(algorithms.at("clustering"), algorithms.at("basic-clustering"));

  const auto clusterers = get_clustering_algorithms();
  EXPECT_EQ(clusterers.at("hem"), clusterers.at("heavy-edge-matching"));

  for (const auto &component : contraction_components()) {
    EXPECT_EQ(get_contraction_algorithms().at(std::string(component.name)), component.id);
  }
}

TEST(CoarseningComponentsTest, ChecksStorageOnTheActualGraph) {
  Context ctx = create_default_context();
  const Graph csr = make_grid_graph(8, 8);
  const Graph compressed = compress(csr.csr_graph());

  ctx.coarsening.algorithm = CoarseningAlgorithm::SPARSIFICATION_CLUSTERING;
  auto sparsifier = factory::create_coarsener(ctx);
  EXPECT_NO_THROW(sparsifier->initialize(&csr));
  EXPECT_THROW(sparsifier->initialize(&compressed), std::invalid_argument);

  ctx.coarsening.algorithm = CoarseningAlgorithm::BASIC_CLUSTERING;
  auto basic = factory::create_coarsener(ctx);
  EXPECT_NO_THROW(basic->initialize(&compressed));
}

TEST(CoarseningComponentsTest, RejectsUnsupportedCommunityProjection) {
  Context ctx = create_default_context();
  const Graph graph = make_grid_graph(2, 2);
  std::vector<NodeID> communities(graph.n(), 0);

  for (const auto algorithm :
       {CoarseningAlgorithm::NOOP, CoarseningAlgorithm::SPARSIFICATION_CLUSTERING}) {
    ctx.coarsening.algorithm = algorithm;
    auto coarsener = factory::create_coarsener(ctx);
    coarsener->initialize(&graph);
    EXPECT_THROW(coarsener->use_communities(communities), std::invalid_argument);
  }
}

} // namespace kaminpar::shm::testing
