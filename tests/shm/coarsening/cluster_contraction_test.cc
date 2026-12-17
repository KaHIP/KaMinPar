#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include <tbb/task_arena.h>

#include "tests/shm/graph_factories.h"
#include "tests/shm/graph_helpers.h"
#include "tests/shm/matchers.h"

#include "kaminpar-shm/coarsening/contraction/cluster_contraction.h"
#include "kaminpar-shm/component_selection.h"
#include "kaminpar-shm/graph/permutator.h"
#include "kaminpar-shm/graph/subgraph_extractor.h"

#include "kaminpar-common/datastructures/static_array.h"

using ::testing::AllOf;
using ::testing::Ge;
using ::testing::Gt;
using ::testing::Le;
using ::testing::Lt;
using ::testing::UnorderedElementsAre;

namespace kaminpar::shm::testing {

TEST(ClusterContractionTest, ContractingToSingleNodeWorks) {
  static constexpr auto GRID_LENGTH{2};
  Graph graph = make_grid_graph(GRID_LENGTH, GRID_LENGTH);

  for (const NodeID cluster : {0, 1, 2, 3}) {
    StaticArray<NodeID> clustering =
        static_array::create<NodeID>({cluster, cluster, cluster, cluster});
    auto coarsened = selection::contract_clustering(
        graph,
        std::move(clustering),
        {
            .algorithm = ContractionAlgorithm::BUFFERED,
            .unbuffered_implementation = ContractionImplementation::SINGLE_PHASE,
            .edge_buffer_fill_fraction = 1,
        }
    );

    const auto &c_graph = coarsened->get();
    EXPECT_THAT(c_graph.n(), 1);
    EXPECT_THAT(c_graph.m(), 0);
    EXPECT_THAT(c_graph.csr_graph().node_weight(0), graph.total_node_weight());
  }
}

TEST(ClusterContractionTest, ContractingToSingletonsWorks) {
  static constexpr auto GRID_LENGTH{2};
  Graph graph = make_grid_graph(GRID_LENGTH, GRID_LENGTH);
  change_node_weight(graph, 0, 1);
  change_node_weight(graph, 1, 2);
  change_node_weight(graph, 2, 3);
  change_node_weight(graph, 3, 4);
  graph.csr_graph().update_total_node_weight();

  StaticArray<NodeID> clustering = static_array::create<NodeID>({0, 1, 2, 3});
  auto coarsened = selection::contract_clustering(
      graph,
      std::move(clustering),
      {
          .algorithm = ContractionAlgorithm::BUFFERED,
          .unbuffered_implementation = ContractionImplementation::SINGLE_PHASE,
          .edge_buffer_fill_fraction = 1,
      }
  );

  const auto &c_graph = coarsened->get();
  EXPECT_THAT(c_graph.n(), graph.n());
  EXPECT_THAT(c_graph.m(), graph.m());
  EXPECT_THAT(c_graph.total_node_weight(), graph.total_node_weight());
  EXPECT_THAT(c_graph.total_edge_weight(), graph.total_edge_weight());

  EXPECT_THAT(c_graph, HasEdgeWithWeightedEndpoints(1, 2));
  EXPECT_THAT(c_graph, HasEdgeWithWeightedEndpoints(1, 3));
  EXPECT_THAT(c_graph, HasEdgeWithWeightedEndpoints(2, 4));
  EXPECT_THAT(c_graph, HasEdgeWithWeightedEndpoints(3, 4));
}

TEST(ClusterContractionTest, TwoPhaseDirectAddressingHandlesLargestKeyAndSecondPass) {
  // At exactly 2^16 coarse vertices the last ID still fits in a 16-bit slot.
  // The center also exceeds the degree limit of the first phase.
  constexpr NodeID kLast = std::numeric_limits<std::uint16_t>::max();
  constexpr NodeID kCenter = 1;
  GraphBuilder builder(kLast + 1, 2 * kLast);
  for (NodeID u = 0; u <= kLast; ++u) {
    builder.new_node();
    if (u == kCenter) {
      for (NodeID v = 0; v <= kLast; ++v) {
        if (v != kCenter) {
          builder.new_edge(v, v == kLast ? 2 : 1);
        }
      }
    } else {
      builder.new_edge(kCenter, u == kLast ? 2 : 1);
    }
  }
  Graph graph = builder.build();
  tbb::task_arena(1).execute([&] {
    StaticArray<NodeID> clustering(graph.n());
    std::iota(clustering.begin(), clustering.end(), 0);
    auto coarsened = selection::contract_clustering(
        graph,
        std::move(clustering),
        {
            .algorithm = ContractionAlgorithm::UNBUFFERED,
            .unbuffered_implementation = ContractionImplementation::TWO_PHASE,
            .edge_buffer_fill_fraction = 1,
        }
    );
    const auto &coarse = coarsened->get().csr_graph();
    ASSERT_EQ(coarse.n(), graph.n());
    ASSERT_EQ(coarse.m(), graph.m());
    std::vector<BlockID> ids(coarse.n()), mapping(graph.n());
    std::iota(ids.begin(), ids.end(), 0);
    coarsened->project_up(ids, mapping);
    EXPECT_EQ(coarse.degree(mapping[kCenter]), kLast);
    EXPECT_EQ(coarse.degree(mapping[kLast]), 1);
    coarse.adjacent_nodes(mapping[kLast], [&](const NodeID v, const EdgeWeight w) {
      EXPECT_EQ(v, mapping[kCenter]);
      EXPECT_EQ(w, 2);
    });
    EXPECT_EQ(coarse.total_edge_weight(), graph.total_edge_weight());
  });
}

TEST(ClusterContractionTest, TwoPhaseAggregatesHighVolumeClustersWithFewDistinctNeighbors) {
  // Two clusters exceed 2^18 input arcs but have only one or two coarse
  // neighbors. A third, smaller cluster is processed by the first phase.
  constexpr NodeID kLeft = 320;
  constexpr NodeID kRight = 1024;
  constexpr NodeID kSplit = 896;
  constexpr NodeID kN = kLeft + kRight;
  GraphBuilder builder(kN, 2 * kLeft * kRight);
  for (NodeID u = 0; u < kLeft; ++u) {
    builder.new_node(2);
    for (NodeID v = 0; v < kRight; ++v) {
      builder.new_edge(kLeft + v, v < kSplit ? 2 : 5);
    }
  }
  for (NodeID v = 0; v < kRight; ++v) {
    builder.new_node(3);
    for (NodeID u = 0; u < kLeft; ++u) {
      builder.new_edge(u, v < kSplit ? 2 : 5);
    }
  }
  Graph graph = builder.build();
  tbb::task_arena(4).execute([&] {
    StaticArray<NodeID> clustering(kN);
    for (NodeID u = 0; u < kN; ++u) {
      clustering[u] = u < kLeft ? 0 : (u < kLeft + kSplit ? kLeft : kLeft + kSplit);
    }
    auto coarse_graph = selection::contract_clustering(
        graph,
        std::move(clustering),
        {
            .algorithm = ContractionAlgorithm::UNBUFFERED,
            .unbuffered_implementation = ContractionImplementation::TWO_PHASE,
            .edge_buffer_fill_fraction = 1,
        }
    );
    const auto &coarse = coarse_graph->get().csr_graph();
    ASSERT_EQ(coarse.n(), 3u);
    ASSERT_EQ(coarse.m(), 4u);
    std::vector<BlockID> ids{0, 1, 2}, mapping(kN);
    coarse_graph->project_up(ids, mapping);
    const NodeID x = mapping[0];
    const NodeID y = mapping[kLeft];
    const NodeID z = mapping[kLeft + kSplit];
    ASSERT_THAT((std::vector<NodeID>{x, y, z}), UnorderedElementsAre(0, 1, 2));
    for (NodeID u = 0; u < kN; ++u) {
      EXPECT_EQ(mapping[u], u < kLeft ? x : (u < kLeft + kSplit ? y : z));
    }
    EXPECT_EQ(coarse.node_weight(x), 2 * kLeft);
    EXPECT_EQ(coarse.node_weight(y), 3 * kSplit);
    EXPECT_EQ(coarse.node_weight(z), 3 * (kRight - kSplit));
    EXPECT_EQ(coarse.degree(x), 2u);
    EXPECT_EQ(coarse.degree(y), 1u);
    EXPECT_EQ(coarse.degree(z), 1u);
    for (const NodeID u : coarse.nodes()) {
      std::vector<NodeID> neighbors;
      coarse.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
        neighbors.push_back(v);
        EXPECT_EQ(w, u == y || v == y ? 2 * kLeft * kSplit : 5 * kLeft * (kRight - kSplit));
      });
      if (u == x) {
        EXPECT_THAT(neighbors, UnorderedElementsAre(y, z));
      } else {
        EXPECT_THAT(neighbors, UnorderedElementsAre(x));
      }
    }
  });
}

TEST(ClusterContractionTest, ContractingAllNodesButOneWorks) {
  static constexpr auto GRID_LENGTH = 2;
  Graph graph = make_grid_graph(GRID_LENGTH, GRID_LENGTH);

  // 0--1
  // |  |
  // 2--3
  StaticArray<NodeID> clustering = static_array::create<NodeID>({0, 1, 1, 1});
  auto coarsened = selection::contract_clustering(
      graph,
      std::move(clustering),
      {
          .algorithm = ContractionAlgorithm::BUFFERED,
          .unbuffered_implementation = ContractionImplementation::SINGLE_PHASE,
          .edge_buffer_fill_fraction = 1,
      }
  );

  const auto &c_graph = coarsened->get();
  EXPECT_THAT(c_graph.n(), 2);
  EXPECT_THAT(c_graph.m(), 2); // one undirected edge
  EXPECT_THAT(c_graph.total_node_weight(), graph.total_node_weight());
  EXPECT_THAT(c_graph.total_edge_weight(), 2 * 2);
  EXPECT_THAT(c_graph, HasEdgeWithWeightedEndpoints(1, 3));
}

TEST(ClusterContractionTest, ContractingGridHorizontallyWorks) {
  Graph graph = make_grid_graph(2, 4); // two rows, 4 columns, organized row by row
  change_node_weight(graph, 0, 1);
  change_node_weight(graph, 1, 2);
  change_node_weight(graph, 2, 3);
  change_node_weight(graph, 3, 4);
  change_node_weight(graph, 4, 10);
  change_node_weight(graph, 5, 20);
  change_node_weight(graph, 6, 30);
  change_node_weight(graph, 7, 40);
  graph.csr_graph().update_total_node_weight();

  StaticArray<NodeID> clustering = static_array::create<NodeID>({0, 1, 2, 3, 0, 1, 2, 3});
  auto coarsened = selection::contract_clustering(
      graph,
      std::move(clustering),
      {
          .algorithm = ContractionAlgorithm::BUFFERED,
          .unbuffered_implementation = ContractionImplementation::SINGLE_PHASE,
          .edge_buffer_fill_fraction = 1,
      }
  );

  const auto &c_graph = coarsened->get();
  const auto &raw_c_graph = *dynamic_cast<const CSRGraph *>(c_graph.underlying_graph());
  EXPECT_THAT(raw_c_graph.n(), 4);
  EXPECT_THAT(raw_c_graph.m(), 2 * 3);
  EXPECT_THAT(raw_c_graph.raw_node_weights(), UnorderedElementsAre(11, 22, 33, 44));
  EXPECT_THAT(raw_c_graph.total_node_weight(), graph.total_node_weight());
  EXPECT_THAT(raw_c_graph.total_edge_weight(), 4 * 3);
  EXPECT_THAT(c_graph, HasEdgeWithWeightedEndpoints(11, 22));
  EXPECT_THAT(c_graph, HasEdgeWithWeightedEndpoints(22, 33));
  EXPECT_THAT(c_graph, HasEdgeWithWeightedEndpoints(33, 44));
}

TEST(ClusterContractionTest, ContractingGridVerticallyWorks) {
  Graph graph = make_grid_graph(4, 2); // four columns, two rows, organized row by row
  change_node_weight(graph, 0, 1);
  change_node_weight(graph, 1, 10);
  change_node_weight(graph, 2, 2);
  change_node_weight(graph, 3, 20);
  change_node_weight(graph, 4, 3);
  change_node_weight(graph, 5, 30);
  change_node_weight(graph, 6, 4);
  change_node_weight(graph, 7, 40);
  graph.csr_graph().update_total_node_weight();

  StaticArray<NodeID> clustering = static_array::create<NodeID>({0, 0, 2, 2, 4, 4, 6, 6});
  auto coarsened = selection::contract_clustering(
      graph,
      std::move(clustering),
      {
          .algorithm = ContractionAlgorithm::BUFFERED,
          .unbuffered_implementation = ContractionImplementation::SINGLE_PHASE,
          .edge_buffer_fill_fraction = 1,
      }
  );

  const auto &c_graph = coarsened->get();
  const auto &raw_c_graph = *dynamic_cast<const CSRGraph *>(c_graph.underlying_graph());
  EXPECT_THAT(raw_c_graph.n(), 4);
  EXPECT_THAT(raw_c_graph.m(), 2 * 3);
  EXPECT_THAT(raw_c_graph.raw_node_weights(), UnorderedElementsAre(11, 22, 33, 44));
  EXPECT_THAT(raw_c_graph.total_node_weight(), graph.total_node_weight());
  EXPECT_THAT(raw_c_graph.total_edge_weight(), 4 * 3);
  EXPECT_THAT(c_graph, HasEdgeWithWeightedEndpoints(11, 22));
  EXPECT_THAT(c_graph, HasEdgeWithWeightedEndpoints(22, 33));
  EXPECT_THAT(c_graph, HasEdgeWithWeightedEndpoints(33, 44));
}

//
// Pseudo-sorting the nodes of a graph by degree
//

TEST(GraphPermutationTest, PermutationByNodeDegreeIsCorrect) {
  // 5 3
  //   |
  // 1-2-0
  //   |/
  //   4
  const StaticArray<EdgeID> nodes = static_array::create<EdgeID>({0, 2, 3, 7, 8, 10, 10});

  const auto permutations = graph::compute_node_permutation_by_degree_buckets(nodes);
  const auto &permutation = permutations.old_to_new;
  EXPECT_THAT(permutation[0], AllOf(Ge(2), Le(3)));
  EXPECT_THAT(permutation[1], AllOf(Ge(0), Le(1)));
  EXPECT_EQ(permutation[2], 4);
  EXPECT_THAT(permutation[3], AllOf(Ge(0), Le(1)));
  EXPECT_THAT(permutation[4], AllOf(Ge(2), Le(3)));
  EXPECT_EQ(permutation[5], 5);
}

TEST(GraphPermutationTest, MovingIsolatedNodesToBackWorks) {
  // node 0 1 2 3 4 5 6 7 8 9 10
  // deg  0 0 1 1 1 0 0 1 1 0 0
  const StaticArray<EdgeID> nodes =
      static_array::create<EdgeID>({0, 0, 0, 1, 2, 3, 3, 3, 4, 5, 5, 5});
  const auto permutations = graph::compute_node_permutation_by_degree_buckets(nodes);
  const auto &permutation = permutations.old_to_new;

  EXPECT_GE(permutation[0], 5);
  EXPECT_GE(permutation[1], 5);
  EXPECT_LE(permutation[2], 4);
  EXPECT_LE(permutation[3], 4);
  EXPECT_LE(permutation[4], 4);
  EXPECT_GE(permutation[5], 5);
  EXPECT_GE(permutation[6], 5);
  EXPECT_LE(permutation[7], 4);
  EXPECT_LE(permutation[8], 4);
  EXPECT_GE(permutation[9], 5);
  EXPECT_GE(permutation[10], 5);
}

//
// Preprocessing
//

TEST(
    PreprocessingTest, PreprocessingFacadeRemovesIsolatedNodesAndAdaptsEpsilonFromUnweightedGraph
) {
  /* 0
   * 1--2--3        *--*--*
   * 4  5  6    --> *
   * |              |
   * 7--8  9        *--*--*
   * 10    11
   */
  Graph graph = make_graph({0, 0, 1, 3, 4, 5, 5, 5, 7, 8, 8, 8, 8}, {2, 1, 3, 2, 7, 4, 8, 7});
  graph = graph::rearrange_by_degree_buckets(*dynamic_cast<CSRGraph *>(graph.underlying_graph()));
  graph.csr_graph().remove_isolated_nodes(graph::count_isolated_nodes(graph));

  EXPECT_EQ(graph.n(), 6);
  EXPECT_EQ(graph.m(), 8);
  for (const NodeID v : (*dynamic_cast<CSRGraph *>(graph.underlying_graph())).raw_edges()) {
    EXPECT_LT(v, 7);
  }
}

//
// Sequential graph extraction
//
TEST(SequentialGraphExtraction, SimpleSequentialBipartitionExtractionWorks) {
  // 0--1--2     block 0
  //-|--|--
  // 3--4--5     block 1
  const Graph graph = make_graph({0, 2, 5, 6, 8, 11, 12}, {1, 3, 0, 4, 2, 1, 0, 4, 3, 1, 5, 4});
  PartitionedGraph p_graph = make_p_graph(graph, 2, {0, 0, 0, 1, 1, 1});

  graph::SubgraphMemory memory(p_graph);
  graph::SubgraphMemoryStartPosition position;
  graph::TemporarySubgraphMemory buffer;
  const auto [subgraphs, positions] =
      graph::extract_subgraphs_sequential(p_graph, {1, 1}, position, memory, buffer);

  for (const auto &subgraph : subgraphs) {
    EXPECT_EQ(subgraph.n(), 3);
    EXPECT_EQ(subgraph.m(), 4);
    EXPECT_THAT(degrees(subgraph), UnorderedElementsAre(1, 1, 2));
  }

  EXPECT_EQ(positions[0].nodes_start_pos, 0);
  EXPECT_EQ(positions[0].edges_start_pos, 0);
  EXPECT_EQ(positions[1].nodes_start_pos, 4);
  EXPECT_EQ(positions[1].edges_start_pos, 4);
}
} // namespace kaminpar::shm::testing
