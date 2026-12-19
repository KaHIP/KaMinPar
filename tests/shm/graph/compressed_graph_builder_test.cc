#include <gmock/gmock.h>
#include <kaminpar-common/datastructures/static_array.h>
#include <kaminpar-shm/graph/csr_graph.h>
#include <kaminpar-shm/graph/compressed_graph_builder.h>

#include "tests/shm/graph_factories.h"

#define HIGH_DEGREE_NUM (CompressedGraph::kHighDegreeThreshold * 5)
#define TEST_ON_ALL_GRAPHS(test_function)                                                          \
  test_function(make_empty_graph(0));                                                              \
  test_function(make_empty_graph(100));                                                            \
  test_function(make_path_graph(100));                                                             \
  test_function(make_star_graph(100));                                                             \
  test_function(make_grid_graph(100, 100));                                                        \
  test_function(make_complete_bipartite_graph(100, 100));                                          \
  test_function(make_complete_graph(100));                                                         \
  test_function(make_matching_graph(100));                                                         \
  test_function(make_star_graph(HIGH_DEGREE_NUM));                                                 \
  test_function(make_complete_graph(100, [](const NodeID u, const NodeID v) {                      \
    return static_cast<EdgeWeight>(u + v);                                                         \
  }));                                                                                             \
  test_function(make_complete_bipartite_graph(100, 100, [](const NodeID u, const NodeID v) {       \
    return static_cast<EdgeWeight>(u + v);                                                         \
  }));                                                                                             \
  test_function(make_star_graph(HIGH_DEGREE_NUM, [](const NodeID u, const NodeID v) {              \
    return static_cast<EdgeWeight>(u + v);                                                         \
  }));

#define TEST_ON_ALL_GRAPHS2(test_function) test_function(make_complete_graph(5));

namespace kaminpar::shm::testing {

template <typename T> [[nodiscard]] std::span<T> to_span(StaticArray<T> &array) {
  return {array.data(), array.size()};
}

void is_correctly_compressed(const CSRGraph &graph, const CompressedGraph &compressed_graph) {
  ASSERT_EQ(graph.n(), compressed_graph.n());
  ASSERT_EQ(graph.m(), compressed_graph.m());
  EXPECT_EQ(graph.max_degree(), compressed_graph.max_degree());
  ASSERT_EQ(graph.is_node_weighted(), compressed_graph.is_node_weighted());
  ASSERT_EQ(graph.is_edge_weighted(), compressed_graph.is_edge_weighted());
  ASSERT_EQ(graph.sorted(), compressed_graph.sorted());

  std::vector<NodeID> graph_neighbours;
  std::vector<NodeID> compressed_graph_neighbours;
  for (const NodeID node : graph.nodes()) {
    ASSERT_EQ(graph.degree(node), compressed_graph.degree(node));
    ASSERT_EQ(graph.node_weight(node), compressed_graph.node_weight(node));

    graph.adjacent_nodes(node, [&](const NodeID adjacent_node) {
      graph_neighbours.push_back(adjacent_node);
    });

    compressed_graph.adjacent_nodes(node, [&](const NodeID adjacent_node) {
      compressed_graph_neighbours.push_back(adjacent_node);
    });

    EXPECT_EQ(graph_neighbours.size(), compressed_graph_neighbours.size());

    std::sort(graph_neighbours.begin(), graph_neighbours.end());
    std::sort(compressed_graph_neighbours.begin(), compressed_graph_neighbours.end());

    EXPECT_TRUE(graph_neighbours == compressed_graph_neighbours);

    graph_neighbours.clear();
    compressed_graph_neighbours.clear();
  }
}

template <typename Compressor> void test_graph_compression(Compressor &&compressor) {
  TEST_ON_ALL_GRAPHS2([&](Graph graph) {
    auto &csr_graph = graph.csr_graph();
    const auto compressed_graph = compressor(csr_graph);

    is_correctly_compressed(csr_graph, compressed_graph.compressed_graph());
  });
}

TEST(CompressedGraphBuilderTest, csr_graph_compress_test) {
  test_graph_compression([](const CSRGraph &graph) { return compress(graph); });
}

TEST(CompressedGraphBuilderTest, csr_compress_test) {
  test_graph_compression([](CSRGraph &graph) {
    return compress(
        to_span(graph.raw_nodes()),
        to_span(graph.raw_edges()),
        graph.is_node_weighted() ? to_span(graph.raw_node_weights()) : std::span<NodeWeight>(),
        graph.is_edge_weighted() ? to_span(graph.raw_edge_weights()) : std::span<EdgeWeight>()
    );
  });
}

TEST(CompressedGraphBuilderTest, parallel_csr_graph_compress_test) {
  test_graph_compression([](const CSRGraph &graph) { return parallel_compress(graph); });
}

#ifdef KAMINPAR_COMPRESSION_ADAPTIVE
TEST(CompressedGraphBuilderTest, ReusedRowsPreserveIntervalsLimitsAndEarlyExit) {
  for (const NodeID degree : {0, 1, 2, 3, 4, 17, 18, 19, 63, 64, 65, 254, 255, 256, 257}) {
    // Alternate runs and residual gaps. The last group and the last
    // interval can both end in the middle of a SIMD register.
    constexpr NodeID n = 1024;
    std::vector<EdgeID> offsets(n + 1);
    std::vector<NodeID> edges;
    for (NodeID i = 0; i < degree; ++i) {
      edges.push_back(1 + 8 * (i / 4) + (i % 4 == 3 ? 5 : i % 4));
    }
    offsets[1] = degree;
    for (NodeID u = 1, i = 0; u < n; ++u) {
      if (i < degree && edges[i] == u) {
        edges.push_back(0);
        ++i;
      }
      offsets[u + 1] = edges.size();
    }
    const auto graph = parallel_compress(offsets, edges, {}, {});
    const auto &compressed = graph.compressed_graph();
    std::vector<NodeID> expected;
    compressed.adjacent_nodes(0, [&](const NodeID v) { expected.push_back(v); });
    ASSERT_EQ(expected.size(), degree);
    compressed.with_decoded_row(0, degree, [&](const auto &row) {
      std::vector<NodeID> visited;
      row.adjacent_nodes(0, degree / 2 + 1, [&](const NodeID v) { visited.push_back(v); });
      ASSERT_EQ(visited.size(), std::min(degree, degree / 2 + 1));
      EXPECT_TRUE(std::equal(visited.begin(), visited.end(), expected.begin()));
      visited.clear();
      row.adjacent_nodes(0, [&](const NodeID v) {
        visited.push_back(v);
        return visited.size() == 17;
      });
      ASSERT_EQ(visited.size(), std::min(degree, NodeID{17}));
      EXPECT_TRUE(std::equal(visited.begin(), visited.end(), expected.begin()));
      visited.clear();
      row.adjacent_nodes(0, [&](const NodeID v, const EdgeWeight w) {
        EXPECT_EQ(w, 1);
        visited.push_back(v);
      });
      EXPECT_EQ(visited, expected);
    });
  }
}

TEST(CompressedGraphBuilderTest, AdaptiveChunkCanContainManySmallCallbackRows) {
  // The maximum degree is one, but the worker's encoded scratch buffer must
  // hold the sum of all the rows in a chunk.
  constexpr NodeID n = 300000;
  const auto graph = parallel_compress(
      n,
      n,
      [](NodeID) -> NodeID { return 1; },
      [](const NodeID u, std::span<NodeID> row) { row[0] = u ^ 1; },
      {},
      false
  );
  const auto &compressed = graph.compressed_graph();
  ASSERT_EQ(compressed.m(), n);
  for (NodeID u = 0; u < n; ++u) {
    ASSERT_EQ(compressed.degree(u), 1);
    compressed.adjacent_nodes(u, [&](const NodeID v) { EXPECT_EQ(v, u ^ 1); });
  }
}

TEST(CompressedGraphBuilderTest, AdaptiveChunkBoundariesWithEmptyRowsAndOversizedHub) {
  // Empty chunks, repeated offsets and one neighborhood larger than an entire chunk.
  constexpr NodeID n = 100000;
  constexpr NodeID hub = 12000;
  constexpr NodeID leaves = 70000;
  std::vector<EdgeID> offsets(n + 1);
  std::vector<NodeID> edges;
  for (NodeID u = 0; u < n; ++u) {
    if (u == hub) {
      for (NodeID i = leaves; i > 0; --i)
        edges.push_back(hub + i);
    } else if (u > hub && u <= hub + leaves) {
      edges.push_back(hub);
    }
    offsets[u + 1] = edges.size();
  }
  const auto graph = parallel_compress(offsets, edges, {}, {});
  const auto &compressed = graph.compressed_graph();
  ASSERT_EQ(compressed.m(), 2 * leaves);
  EXPECT_EQ(compressed.max_degree(), leaves);
  compressed.with_decoded_row(hub, leaves, [&](const auto &row) {
    // Cross a part boundary, stop early, then revisit the complete hub.
    constexpr NodeID stop = CompressedGraph::kHighDegreePartLength + 1;
    NodeID seen = 0;
    row.adjacent_nodes(hub, leaves / 2 + 1, [&](const NodeID v) {
      ++seen;
      EXPECT_EQ(v, hub + seen);
      return seen == stop;
    });
    ASSERT_EQ(seen, stop);
    seen = 0;
    row.adjacent_nodes(hub, [&](const NodeID v, const EdgeWeight w) {
      ++seen;
      EXPECT_EQ(v, hub + seen);
      EXPECT_EQ(w, 1);
    });
    EXPECT_EQ(seen, leaves);
  });
  for (NodeID u = 0; u < n; ++u) {
    ASSERT_EQ(compressed.degree(u), offsets[u + 1] - offsets[u]);
    NodeID i = 0;
    compressed.adjacent_nodes(u, [&](const NodeID v) {
      ++i;
      EXPECT_EQ(v, u == hub ? hub + i : hub);
    });
    ASSERT_EQ(i, compressed.degree(u));
  }
}
#endif

TEST(CompressedGraphBuilderTest, parallel_csr_compress_test) {
  test_graph_compression([](CSRGraph &graph) {
    return parallel_compress(
        to_span(graph.raw_nodes()),
        to_span(graph.raw_edges()),
        graph.is_node_weighted() ? to_span(graph.raw_node_weights()) : std::span<NodeWeight>(),
        graph.is_edge_weighted() ? to_span(graph.raw_edge_weights()) : std::span<EdgeWeight>()
    );
  });
}

TEST(CompressedGraphBuilderTest, compressed_graph_builder_test) {
  test_graph_compression([](const CSRGraph &graph) {
    const bool store_node_weights = graph.is_node_weighted();
    const bool store_edge_weights = graph.is_edge_weighted();

    CompressedGraphBuilder builder(
        graph.n(), graph.m(), store_node_weights, store_edge_weights, graph.sorted()
    );

    std::vector<std::pair<NodeID, EdgeWeight>> neighbourhood;
    neighbourhood.reserve(graph.max_degree());

    for (const NodeID u : graph.nodes()) {
      graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
        neighbourhood.emplace_back(v, w);
      });

      builder.add_node(neighbourhood);
      if (store_node_weights) {
        builder.add_node_weight(u, graph.node_weight(u));
      }

      neighbourhood.clear();
    }

    return builder.build();
  });
}

TEST(CompressedGraphBuilderTest, two_pass_parallel_compressed_graph_builder_test) {
  test_graph_compression([](const CSRGraph &graph) {
    const bool store_node_weights = graph.is_node_weighted();
    const bool store_edge_weights = graph.is_edge_weighted();

    ParallelCompressedGraphBuilder builder(
        graph.n(), graph.m(), store_node_weights, store_edge_weights, graph.sorted()
    );

    std::vector<std::pair<NodeID, EdgeWeight>> neighbourhood;
    neighbourhood.reserve(graph.max_degree());

    for (const NodeID u : graph.nodes()) {
      graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
        neighbourhood.emplace_back(v, w);
      });

      builder.register_neighborhood(u, neighbourhood);
      neighbourhood.clear();
    }

    builder.compute_offsets();

    for (const NodeID u : graph.nodes()) {
      graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
        neighbourhood.emplace_back(v, w);
      });

      builder.add_neighborhood(u, neighbourhood);
      if (store_node_weights) {
        builder.add_node_weight(u, graph.node_weight(u));
      }

      neighbourhood.clear();
    }

    return builder.build();
  });
}

TEST(CompressedGraphBuilderTest, single_pass_parallel_compressed_graph_builder_test) {
  test_graph_compression([](const CSRGraph &graph) {
    StaticArray<NodeWeight> node_weights;
    if (graph.is_node_weighted()) {
      node_weights.resize(graph.n(), static_array::noinit);

      tbb::parallel_for<NodeID>(0, graph.n(), [&](const NodeID u) {
        node_weights[u] = graph.node_weight(u);
      });
    }

    const auto fetch_degree = [&](const NodeID u) {
      return graph.degree(u);
    };

    if (graph.is_edge_weighted()) {
      using Edge = std::pair<NodeID, EdgeWeight>;
      const auto fetch_neighborhood = [&](const NodeID u, std::span<Edge> neighborhood) {
        NodeID i = 0;
        graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
          neighborhood[i++] = {v, w};
        });
      };

      return parallel_compress_weighted(
          graph.n(),
          graph.m(),
          fetch_degree,
          fetch_neighborhood,
          std::move(node_weights),
          graph.sorted()
      );
    } else {
      const auto fetch_neighborhood = [&](const NodeID u, std::span<NodeID> neighborhood) {
        NodeID i = 0;
        graph.adjacent_nodes(u, [&](const NodeID v) { neighborhood[i++] = v; });
      };

      return parallel_compress(
          graph.n(),
          graph.m(),
          fetch_degree,
          fetch_neighborhood,
          std::move(node_weights),
          graph.sorted()
      );
    }
  });
}

} // namespace kaminpar::shm::testing
