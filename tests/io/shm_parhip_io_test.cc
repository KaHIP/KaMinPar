/*******************************************************************************
 * @file:   shm_parhip_io_test.cc
 * @brief:  Unit tests for shared-memory ParHiP graph IO.
 ******************************************************************************/
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "kaminpar-io/graph_compression_binary.h"
#include "kaminpar-io/kaminpar_io.h"
#include "kaminpar-io/parhip_parser.h"
#include "kaminpar-io/storage_selection.h"
#include "kaminpar-io/util/binary_util.h"
#include "tests/io/shm_io_helpers.h"

#include "kaminpar-shm/graph/compressed_graph_builder.h"

namespace kaminpar::shm::testing {
namespace {

using ::testing::ElementsAreArray;
using ::testing::Eq;
using namespace io_helpers;

std::uint64_t parhip_version(
    const bool has_node_weights,
    const bool has_edge_weights,
    const bool has_64_bit_edge_id = sizeof(EdgeID) == 8,
    const bool has_64_bit_node_id = sizeof(NodeID) == 8,
    const bool has_64_bit_node_weight = sizeof(NodeWeight) == 8,
    const bool has_64_bit_edge_weight = sizeof(EdgeWeight) == 8
) {
  const auto make_flag = [](const bool flag, const std::uint64_t shift) {
    return static_cast<std::uint64_t>(flag ? 0 : 1) << shift;
  };
  return make_flag(has_64_bit_edge_weight, 5) | make_flag(has_64_bit_node_weight, 4) |
         make_flag(has_64_bit_node_id, 3) | make_flag(has_64_bit_edge_id, 2) |
         make_flag(has_node_weights, 1) | make_flag(has_edge_weights, 0);
}

template <
    typename FileEdgeID,
    typename FileNodeID,
    typename FileNodeWeight,
    typename FileEdgeWeight>
void write_direct_parhip_as(const std::string &filename, const GraphSnapshot &snapshot) {
  std::ofstream out(filename, std::ios::binary);
  write_binary<std::uint64_t>(
      out,
      parhip_version(
          snapshot.node_weighted,
          snapshot.edge_weighted,
          sizeof(FileEdgeID) == 8,
          sizeof(FileNodeID) == 8,
          sizeof(FileNodeWeight) == 8,
          sizeof(FileEdgeWeight) == 8
      )
  );
  write_binary<std::uint64_t>(out, snapshot.n);
  write_binary<std::uint64_t>(out, snapshot.m);

  const std::uint64_t nodes_offset_base =
      3 * sizeof(std::uint64_t) + (snapshot.n + 1) * sizeof(FileEdgeID);
  std::uint64_t cur_edge = 0;
  for (NodeID u = 0; u < snapshot.n; ++u) {
    write_binary<FileEdgeID>(
        out, static_cast<FileEdgeID>(nodes_offset_base + cur_edge * sizeof(FileNodeID))
    );
    cur_edge += snapshot.adjacency[u].size();
  }
  write_binary<FileEdgeID>(
      out, static_cast<FileEdgeID>(nodes_offset_base + cur_edge * sizeof(FileNodeID))
  );

  for (const auto &adjacency : snapshot.adjacency) {
    for (const Edge edge : adjacency) {
      write_binary<FileNodeID>(out, static_cast<FileNodeID>(edge.target));
    }
  }
  if (snapshot.node_weighted) {
    for (const NodeWeight weight : snapshot.node_weights) {
      write_binary<FileNodeWeight>(out, static_cast<FileNodeWeight>(weight));
    }
  }
  if (snapshot.edge_weighted) {
    for (const auto &adjacency : snapshot.adjacency) {
      for (const Edge edge : adjacency) {
        write_binary<FileEdgeWeight>(out, static_cast<FileEdgeWeight>(edge.weight));
      }
    }
  }
}

void write_direct_parhip(const std::string &filename, const GraphSnapshot &snapshot) {
  write_direct_parhip_as<EdgeID, NodeID, NodeWeight, EdgeWeight>(filename, snapshot);
}

void expect_parhip_rejected(const std::string &filename) {
  EXPECT_FALSE(io::read_graph_auto(filename, io::GraphFileFormat::PARHIP));
  EXPECT_FALSE(
      io::read_graph_auto(
          filename, io::GraphFileFormat::PARHIP, io::GraphStoragePolicy::REQUIRE_COMPRESSION
      )
  );
  for (const bool compress : {false, true}) {
    for (const NodeOrdering ordering :
         {NodeOrdering::NATURAL, NodeOrdering::EXTERNAL_DEGREE_BUCKETS}) {
      SCOPED_TRACE(compress);
      EXPECT_FALSE(io::parhip::read_graph(filename, compress, ordering));
    }
  }
  for (const auto order : {io::CompressionOrder::SHINGLE, io::CompressionOrder::BFS}) {
    EXPECT_FALSE(io::parhip::read_compressed_graph(filename, order));
  }
}

void expect_parhip_read_variants(const std::string &filename, const GraphSnapshot &expected) {
  const auto automatic = io::read_graph_auto(filename, io::GraphFileFormat::PARHIP);
  ASSERT_TRUE(automatic);
  EXPECT_FALSE(automatic->is_compressed());
  expect_graph_eq(*automatic, expected);

  auto used_order = io::CompressionOrder::SHINGLE;
  const auto compressed = io::read_graph_auto(
      filename,
      io::GraphFileFormat::PARHIP,
      io::GraphStoragePolicy::REQUIRE_COMPRESSION,
      &used_order
  );
  ASSERT_TRUE(compressed);
  EXPECT_TRUE(compressed->is_compressed());
  EXPECT_EQ(used_order, io::CompressionOrder::INPUT);
  expect_graph_eq(*compressed, expected);

  for (const bool compress : {false, true}) {
    for (const NodeOrdering ordering :
         {NodeOrdering::NATURAL, NodeOrdering::EXTERNAL_DEGREE_BUCKETS}) {
      SCOPED_TRACE(compress);
      const auto graph = io::parhip::read_graph(filename, compress, ordering);
      ASSERT_TRUE(graph);
      if (ordering == NodeOrdering::EXTERNAL_DEGREE_BUCKETS) {
        expect_graph_eq_by_unique_node_weight(*graph, expected);
      } else {
        expect_graph_eq(*graph, expected);
      }
    }
  }
  for (const auto order : {io::CompressionOrder::SHINGLE, io::CompressionOrder::BFS}) {
    const auto graph = io::parhip::read_compressed_graph(filename, order);
    ASSERT_TRUE(graph);
    expect_graph_eq_by_unique_node_weight(*graph, expected);
  }
}

} // namespace

TEST(ShmParhipIOTest, direct_fixtures_read_as_csr_and_compressed) {
  const std::vector<GraphSnapshot> snapshots = {
      rgg16_snapshot(false, false),
      rgg16_snapshot(true, false),
      rgg16_snapshot(false, true),
      rgg16_snapshot(true, true),
  };

  for (const GraphSnapshot &expected : snapshots) {
    TempFile file(".parhip");
    write_direct_parhip(file.string(), expected);

    for (const bool compress : {false, true}) {
      for (const NodeOrdering ordering :
           {NodeOrdering::NATURAL, NodeOrdering::IMPLICIT_DEGREE_BUCKETS}) {
        SCOPED_TRACE(compress);
        const auto graph = io::parhip::read_graph(file.string(), compress, ordering);
        ASSERT_TRUE(graph);
        EXPECT_EQ(graph->is_compressed(), compress);
        EXPECT_EQ(graph->sorted(), ordering == NodeOrdering::IMPLICIT_DEGREE_BUCKETS);
        expect_graph_eq(*graph, expected);
      }
    }
  }
}

TEST(ShmParhipIOTest, automatic_storage_distinguishes_local_and_dispersed_bicliques) {
  // Generate virtual bicliques without allocating the graph.
  const auto choose = [](const NodeID n, const NodeID opposite_side, const bool regular) {
    const auto degree = [&](const NodeID u) -> EdgeID {
      return regular ? 32 : ((u & 64) ? 4 : 64);
    };
    const auto range = [&](const NodeID u) {
      const EdgeID first = static_cast<EdgeID>(u) * 64;
      return std::pair{first, first + degree(u)};
    };
    return io::choose_compression_order(
        n, (regular ? 32u : 34u) * n, range, [&](const EdgeID e) -> NodeID {
          const auto u = static_cast<NodeID>(e / 64);
          return ((u ^ opposite_side) & ~(static_cast<NodeID>(degree(u)) - 1)) + e % 64;
        }
    );
  };
  constexpr NodeID n = 1u << 23;
  EXPECT_EQ(choose(n, 128, false), io::CompressionOrder::INPUT);
  EXPECT_EQ(choose(n, n / 2, false), io::CompressionOrder::SHINGLE);
  EXPECT_EQ(choose(n, n / 2, true), io::CompressionOrder::BFS);
  EXPECT_EQ(choose(1u << 19, 1u << 18, false), io::CompressionOrder::INPUT);
}

TEST(ShmParhipIOTest, mapped_probe_can_stop_before_fetching_distant_rows) {
  constexpr NodeID n = 1u << 23;
  unsigned rows = 0;
  const auto order = io::choose_compression_order(
      n,
      32u * n,
      [&](const NodeID u) {
        ++rows;
        return std::pair<EdgeID, EdgeID>{32u * u, 32u * u + 32};
      },
      [&](const EdgeID e) -> NodeID { return (e / 32) ^ (n / 2); },
      [] { return true; }
  );
  EXPECT_EQ(order, io::CompressionOrder::INPUT);
  EXPECT_EQ(rows, 8u);
}

TEST(ShmParhipIOTest, binary_reader_reads_unaligned_scalars) {
  TempFile file(".bin");
  constexpr std::uint64_t expected = 0x0123456789abcdefull;
  {
    std::ofstream out(file.string(), std::ios::binary);
    write_binary<std::uint8_t>(out, 0xff);
    write_binary<std::uint64_t>(out, expected);
  }

  const kaminpar::io::BinaryReader reader(file.string());
  EXPECT_EQ(reader.read<std::uint64_t>(1), expected);
}

TEST(ShmParhipIOTest, external_degree_bucket_read_preserves_weight_identified_graph) {
  const GraphSnapshot expected = weighted_test_snapshot();
  TempFile file(".parhip");
  write_direct_parhip(file.string(), expected);

  for (const bool compress : {false, true}) {
    SCOPED_TRACE(compress);
    const auto graph =
        io::parhip::read_graph(file.string(), compress, NodeOrdering::EXTERNAL_DEGREE_BUCKETS);
    ASSERT_TRUE(graph);
    EXPECT_EQ(graph->is_compressed(), compress);
    EXPECT_TRUE(graph->sorted());
    expect_graph_eq_by_unique_node_weight(*graph, expected);
  }
}

TEST(ShmParhipIOTest, fallback_requires_both_isolates_and_concentrated_degree) {
  // 512 leaves make exactly half the arcs incident to one hub. With 540
  // vertices, exactly one twentieth of the vertices are isolated.
  for (const NodeID n : {539u, 540u}) {
    for (const bool extra_edge : {false, true}) {
      GraphSnapshot input;
      input.n = n;
      input.m = 1024;
      input.adjacency.resize(n);
      for (NodeID u = 1; u <= 512; ++u) {
        input.adjacency[0].push_back({u, 1});
        input.adjacency[u].push_back({0, 1});
      }
      if (extra_edge) {
        input.adjacency[1].push_back({2, 1});
        input.adjacency[2].push_back({1, 1});
        input.m += 2;
      }
      EXPECT_EQ(
          io::use_degree_bucket_fallback(
              n, input.m, [&](NodeID u) -> EdgeID { return input.adjacency[u].size(); }
          ),
          n == 540 && !extra_edge
      );
      for (const auto format : {io::GraphFileFormat::METIS, io::GraphFileFormat::PARHIP}) {
        TempFile file;
        io::write_graph(file.string(), format, make_graph(input));
        const auto graph = io::read_graph_auto(file.string(), format);
        ASSERT_TRUE(graph);
        EXPECT_FALSE(graph->is_compressed());
      }
    }
  }
}

TEST(ShmParhipIOTest, compression_order_preserves_weights_and_original_ids) {
  const GraphSnapshot expected = weighted_test_snapshot();
  for (const auto format :
       {io::GraphFileFormat::PARHIP,
        io::GraphFileFormat::METIS,
        io::GraphFileFormat::METIS_PARALLEL}) {
    TempFile file;
    io::write_graph(file.string(), format, make_graph(expected));
    for (const auto order : {io::CompressionOrder::SHINGLE, io::CompressionOrder::BFS}) {
      auto graph = io::read_compressed_graph(file.string(), format, order);
      ASSERT_TRUE(graph);
      EXPECT_FALSE(graph->sorted());
      expect_graph_eq_by_unique_node_weight(*graph, expected);
      const auto &compressed = graph->compressed_graph();
      for (NodeID u = 0; u < expected.n; ++u) {
        EXPECT_EQ(
            compressed.node_weight(compressed.map_original_node(u)), expected.node_weights[u]
        );
      }
    }
  }
}

TEST(ShmParhipIOTest, wide_frontier_and_shingle_ties_match_serial_orders) {
  // A wide, reversed first frontier. Each child has two possible parents.
  // A final component and an isolate exercise the restart and empty-row cases.
  constexpr NodeID width = 9000;
  GraphSnapshot input;
  input.n = 2 * width + 4;
  input.adjacency.resize(input.n);
  const auto connect = [&](const NodeID u, const NodeID v) {
    input.adjacency[u].push_back({v, 1});
    input.adjacency[v].push_back({u, 1});
    input.m += 2;
  };
  for (NodeID i = 0; i < width; ++i) {
    connect(0, width - i);
    connect(i + 1, width + i + 1);
    connect(i + 1, width + 1 + (i + 1) % width);
  }
  connect(2 * width + 1, 2 * width + 2);
  TempFile file(".parhip");
  write_direct_parhip(file.string(), input);
  for (const auto order : {io::CompressionOrder::SHINGLE, io::CompressionOrder::BFS}) {
    std::vector<NodeID> serial;
    if (order == io::CompressionOrder::SHINGLE) {
      std::vector<NodeID> keys(input.n, kInvalidNodeID);
      for (NodeID u = 0; u < input.n; ++u) {
        serial.push_back(u);
        for (const auto edge : input.adjacency[u]) {
          keys[u] = std::min(keys[u], edge.target);
        }
      }
      std::stable_sort(serial.begin(), serial.end(), [&](NodeID u, NodeID v) {
        return keys[u] < keys[v];
      });
    } else {
      std::vector<bool> seen(input.n);
      for (NodeID root = 0; root < input.n; ++root) {
        if (seen[root]) {
          continue;
        }
        auto head = serial.size();
        serial.push_back(root);
        seen[root] = true;
        for (; head < serial.size(); ++head) {
          for (const auto edge : input.adjacency[serial[head]]) {
            if (!seen[edge.target]) {
              seen[edge.target] = true;
              serial.push_back(edge.target);
            }
          }
        }
      }
    }
    const auto graph = io::read_compressed_graph(file.string(), io::GraphFileFormat::PARHIP, order);
    ASSERT_TRUE(graph);
    for (NodeID i = 0; i < input.n; ++i) {
      ASSERT_EQ(graph->compressed_graph().map_original_node(serial[i]), i);
    }
  }
}

TEST(ShmParhipIOTest, readers_convert_parhip_integer_widths) {
  const GraphSnapshot expected = weighted_test_snapshot();

  {
    TempFile file(".parhip");
    write_direct_parhip_as<std::uint32_t, std::uint32_t, std::int32_t, std::int32_t>(
        file.string(), expected
    );
    expect_parhip_read_variants(file.string(), expected);
  }

  {
    TempFile file(".parhip");
    write_direct_parhip_as<std::uint64_t, std::uint64_t, std::int64_t, std::int64_t>(
        file.string(), expected
    );
    expect_parhip_read_variants(file.string(), expected);
  }

  {
    TempFile file(".parhip");
    write_direct_parhip_as<std::uint64_t, std::uint32_t, std::int64_t, std::int32_t>(
        file.string(), expected
    );
    expect_parhip_read_variants(file.string(), expected);
  }

  {
    const GraphSnapshot unaligned_expected = rgg16_snapshot(true, true);
    TempFile file(".parhip");
    write_direct_parhip_as<std::uint32_t, std::uint64_t, std::int64_t, std::int64_t>(
        file.string(), unaligned_expected
    );
    expect_parhip_read_variants(file.string(), unaligned_expected);
  }
}

TEST(ShmParhipIOTest, write_graph_roundtrips_and_uses_expected_header) {
  const GraphSnapshot expected = weighted_test_snapshot();
  const Graph graph = make_graph(expected);
  TempFile file(".parhip");

  io::parhip::write_graph(file.string(), graph);

  std::ifstream in(file.string(), std::ios::binary);
  std::uint64_t version;
  std::uint64_t n;
  std::uint64_t m;
  in.read(reinterpret_cast<char *>(&version), sizeof(version));
  in.read(reinterpret_cast<char *>(&n), sizeof(n));
  in.read(reinterpret_cast<char *>(&m), sizeof(m));
  EXPECT_EQ(version, parhip_version(true, true));
  EXPECT_EQ(n, expected.n);
  EXPECT_EQ(m, expected.m);

  const EdgeID nodes_offset_base = 3 * sizeof(std::uint64_t) + (expected.n + 1) * sizeof(EdgeID);
  EdgeID cur_edge = 0;
  for (NodeID u = 0; u < expected.n; ++u) {
    EdgeID raw_node;
    in.read(reinterpret_cast<char *>(&raw_node), sizeof(raw_node));
    EXPECT_EQ(raw_node, nodes_offset_base + cur_edge * sizeof(NodeID));
    cur_edge += static_cast<EdgeID>(expected.adjacency[u].size());
  }
  EdgeID raw_sentinel;
  in.read(reinterpret_cast<char *>(&raw_sentinel), sizeof(raw_sentinel));
  EXPECT_EQ(raw_sentinel, nodes_offset_base + expected.m * sizeof(NodeID));

  std::vector<NodeID> raw_edges(expected.m);
  in.read(reinterpret_cast<char *>(raw_edges.data()), raw_edges.size() * sizeof(NodeID));
  EXPECT_THAT(raw_edges, ElementsAreArray(flattened_edges(expected)));

  const auto read = io::read_graph(file.string(), io::GraphFileFormat::PARHIP);
  ASSERT_TRUE(read);
  expect_graph_eq(*read, expected);

  const auto compressed =
      io::read_graph(file.string(), io::GraphFileFormat::PARHIP, true, NodeOrdering::NATURAL);
  ASSERT_TRUE(compressed);
  EXPECT_TRUE(compressed->is_compressed());
  expect_graph_eq(*compressed, expected);
}

TEST(ShmParhipIOTest, parhip_reader_rejects_malformed_files) {
  {
    TempFile file(".parhip");
    std::ofstream out(file.string(), std::ios::binary);
    write_binary<std::uint64_t>(out, parhip_version(false, false));
    out.close();
    expect_parhip_rejected(file.string());
  }

  {
    TempFile file(".parhip");
    write_direct_parhip(file.string(), rgg16_snapshot(false, false));
    std::ofstream out(file.string(), std::ios::binary | std::ios::app);
    write_binary<std::uint8_t>(out, 0xff);
    out.close();
    expect_parhip_rejected(file.string());
  }

  {
    TempFile file(".parhip");
    std::ofstream out(file.string(), std::ios::binary);
    write_binary<std::uint64_t>(out, parhip_version(false, false));
    write_binary<std::uint64_t>(out, 2);
    write_binary<std::uint64_t>(out, 2);
    const EdgeID nodes_offset_base = 3 * sizeof(std::uint64_t) + 3 * sizeof(EdgeID);
    write_binary<EdgeID>(out, nodes_offset_base);
    write_binary<EdgeID>(out, nodes_offset_base + 2 * sizeof(NodeID));
    write_binary<EdgeID>(out, nodes_offset_base + sizeof(NodeID));
    write_binary<NodeID>(out, 1);
    write_binary<NodeID>(out, 0);
    out.close();
    expect_parhip_rejected(file.string());
  }

  {
    TempFile file(".parhip");
    std::ofstream out(file.string(), std::ios::binary);
    write_binary<std::uint64_t>(out, parhip_version(false, false));
    write_binary<std::uint64_t>(out, 2);
    write_binary<std::uint64_t>(out, 2);
    const EdgeID nodes_offset_base = 3 * sizeof(std::uint64_t) + 3 * sizeof(EdgeID);
    write_binary<EdgeID>(out, nodes_offset_base);
    write_binary<EdgeID>(out, nodes_offset_base + sizeof(NodeID));
    write_binary<EdgeID>(out, nodes_offset_base + 2 * sizeof(NodeID));
    write_binary<NodeID>(out, 1);
    write_binary<NodeID>(out, 2);
    out.close();
    expect_parhip_rejected(file.string());
  }

  {
    TempFile file(".parhip");
    std::ofstream out(file.string(), std::ios::binary);
    write_binary<std::uint64_t>(out, parhip_version(true, false));
    write_binary<std::uint64_t>(out, 2);
    write_binary<std::uint64_t>(out, 0);
    const EdgeID nodes_offset_base = 3 * sizeof(std::uint64_t) + 3 * sizeof(EdgeID);
    write_binary<EdgeID>(out, nodes_offset_base);
    write_binary<EdgeID>(out, nodes_offset_base);
    write_binary<EdgeID>(out, nodes_offset_base);
    write_binary<NodeWeight>(out, std::numeric_limits<NodeWeight>::max());
    write_binary<NodeWeight>(out, std::numeric_limits<NodeWeight>::max());
    out.close();
    expect_parhip_rejected(file.string());
  }

  {
    TempFile file(".parhip");
    std::ofstream out(file.string(), std::ios::binary);
    write_binary<std::uint64_t>(out, parhip_version(false, true));
    write_binary<std::uint64_t>(out, 2);
    write_binary<std::uint64_t>(out, 2);
    const EdgeID nodes_offset_base = 3 * sizeof(std::uint64_t) + 3 * sizeof(EdgeID);
    write_binary<EdgeID>(out, nodes_offset_base);
    write_binary<EdgeID>(out, nodes_offset_base + sizeof(NodeID));
    write_binary<EdgeID>(out, nodes_offset_base + 2 * sizeof(NodeID));
    write_binary<NodeID>(out, 1);
    write_binary<NodeID>(out, 0);
    write_binary<EdgeWeight>(out, std::numeric_limits<EdgeWeight>::max());
    write_binary<EdgeWeight>(out, std::numeric_limits<EdgeWeight>::max());
    out.close();
    expect_parhip_rejected(file.string());
  }
}

TEST(ShmParhipIOTest, parhip_reader_rejects_offset_decreases_across_validation_chunks) {
  GraphSnapshot snapshot;
  snapshot.n = 32'768;
  snapshot.m = 2;
  snapshot.node_weights.assign(snapshot.n, 1);
  snapshot.adjacency.resize(snapshot.n);
  snapshot.adjacency.front().push_back({snapshot.n - 1, 1});
  snapshot.adjacency.back().push_back({0, 1});
  TempFile file(".parhip");
  write_direct_parhip(file.string(), snapshot);
  {
    std::fstream out(file.string(), std::ios::in | std::ios::out | std::ios::binary);
    out.seekp(3 * sizeof(std::uint64_t) + 16'384 * sizeof(EdgeID));
    const EdgeID offset = 3 * sizeof(std::uint64_t) + (snapshot.n + 1) * sizeof(EdgeID);
    out.write(reinterpret_cast<const char *>(&offset), sizeof(offset));
  }
  expect_parhip_rejected(file.string());
}

TEST(ShmParhipIOTest, parhip_reader_checks_weight_totals_across_validation_chunks) {
  GraphSnapshot snapshot;
  snapshot.n = 32'768;
  snapshot.m = 0;
  snapshot.node_weighted = true;
  snapshot.adjacency.resize(snapshot.n);
  const NodeWeight weight = std::numeric_limits<NodeWeight>::max() / snapshot.n;
  snapshot.node_weights.assign(snapshot.n, weight);
  snapshot.node_weights.back() += std::numeric_limits<NodeWeight>::max() % snapshot.n;
  snapshot.total_node_weight = std::numeric_limits<NodeWeight>::max();

  TempFile file(".parhip");
  write_direct_parhip(file.string(), snapshot);
  for (const bool compress : {false, true}) {
    SCOPED_TRACE(compress);
    const auto graph = io::parhip::read_graph(file.string(), compress, NodeOrdering::NATURAL);
    ASSERT_TRUE(graph);
    EXPECT_EQ(graph->total_node_weight(), std::numeric_limits<NodeWeight>::max());
  }

  // Each chunk fits individually, but their combined total exceeds the weight type.
  ++snapshot.node_weights.front();
  write_direct_parhip(file.string(), snapshot);
  expect_parhip_rejected(file.string());
}

TEST(ShmParhipIOTest, compressed_binary_roundtrips_compressed_graphs) {
  const GraphSnapshot expected = weighted_test_snapshot();
  Graph graph = make_graph(expected);
  Graph compressed = parallel_compress(graph.csr_graph());
  TempFile file(".compressed");

  io::write_graph(file.string(), io::GraphFileFormat::COMPRESSED, compressed);
  const auto read = io::read_graph(file.string(), io::GraphFileFormat::COMPRESSED);

  ASSERT_TRUE(read);
  EXPECT_TRUE(read->is_compressed());
  expect_graph_eq(*read, expected);

  const auto automatic = io::read_graph_auto(
      file.string(), io::GraphFileFormat::COMPRESSED, io::GraphStoragePolicy::REQUIRE_COMPRESSION
  );
  ASSERT_TRUE(automatic);
  EXPECT_TRUE(automatic->is_compressed());
  expect_graph_eq(*automatic, expected);
}

TEST(ShmParhipIOTest, compression_context_follows_the_loaded_representation) {
  Graph csr = make_graph(weighted_test_snapshot());
  Graph compressed = parallel_compress(csr.csr_graph());
  auto ctx = create_default_context();
  ctx.compression.setup(compressed);
  EXPECT_TRUE(ctx.compression.enabled);
  ctx.compression.setup(csr);
  EXPECT_FALSE(ctx.compression.enabled);
}

TEST(ShmParhipIOTest, compressed_binary_rejects_missing_file_and_wrong_magic) {
  TempFile missing(".compressed");
  EXPECT_FALSE(io::read_graph(missing.string(), io::GraphFileFormat::COMPRESSED));

  TempFile wrong_magic(".compressed");
  {
    std::ofstream out(wrong_magic.string(), std::ios::binary);
    write_binary<std::uint64_t>(out, 0x123456789abcdef0ull);
  }
  EXPECT_FALSE(io::read_graph(wrong_magic.string(), io::GraphFileFormat::COMPRESSED));

  TempFile truncated(".compressed");
  {
    std::ofstream out(truncated.string(), std::ios::binary);
    write_binary<std::uint64_t>(out, io::compressed_binary::kMagicNumber);
  }
  EXPECT_FALSE(io::read_graph(truncated.string(), io::GraphFileFormat::COMPRESSED));

  TempFile trailing(".compressed");
  Graph graph = make_graph(weighted_test_snapshot());
  Graph compressed = parallel_compress(graph.csr_graph());
  io::write_graph(trailing.string(), io::GraphFileFormat::COMPRESSED, compressed);
  {
    std::ofstream out(trailing.string(), std::ios::binary | std::ios::app);
    write_binary<std::uint8_t>(out, 0xff);
  }
  EXPECT_FALSE(io::read_graph(trailing.string(), io::GraphFileFormat::COMPRESSED));
}

TEST(ShmParhipIOTest, partition_and_block_size_helpers_roundtrip) {
  TempFile partition_file(".partition");
  const std::vector<BlockID> partition = {2, 0, 2, 1, 1, 0, 2};
  io::write_partition(partition_file.string(), partition);
  EXPECT_THAT(io::read_partition(partition_file.string()), ElementsAreArray(partition));

  TempFile block_sizes_file(".block-sizes");
  io::write_block_sizes(block_sizes_file.string(), 3, partition);
  EXPECT_THAT(
      io::read_block_sizes(block_sizes_file.string()),
      ElementsAreArray(std::vector<BlockID>{0, 0, 1, 1, 2, 2, 2})
  );
}

TEST(ShmParhipIOTest, write_remapping_writes_one_node_per_line) {
  TempFile file(".map");
  const std::vector<NodeID> remapping = {4, 2, 0, 3, 1};
  io::write_remapping(file.string(), remapping);
  EXPECT_THAT(read_file(file.string()), Eq("4\n2\n0\n3\n1\n"));
}

} // namespace kaminpar::shm::testing
