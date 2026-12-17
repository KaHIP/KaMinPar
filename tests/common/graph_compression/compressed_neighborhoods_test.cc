#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include <gmock/gmock.h>

#include "kaminpar-common/graph_compression/compressed_neighborhoods_builder.h"

using ::testing::ElementsAre;
using ::testing::Pair;

namespace kaminpar {

TEST(CompressedNeighborhoodsTest, PackedOffsetWidthUsesTheRepresentableByteRange) {
  // The uncompressed upper bound needs three bytes, but the encoded clique
  // fits in a 16-bit offset. This also covers the 32-bit case without a 4 GiB fixture.
  using ID = std::uint32_t;
  constexpr ID n = 192;
  CompressedNeighborhoodsBuilder<ID, std::uint16_t, std::uint32_t> builder(n, n * (n - 1), false);
  std::vector<ID> neighbors;
  for (ID u = 0; u < n; ++u) {
    neighbors.clear();
    for (ID v = 0; v < n; ++v) {
      if (u != v) {
        neighbors.push_back(v);
      }
    }
    builder.add(u, std::span(neighbors));
  }
  const auto graph = builder.build();
  EXPECT_LE(graph.raw_nodes().byte_width(), sizeof(std::uint16_t));
  EXPECT_EQ(graph.degree(n - 1), n - 1);
  EXPECT_EQ(checked_compressed_offset<std::uint16_t>(65535), 65535);
  EXPECT_THROW(checked_compressed_offset<std::uint16_t>(65536), CompressedOffsetOverflow);
}

TEST(CompressedNeighborhoodsTest, WeightedStreamVByteNeighborhoodContributesToTotalEdgeWeight) {
  using NodeID = std::uint32_t;
  using EdgeID = std::uint32_t;
  using EdgeWeight = std::uint32_t;

  std::vector<std::pair<NodeID, EdgeWeight>> neighborhood{
      {10, 5},
      {12, 7},
      {15, 11},
      {18, 13},
      {22, 17},
  };

  CompressedNeighborhoodsBuilder<NodeID, EdgeID, EdgeWeight> builder(1, neighborhood.size(), true);
  builder.add(0, std::span(neighborhood));
  auto compressed = builder.build();

  EXPECT_EQ(compressed.total_edge_weight(), 53);

  std::vector<std::pair<NodeID, EdgeWeight>> decoded;
  compressed.adjacent_nodes(0, [&](const NodeID v, const EdgeWeight w) {
    decoded.emplace_back(v, w);
  });

  EXPECT_THAT(
      decoded, ElementsAre(Pair(10, 5), Pair(12, 7), Pair(15, 11), Pair(18, 13), Pair(22, 17))
  );
}

} // namespace kaminpar
