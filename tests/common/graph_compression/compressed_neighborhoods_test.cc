#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include <gmock/gmock.h>

#include "kaminpar-common/graph_compression/compressed_neighborhoods_builder.h"

using ::testing::ElementsAre;
using ::testing::Pair;

namespace kaminpar {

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

TEST(CompressedNeighborhoodsTest, UnweightedGapsTailsAndSplitRows) {
  using ID = std::uint32_t;
  constexpr ID n = 40000;
  for (const ID degree :
       {0, 1, 2, 3, 4, 5, 6, 8, 15, 16, 17, 18, 19, 20, 33, 65, 66, 255, 256, 257, 10005}) {
    SCOPED_TRACE(degree);
    CompressedNeighborhoodsBuilder<ID, ID, int> builder(n, degree, false);
    std::vector<ID> expected;
    for (ID i = 0; i < degree; ++i)
      expected.push_back(12000 + 2 * i);
    auto input = expected;
    for (ID u = 0; u < n; ++u)
      builder.add(u, u == n - 1 ? std::span(input) : std::span<ID>());
    const auto graph = builder.build();
    std::vector<ID> row(degree + 1, 42);
    graph.decode_unweighted(n - 1, row.data());
    EXPECT_EQ(row.back(), 42u);
    row.pop_back();
    EXPECT_EQ(row, expected);
    std::vector<ID> visited;
    graph.adjacent_nodes(n - 1, [&](ID v, int) {
      visited.push_back(v);
      return visited.size() == 17;
    });
    expected.resize(std::min<ID>(degree, 17));
    EXPECT_EQ(visited, expected);
  }
}

#ifdef KAMINPAR_COMPRESSION_ADAPTIVE
TEST(CompressedNeighborhoodsTest, AdaptiveMixedGapWidthsAndSparseControls) {
  using ID = std::uint32_t;
  for (int n = 3; n <= 130; ++n) {
    std::vector<ID> gaps(n, 3);
    gaps[n / 2] = ID{1} << (n % 31);
    std::vector<std::uint8_t> bytes(5 * n + 24);
    auto *end = batch_gaps::encode(gaps, bytes.data());
    bytes.resize(end - bytes.data() + 15);
    std::vector<ID> decoded(n);
    batch_gaps::Reader(bytes.data(), n).read(19, decoded.data(), n);
    ID prev = 19;
    for (int i = 0; i < n; ++i) {
      prev += gaps[i];
      ASSERT_EQ(decoded[i], prev);
    }
  }
}
#endif

TEST(CompressedNeighborhoodsTest, PrefixVarintBoundaries) {
  for (const int width : {7, 14, 21, 28, 32, 33}) {
    for (const auto x : {(1ull << width) - 1, (1ull << width) & 0x1ffffffffull}) {
      std::uint8_t buffer[5];
      auto *out = buffer;
      prefix_varint::encode(x, &out);
      const std::uint8_t *in = buffer;
      EXPECT_EQ(prefix_varint::decode(&in), x);
      EXPECT_EQ(in, out);
    }
  }
}

#ifdef KAMINPAR_COMPRESSION_BLOCKS
TEST(CompressedNeighborhoodsTest, PackedRangesAndFallback) {
  for (const int stride : {3, 3000}) {
    CompactStaticArray<std::uint32_t> offsets(4, 100);
    for (unsigned i = 0; i < 100; ++i)
      offsets.write(i, i * stride);
    BlockedOffsets<std::uint32_t> packed(std::move(offsets));
    EXPECT_EQ(packed.memory_space(), stride == 3 ? 256u : 400u);
    for (unsigned i = 0; i < 99; ++i) {
      EXPECT_EQ(packed.range(i), std::make_pair(i * stride, (i + 1) * stride));
    }
    EXPECT_EQ(std::as_const(packed).flat()[99], 99u * stride);
    packed.flat().write(99, 123);
    EXPECT_EQ(packed.range(98).second, 123u);
  }
}
#endif

} // namespace kaminpar
