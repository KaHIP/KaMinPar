#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include <gmock/gmock.h>

#include "kaminpar-common/graph_compression/compressed_neighborhoods_builder.h"

using ::testing::ElementsAre;
using ::testing::Pair;

namespace kaminpar {

TEST(CompressedNeighborhoodsTest, RejectsByteOffsetsThatExceedTheEdgeIdRange) {
  // Use narrow edge IDs to cross the byte limit without allocating several GiB.
  constexpr std::uint32_t n = 32768;
  CompressedNeighborhoodsBuilder<std::uint32_t, std::uint16_t, std::int32_t> builder(n, n, false);
  for (std::uint32_t u = 0; u < n; ++u) {
    std::uint32_t neighbor = u ^ 1;
    builder.add(u, std::span(&neighbor, 1));
  }
  // Every row stores a degree and a neighbor, each occupying one byte.
  EXPECT_THROW((void)builder.build(), CompressedOffsetOverflow);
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
TEST(CompressedNeighborhoodsTest, AdaptiveMatchesExhaustiveBookSelection) {
  using namespace batch_gaps;
  std::mt19937 rng(173);
  for (const int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 17, 61, 64, 65, 127, 16380, 16381}) {
    SCOPED_TRACE(n);
    for (unsigned width = 0; width <= 32; ++width) {
      SCOPED_TRACE(width);
      std::vector<ID> gaps(n);
      for (auto &gap : gaps)
        gap = width > 0 ? static_cast<ID>(rng()) >> (32 - width) : 0;
      gaps[n / 2] = width == 0 ? 0 : UINT32_MAX >> (32 - width);
      const auto groups = (n + 3) / 4;
      int best_size = 5 * n + 4;
      Byte tag = 0;
      for (unsigned b = 0; b < std::size(kBooks); ++b) {
        const auto &book = kBooks[b];
        if (width > book.back())
          continue;
        int cost = 1, nonzero = 0;
        for (int i = 0; i < n; i += 4) {
          int bits = 0;
          bool wide = false;
          for (int j = i; j < std::min(n, i + 4); ++j) {
            const auto code = std::lower_bound(book.begin(), book.end(), std::bit_width(gaps[j]));
            bits += *code;
            wide |= code != book.begin();
          }
          cost += (bits + 7) / 8;
          nonzero += wide;
        }
        const bool sparse = groups <= 16 && nonzero + 2 < groups;
        cost += sparse ? nonzero + 2 : groups;
        if (cost < best_size) {
          tag = b | (sparse ? 16 : 0);
          best_size = cost;
        }
      }

      std::vector<Byte> bytes(5 * n + 20, 0xab);
      ASSERT_EQ(encode<true>(gaps, bytes.data()), bytes.data() + best_size);
      EXPECT_EQ(bytes.front(), tag);
      EXPECT_EQ(bytes[best_size + 15], 0xab);
      std::vector<Byte> exact(best_size);
      ASSERT_EQ(encode(gaps, exact.data()), exact.data() + best_size);
      EXPECT_TRUE(std::equal(exact.begin(), exact.end(), bytes.begin()));
      std::vector<ID> decoded(n);
      Reader(bytes.data(), n).read(0, decoded.data(), n);
      ID sum = 0;
      for (int i = 0; i < n; ++i) {
        sum += gaps[i];
        ASSERT_EQ(decoded[i], sum);
      }
    }
  }
}

TEST(CompressedNeighborhoodsTest, AdaptiveRowAndIntervalBoundaries) {
  using ID = std::uint32_t;
  constexpr ID n = 8192;
  std::mt19937 rng(690);
  std::vector<std::vector<ID>> rows(n);
  ID m = 0;
  for (ID u = 0; u < n; ++u) {
    const ID degree = u % 257;
    ID value = 0;
    for (ID i = 0; i < degree; ++i) {
      // Include full runs, no runs, and runs spanning a SIMD register boundary.
      value += rng() % 32 < u / 257 ? 1 : 2 + rng() % 16;
      rows[u].push_back(value);
    }
    m += degree;
  }
  CompressedNeighborhoodsBuilder<ID, ID, int> builder(n, m, false);
  for (ID u = 0; u < n; ++u) {
    auto row = rows[u];
    if (u % 2 == 0) {
      std::shuffle(row.begin(), row.end(), rng);
    }
    builder.add(u, std::span(row));
  }
  const auto graph = builder.build();
  for (ID u = 0; u < n; ++u) {
    ASSERT_EQ(graph.degree(u), rows[u].size());
    if (!rows[u].empty()) {
      std::vector<ID> decoded(rows[u].size());
      graph.decode_unweighted(u, decoded.data());
      std::sort(decoded.begin(), decoded.end());
      ASSERT_EQ(decoded, rows[u]) << "node " << u;
    }
  }
}

#ifdef __AVX512F__
TEST(CompressedNeighborhoodsTest, AdaptiveSortRespectsMaskedTails) {
  std::mt19937 rng(179);
  for (unsigned n = 1; n <= 256; ++n) {
    std::vector<std::uint32_t> row(n + 2);
    for (auto &id : row) {
      id = rng() % 4 ? rng() : UINT32_MAX;
    }
    auto expected = row;
    std::sort(expected.begin() + 1, expected.end() - 1);
    batch_gaps::sort_small(std::span(row).subspan(1, n));
    ASSERT_EQ(row, expected);
  }
}

TEST(CompressedNeighborhoodsTest, AdaptiveIntervalMaskAtEveryAlignment) {
  for (unsigned n : {17u, 32u, 33u, 48u, 49u, 63u, 64u}) {
    for (unsigned first = 0; first + 3 <= n; ++first) {
      for (unsigned end = first + 3; end <= n; ++end) {
        std::vector<std::uint32_t> row(n);
        std::vector<std::uint32_t> gaps;
        std::uint32_t id = 0;
        std::uint32_t previous = 0;
        for (unsigned i = 0; i < n; ++i) {
          id += first < i && i < end ? 1 : 2;
          row[i] = id;
          if (i < first || i >= end) {
            gaps.push_back(id - previous);
            previous = id;
          }
        }
        const auto triples = batch_gaps::interval_triples(row);
        ASSERT_EQ(triples, ((std::uint64_t{1} << (end - first - 2)) - 1) << first);
        ASSERT_EQ(batch_gaps::compact_residuals(row, triples), gaps.size());
        ASSERT_TRUE(std::equal(gaps.begin(), gaps.end(), row.begin()));
      }
    }
  }
}
#endif

TEST(CompressedNeighborhoodsTest, AdaptiveLongSortedRunsAndRadixFallback) {
  using ID = std::uint32_t;
  constexpr ID n = 4096;
  constexpr ID degree = 1021;
  CompressedNeighborhoodsBuilder<ID, ID, int> builder(n, 5 * degree, false);
  for (ID runs = 1; runs <= 5; ++runs) {
    std::vector<ID> row;
    for (ID i = 0; i < runs; ++i) {
      for (ID j = i; j < degree; j += runs) {
        row.push_back(2 * j);
      }
    }
    builder.add(runs - 1, std::span(row));
  }
  for (ID u = 5; u < n; ++u) {
    builder.add(u, std::span<ID>());
  }
  auto graph = builder.build();
  for (ID u = 0; u < 5; ++u) {
    ASSERT_EQ(graph.degree(u), degree);
    std::vector<ID> decoded(degree);
    graph.decode_unweighted(u, decoded.data());
    for (ID j = 0; j < degree; ++j) {
      ASSERT_EQ(decoded[j], 2 * j);
    }
  }
}

TEST(CompressedNeighborhoodsTest, AdaptiveShuffledRunsAndResiduals) {
  using ID = std::uint32_t;
  using Neighborhoods = CompressedNeighborhoods<ID, ID, int>;
  constexpr ID n = 40000;
  std::mt19937 rng(73);
  for (const ID runs : {1, 127, 128, 129, 1999, 2001}) {
    SCOPED_TRACE(runs);
    std::vector<ID> input;
    for (ID i = 0; i < runs; ++i) {
      const ID v = 10 * i;
      input.insert(input.end(), {v, v + 1, v + 2, v + 5, v + 8});
    }
    const auto expected = input;
    std::shuffle(input.begin(), input.end(), rng);
    CompressedNeighborhoodsBuilder<ID, ID, int> builder(n, input.size(), false);
    for (ID u = 0; u < n; ++u)
      builder.add(u, u == n - 1 ? std::span(input) : std::span<ID>());
    const auto graph = builder.build();
    if constexpr (Neighborhoods::kIntervalEncoding) {
      EXPECT_EQ(graph.num_interval_nodes(), 1u);
      EXPECT_EQ(graph.num_intervals(), runs);
    }
    std::vector<ID> decoded(input.size());
    graph.decode_unweighted(n - 1, decoded.data());
    std::sort(decoded.begin(), decoded.end());
    EXPECT_EQ(decoded, expected);
  }
}

TEST(CompressedNeighborhoodsTest, AdaptiveFirstGapUsesAll33ZigzagBits) {
  using ID = std::uint32_t;
  for (const ID first : {63u, 64u, 8191u, 8192u, 0x7fffffffu, 0x80000000u, 0xfffffff0u}) {
    // Encode just row 0 so we can exercise the entire ID range without
    // building a graph with billions of vertices.
    std::vector<ID> neighbors{first, first + 2, first + 4, first + 8, first + 14};
    const auto expected = neighbors;
    CompressedNeighborhoodsBuilder<ID, ID, ID> builder(1, neighbors.size(), false);
    builder.add(0, std::span(neighbors));
    const auto graph = builder.build();
    std::vector<ID> decoded(expected.size());
    graph.decode_unweighted(0, decoded.data());
    EXPECT_EQ(decoded, expected);
  }
}

TEST(CompressedNeighborhoodsTest, AdaptiveShortIntervalsSpanVarintAndVectorBoundaries) {
  using ID = std::uint32_t;
  using Neighborhoods = CompressedNeighborhoods<ID, ID, int>;
  for (const ID start : {127u, 128u, 16384u, 1u << 21, 0xf0000000u}) {
    // Lengths are encoded relative to the minimum interval length of three.
    // The second run exercises the cursor after the two adjacent varints.
    for (const ID length : {3u, 15u, 16u, 17u, 130u, 131u, 253u}) {
      std::vector<ID> neighbors;
      for (ID i = 0; i < length; ++i) {
        neighbors.push_back(start + i);
      }
      const ID next = start + length + 129;
      neighbors.insert(neighbors.end(), {next, next + 1, next + 2});
      const auto expected = neighbors;
      CompressedNeighborhoodsBuilder<ID, ID, int> builder(1, neighbors.size(), false);
      builder.add(0, std::span(neighbors));
      const auto graph = builder.build();
      std::array<ID, 256 + Neighborhoods::kRowPadding> row;
      graph.decode_small_unweighted(0, graph.degree(0), row);
      EXPECT_TRUE(std::equal(expected.begin(), expected.end(), row.begin()));
    }
  }
}

TEST(CompressedNeighborhoodsTest, AdaptiveSparsePacketsRespectOutputBounds) {
  using namespace batch_gaps;
  for (const unsigned mask : {0u, 1u, 0x8000u, 0x8421u, 0x4118u}) {
    for (unsigned n = 61; n <= 64; ++n) {
      // Force a sparse packet with 16 control groups independently of the
      // encoder's choice of widths. Set bits widen the group's first gap.
      std::vector<Byte> bytes{16, static_cast<Byte>(mask), static_cast<Byte>(mask >> 8)};
      bytes.insert(bytes.end(), std::popcount(mask), 1);
      std::vector<ID> expected;
      ID prev = 17;
      for (unsigned i = 0; i < n; ++i) {
        const bool wide = i % 4 == 0 && (mask & (1u << (i / 4)));
        bytes.push_back(3);
        if (wide) {
          bytes.push_back(1);
        }
        prev += wide ? 259 : 3;
        expected.push_back(prev);
      }
      bytes.resize(bytes.size() + 15, 0xff);
      std::vector<ID> decoded(n + 1, 42);
      Reader(bytes.data(), n).read(17, decoded.data(), n);
      ASSERT_EQ(decoded.back(), 42u);
      decoded.pop_back();
      EXPECT_EQ(decoded, expected);

      // Streaming a packet resumes at the next control and payload, even
      // when a set bit changed the size of the preceding group.
      Reader stream(bytes.data(), n);
      std::vector<ID> scratch(65, 42);
      for (unsigned i = 0; i < n; i += 16) {
        stream.read_batch(i == 0 ? 17 : scratch[i - 1], scratch.data() + i, std::min(16u, n - i));
      }
      EXPECT_EQ(scratch.back(), 42u);
      EXPECT_TRUE(std::equal(expected.begin(), expected.end(), scratch.begin()));
    }
  }
}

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
