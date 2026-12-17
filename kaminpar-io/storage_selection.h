/*******************************************************************************
 * Estimate whether BFS or shingle ordering can recover graph locality.
 ******************************************************************************/
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <random>
#include <type_traits>
#include <utility>

#include <tbb/blocked_range.h>
#include <tbb/parallel_reduce.h>

#include "kaminpar-io/kaminpar_io.h"

#include "kaminpar-common/timer.h"

namespace kaminpar::shm::io {

inline constexpr std::chrono::milliseconds kCompressionOrderProbeBudget{32};

// Isolate removal and low-degree-first scheduling can jointly improve cut quality
// on isolate-rich graphs dominated by hubs. A sequential pass per range needs
// only the CSR offsets, with no adjacency accesses or graph-sized scratch.
template <typename Degree>
bool use_degree_bucket_fallback(const NodeID n, const EdgeID m, Degree degree) {
  SCOPED_TIMER("Select degree buckets");
  if (m == 0) {
    return true;
  }
  struct Counts {
    NodeID isolates = 0;
    EdgeID hub_arcs = 0;
  };
  const auto counts = tbb::parallel_reduce(
      tbb::blocked_range<NodeID>(0, n, 8192),
      Counts{},
      [&](const auto &range, Counts sum) {
        for (NodeID u = range.begin(); u != range.end(); ++u) {
          const EdgeID d = degree(u);
          sum.isolates += d == 0;
          sum.hub_arcs += d >= 256 ? d : 0;
        }
        return sum;
      },
      [](Counts a, Counts b) { return Counts{a.isolates + b.isolates, a.hub_arcs + b.hub_arcs}; }
  );
  return counts.isolates >= n / 20 + (n % 20 != 0) && counts.hub_arcs >= m / 2 + m % 2;
}

// Endpoints of u with the same two minimum neighbors (apart from u itself)
// have the same shingle key. Requiring a second common ID filters coincidental
// matches, e.g. leaves of the same star. Work is bounded even for hubs.
template <typename Range, typename Endpoint, typename Stop = std::false_type>
CompressionOrder choose_compression_order(
    const NodeID n, const EdgeID m, Range range, Endpoint endpoint, Stop stop = {}
) {
  SCOPED_TIMER("Select graph storage");
  constexpr unsigned kRows = 192;
  constexpr unsigned kNeighbors = 12;
  constexpr unsigned kMaxKeyDegree = 256;
  if (n < kRows || m < (1u << 24) || m / n < 12) {
    return CompressionOrder::INPUT;
  }

  std::minstd_rand rng(1); // Independent of the partitioner's RNG.
  struct Row {
    std::array<NodeID, kNeighbors> neighbors;
    NodeID source;
    unsigned count;
  };
  std::array<Row, kRows> sample;
  unsigned local = 0;
  unsigned probes = 0;
  unsigned low_degree = 0;
  for (unsigned i = 0; i < kRows; ++i) {
    const NodeID u = i * (n / kRows) + rng() % (n / kRows);
    const auto [begin, end] = range(u);
    const EdgeID degree = end - begin;
    low_degree += degree < m / n / 2;
    auto &row = sample[i];
    row.source = u;
    row.count = static_cast<unsigned>(std::min<EdgeID>(degree, kNeighbors));
    for (unsigned j = 0; j < row.count; ++j) {
      const EdgeID width = degree / row.count;
      const NodeID v = endpoint(begin + j * width + rng() % width);
      row.neighbors[j] = v;
      local += (std::max(u, v) - std::min(u, v)) <= n / 128;
    }
    probes += row.count;
    if ((i + 1) % 8 == 0 && stop()) {
      return CompressionOrder::INPUT;
    }
  }

  // Reordering has little to recover in a local layout. On compact dense
  // graphs a node-ID array fits in roughly one 16 MiB cache domain.
  constexpr std::size_t kCacheBytes = 16u << 20;
  const bool regular = low_degree * 8 < kRows;
  if (probes < kRows || local * 10 >= probes || (regular && (n < (1u << 21) || m / n < 16)) ||
      (!regular && n <= kCacheBytes / sizeof(NodeID) && m / n >= 32)) {
    return CompressionOrder::INPUT;
  }

  unsigned repeated = 0;
  for (unsigned i = 0; i < kRows; ++i) {
    const auto &row = sample[i];
    std::array<std::pair<NodeID, NodeID>, kNeighbors> keys;
    auto end_keys = keys.begin();
    for (unsigned j = 0; j < row.count; ++j) {
      const auto [first, last] = range(row.neighbors[j]);
      if (last - first < 3 || last - first > kMaxKeyDegree) {
        continue;
      }
      std::pair<NodeID, NodeID> key{kInvalidNodeID, kInvalidNodeID};
      for (auto e = first; e < last; ++e) {
        const NodeID w = endpoint(e);
        if (w == row.source) {
          continue;
        }
        if (w < key.first) {
          key.second = std::exchange(key.first, w);
        } else if (w != key.first && w < key.second) {
          key.second = w;
        }
      }
      // For regular graphs, one additional shared neighbor is evidence of
      // local two-hop structure that BFS can exploit. Heterogeneous graphs
      // need the stronger pair match before committing to shingle buckets.
      if (regular) {
        key.second = key.first;
      }
      if (key.second == kInvalidNodeID) {
        continue;
      }
      if (std::find(keys.begin(), end_keys, key) == end_keys) {
        *end_keys++ = key;
      } else {
        ++repeated;
      }
    }
    if ((i + 1) % 8 == 0 && stop()) {
      return CompressionOrder::INPUT;
    }
  }
  if (repeated * 7 < probes) {
    return CompressionOrder::INPUT;
  }
  return regular ? CompressionOrder::BFS : CompressionOrder::SHINGLE;
}

} // namespace kaminpar::shm::io
