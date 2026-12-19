/*******************************************************************************
 * Vertex orderings for compression of randomly labeled undirected graphs.
 ******************************************************************************/
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <numeric>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <tbb/parallel_for.h>

#include "kaminpar-io/kaminpar_io.h"

#include "kaminpar-shm/graph/compressed_graph_builder.h"
#include "kaminpar-shm/graph/permutator.h"

#include "kaminpar-common/math.h"
#include "kaminpar-common/timer.h"

namespace kaminpar::shm::io {

template <typename Offsets, typename Endpoint>
graph::NodePermutations shingle_order(const Offsets &offsets, Endpoint endpoint) {
  SCOPED_TIMER("Shingle ordering");
  const NodeID n = offsets.size() - 1;
  graph::NodePermutations perm{
      StaticArray<NodeID>(n, static_array::noinit), StaticArray<NodeID>(n, static_array::noinit)
  };
  if (n == 0) {
    return perm;
  }

  // First group keys into contiguous ranges. Each input tile gets its own
  // cursors, so scattering needs no atomics and preserves input order on ties.
  constexpr unsigned kRangeBits = 8;
  constexpr std::size_t kRanges = 1 << kRangeBits;
  constexpr std::size_t kTile = 8192;
  const unsigned shift = std::max<unsigned>(std::bit_width(n), kRangeBits) - kRangeBits;
  const std::size_t tiles = math::div_ceil<std::size_t>(n, kTile);
  std::vector<std::array<NodeID, kRanges>> cursors(tiles);
  tbb::parallel_for<std::size_t>(0, tiles, [&](const std::size_t t) {
    for (auto u = t * kTile; u < std::min<std::size_t>(n, (t + 1) * kTile); ++u) {
      // Random input IDs supply the ranking. The sentinel n puts isolates last.
      NodeID key = n;
      for (EdgeID e = offsets[u], end_edge = offsets[u + 1]; e < end_edge; ++e) {
        key = std::min(key, endpoint(e));
      }
      perm.old_to_new[u] = key;
      ++cursors[t][key >> shift];
    }
  });
  std::array<NodeID, kRanges + 1> starts{};
  for (std::size_t r = 0; r < kRanges; ++r) {
    NodeID pos = starts[r];
    for (auto &tile : cursors) {
      const auto count = tile[r];
      tile[r] = pos;
      pos += count;
    }
    starts[r + 1] = pos;
  }
  tbb::parallel_for<std::size_t>(0, tiles, [&](const std::size_t t) {
    for (auto u = t * kTile; u < std::min<std::size_t>(n, (t + 1) * kTile); ++u) {
      perm.new_to_old[cursors[t][perm.old_to_new[u] >> shift]++] = u;
    }
  });

  // Counting-sort each range independently. Replace each key with its final
  // rank in place, then reconstruct the inverse using the scatter buffer.
  tbb::parallel_for<std::size_t>(0, kRanges, [&](const std::size_t r) {
    if (starts[r] == starts[r + 1]) {
      return;
    }
    const NodeID first_key = r << shift;
    std::vector<NodeID> next(
        std::min<std::size_t>(std::size_t{1} << shift, static_cast<std::size_t>(n) - first_key + 1)
    );
    for (NodeID i = starts[r]; i < starts[r + 1]; ++i) {
      ++next[perm.old_to_new[perm.new_to_old[i]] - first_key];
    }
    std::exclusive_scan(next.begin(), next.end(), next.begin(), starts[r]);
    for (NodeID i = starts[r]; i < starts[r + 1]; ++i) {
      NodeID &key = perm.old_to_new[perm.new_to_old[i]];
      key = next[key - first_key]++;
    }
  });
  tbb::parallel_for<NodeID>(0, n, [&](const NodeID u) { perm.new_to_old[perm.old_to_new[u]] = u; });
  return perm;
}

template <typename Offsets, typename Endpoint>
graph::NodePermutations bfs_order(const Offsets &offsets, Endpoint endpoint) {
  SCOPED_TIMER("BFS ordering");
  const NodeID n = offsets.size() - 1;
  StaticArray<NodeID> owner(n, kInvalidNodeID);
  StaticArray<NodeID> queue(n, static_array::noinit);
  std::size_t end = 0;
  constexpr std::size_t kChunk = 256;
  std::vector<std::vector<NodeID>> discovered;
  std::vector<std::size_t> starts;
  for (NodeID root = 0; root < n; ++root) {
    if (owner[root] != kInvalidNodeID) {
      continue;
    }
    std::size_t begin = end;
    owner[root] = 0;
    queue[end++] = root;
    while (begin < end) {
      const std::size_t frontier_end = end;
      const std::size_t width = frontier_end - begin;
      if (width <= kChunk) {
        for (std::size_t i = begin; i < frontier_end; ++i) {
          const NodeID u = queue[i];
          for (EdgeID e = offsets[u], end_edge = offsets[u + 1]; e < end_edge; ++e) {
            const NodeID v = endpoint(e);
            if (owner[v] == kInvalidNodeID) {
              owner[v] = 0;
              queue[end++] = v;
            }
          }
        }
      } else {
        // Choose the earliest parent to reproduce FIFO order across threads.
        // Zero marks completed discoveries. The root frontier is always serial.
        tbb::parallel_for(begin, frontier_end, [&](const std::size_t i) {
          const NodeID u = queue[i];
          for (EdgeID e = offsets[u], end_edge = offsets[u + 1]; e < end_edge; ++e) {
            std::atomic_ref<NodeID> claim(owner[endpoint(e)]);
            auto prev = claim.load(std::memory_order_relaxed);
            while (prev > i && !claim.compare_exchange_weak(prev, i, std::memory_order_relaxed)) {
            }
          }
        });
        const std::size_t chunks = (width + kChunk - 1) / kChunk;
        discovered.resize(chunks);
        starts.resize(chunks);
        tbb::parallel_for<std::size_t>(0, chunks, [&](const std::size_t c) {
          auto &next = discovered[c];
          next.clear();
          const auto stop = std::min(frontier_end, begin + (c + 1) * kChunk);
          for (auto i = begin + c * kChunk; i < stop; ++i) {
            const NodeID u = queue[i];
            for (EdgeID e = offsets[u], end_edge = offsets[u + 1]; e < end_edge; ++e) {
              const NodeID v = endpoint(e);
              std::atomic_ref<NodeID> claim(owner[v]);
              if (claim.load(std::memory_order_relaxed) == i) {
                claim.store(0, std::memory_order_relaxed);
                next.push_back(v);
              }
            }
          }
        });
        for (std::size_t c = 0; c < chunks; ++c) {
          starts[c] = end;
          end += discovered[c].size();
        }
        tbb::parallel_for<std::size_t>(0, chunks, [&](const std::size_t c) {
          std::copy(discovered[c].begin(), discovered[c].end(), queue.data() + starts[c]);
        });
      }
      begin = frontier_end;
    }
  }
  tbb::parallel_for<NodeID>(0, n, [&](const NodeID i) { owner[queue[i]] = i; });
  return {std::move(owner), std::move(queue)};
}

template <typename Offsets, typename Endpoint, typename Weight, typename PrefetchOffset>
Graph compress_in_order(
    const CompressionOrder order,
    const Offsets &offsets,
    Endpoint endpoint,
    const std::span<const NodeWeight> node_weights,
    const bool edge_weighted,
    Weight edge_weight,
    PrefetchOffset prefetch_offset
) {
  const NodeID n = offsets.size() - 1;
  const EdgeID m = offsets.back();
  auto [to_new, to_old] = order == CompressionOrder::SHINGLE ? shingle_order(offsets, endpoint)
                                                             : bfs_order(offsets, endpoint);
  StaticArray<NodeWeight> weights(node_weights.size(), static_array::noinit);
  tbb::parallel_for<std::size_t>(0, weights.size(), [&](const std::size_t i) {
    weights[i] = node_weights[to_old[i]];
  });
  const auto degree = [&](const NodeID i) -> NodeID {
    // The chunk planner visits consecutive new IDs, which gather offsets in
    // random input order. Overlap those independent cache misses.
    constexpr NodeID kLookahead = 32;
    if (n - i > kLookahead) {
      prefetch_offset(to_old[i + kLookahead]);
    }
    const NodeID u = to_old[i];
    return offsets[u + 1] - offsets[u];
  };
  const auto fetch = [&]<typename Neighbor>(const NodeID i, const std::span<Neighbor> neighbors) {
    EdgeID e = offsets[to_old[i]];
    for (auto &neighbor : neighbors) {
      const NodeID v = to_new[endpoint(e)];
      if constexpr (std::is_same_v<Neighbor, NodeID>) {
        neighbor = v;
      } else {
        neighbor = {v, edge_weight(e)};
      }
      ++e;
    }
  };
  auto graph = edge_weighted ? parallel_compress_weighted(n, m, degree, fetch, weights, false)
                             : parallel_compress(n, m, degree, fetch, weights, false);
  graph.compressed_graph().set_permutation(std::move(to_new));
  return graph;
}

} // namespace kaminpar::shm::io
