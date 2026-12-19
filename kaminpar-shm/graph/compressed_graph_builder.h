/*******************************************************************************
 * Builders for compressed graphs.
 *
 * @file:   compressed_graph_builder.h
 * @author: Daniel Salwasser
 * @date:   03.05.2024
 ******************************************************************************/
#pragma once

#include <algorithm>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <tbb/enumerable_thread_specific.h>
#include <tbb/parallel_for.h>

#include "kaminpar-shm/graph/compressed_graph.h"
#include "kaminpar-shm/kaminpar.h"

#include "kaminpar-common/assert.h"
#include "kaminpar-common/datastructures/concurrent_circular_vector.h"
#include "kaminpar-common/datastructures/maxsize_vector.h"
#include "kaminpar-common/datastructures/static_array.h"
#include "kaminpar-common/graph_compression/compressed_neighborhoods_builder.h"
#include "kaminpar-common/parallel/algorithm.h"
#include "kaminpar-common/timer.h"

namespace kaminpar::shm {

// A degree fetcher that also exposes validated CSR offsets for chunking.
struct CSRRowDegrees {
  std::span<const EdgeID> offsets;
  NodeID operator()(NodeID u) const {
    return static_cast<NodeID>(offsets[u + 1] - offsets[u]);
  }
};

// A contiguous source can fill an entire chunk starting at a row's first edge.
struct CSRChunkDegrees : CSRRowDegrees {};

namespace {

template <bool kHasEdgeWeights, typename DegreeFetcher, typename NeighborhoodFetcher>
[[nodiscard]] CompressedGraph compress_graph(
    const NodeID num_nodes,
    const EdgeID num_edges,
    DegreeFetcher &&fetch_degree,
    NeighborhoodFetcher &&fetch_neighborhood,
    std::span<const NodeWeight> node_weights,
    const bool sorted
) {
  using NeighbourhoodView = std::
      conditional_t<kHasEdgeWeights, std::span<std::pair<NodeID, EdgeWeight>>, std::span<NodeID>>;
  static_assert(std::is_invocable_r_v<NodeID, DegreeFetcher, NodeID>);
  static_assert(std::is_invocable_v<NeighborhoodFetcher, NodeID, NeighbourhoodView>);
  KASSERT(node_weights.empty() || node_weights.size() == num_nodes);

  // To compress the graph in parallel, its nodes are split into chunks. Each thread fetches a chunk
  // and compresses the neighbourhoods of the nodes in its chunk. The compressed neighborhoods are
  // meanwhile stored in a buffer. They are moved into the compressed edge array when the (total)
  // length of the compressed neighborhoods of the previous chunks is determined.

  // First step: Create the chunks such that each chunk has about the same number of edges.
#ifdef KAMINPAR_COMPRESSION_ADAPTIVE
  using Degrees = std::remove_cvref_t<DegreeFetcher>;
  constexpr bool kReadChunks = !kHasEdgeWeights && std::is_same_v<Degrees, CSRChunkDegrees>;
  constexpr bool kUseOffsets =
      kReadChunks || (!kHasEdgeWeights && std::is_same_v<Degrees, CSRRowDegrees>);
#else
  constexpr bool kReadChunks = false;
  constexpr bool kUseOffsets = false;
#endif
  const EdgeID max_chunk_order =
      kUseOffsets ? std::clamp<EdgeID>(
                        num_edges / (12 * tbb::this_task_arena::max_concurrency()), 4096, 65536
                    )
                  : num_edges / 5000;
  std::vector<std::pair<NodeID, NodeID>> chunks;

  // A worker buffers the encoded chunk plus either a single row or one
  // contiguous chunk of input. Only a singleton can exceed the chunk limit.
  EdgeID max_buffered_edges = kUseOffsets ? 0 : max_chunk_order;
  NodeID max_chunk_size = 0;
  TIMED_SCOPE("Compute chunks") {
    if constexpr (kUseOffsets) {
      // The offsets are already a prefix sum. Locate the next chunk by
      // binary search instead of visiting every vertex a second time.
      const auto offsets = fetch_degree.offsets;
      constexpr NodeID kMaxRows = 8192;
      for (NodeID u = 0; u < num_nodes;) {
        const NodeID limit = u + std::min<NodeID>(num_nodes - u, kMaxRows);
        const EdgeID stop = offsets[u] + std::min(max_chunk_order, num_edges - offsets[u]);
        const auto first = offsets.begin() + u;
        const auto last = std::upper_bound(first + 1, offsets.begin() + limit + 1, stop);
        const NodeID rows = std::max<NodeID>(1, last - first - 1);
        chunks.emplace_back(u, u + rows);
        max_chunk_size = std::max(max_chunk_size, rows);
        max_buffered_edges = std::max(max_buffered_edges, offsets[u + rows] - offsets[u]);
        u += rows;
      }
    } else {
      NodeID cur_chunk_start = 0;
      EdgeID cur_chunk_order = 0;

      for (NodeID u = 0; u < num_nodes; ++u) {
        const NodeID degree = fetch_degree(u);

        max_buffered_edges = std::max<EdgeID>(max_buffered_edges, degree);
        cur_chunk_order += degree;

        if (cur_chunk_order >= max_chunk_order) {
          // If there is a node whose neighborhood is larger than the chunk size limit, create a
          // chunk consisting only of this node.
          const bool singleton_chunk = cur_chunk_start == u;
          if (singleton_chunk) {
            chunks.emplace_back(cur_chunk_start, u + 1);
            max_chunk_size = std::max<NodeID>(max_chunk_size, 1);

            cur_chunk_start = u + 1;
            cur_chunk_order = 0;
            continue;
          }

          chunks.emplace_back(cur_chunk_start, u);
          max_chunk_size = std::max<NodeID>(max_chunk_size, u - cur_chunk_start);

          cur_chunk_start = u;
          cur_chunk_order = degree;
        }
      }

      // If the last chunk is smaller than the chunk size limit, add it explicitly.
      if (cur_chunk_start != num_nodes) {
        chunks.emplace_back(cur_chunk_start, num_nodes);
        max_chunk_size = std::max<NodeID>(max_chunk_size, num_nodes - cur_chunk_start);
      }
    }
  };

  // Second step: Initialize the data structures used to build the compressed graph in parallel.
  ParallelCompressedNeighborhoodsBuilder<NodeID, EdgeID, EdgeWeight> builder(
      num_nodes, num_edges, kHasEdgeWeights
  );

  tbb::enumerable_thread_specific<MaxSizeVector<EdgeID>> offsets_ets([&] {
    return MaxSizeVector<EdgeID>(max_chunk_size);
  });

  using Neighbourhood = std::conditional_t<
      kHasEdgeWeights,
      MaxSizeVector<std::pair<NodeID, EdgeWeight>>,
      MaxSizeVector<NodeID>>;
  tbb::enumerable_thread_specific<Neighbourhood> neighbourhood_ets([&] {
    return Neighbourhood(max_buffered_edges);
  });

  using CompressedEdgesBuilder = kaminpar::CompressedEdgesBuilder<NodeID, EdgeID, EdgeWeight>;
  tbb::enumerable_thread_specific<CompressedEdgesBuilder> edges_builder_ets([&] {
    return CompressedEdgesBuilder(
        CompressedEdgesBuilder::degree_tag, num_nodes, max_buffered_edges, kHasEdgeWeights
    );
  });

  const std::size_t num_threads = tbb::this_task_arena::max_concurrency();
  ConcurrentCircularVectorMutex<NodeID, std::size_t> buffer(num_threads);

  // Third step: Compress the chunks in parallel.
  tbb::parallel_for<NodeID>(0, chunks.size(), [&](const auto) {
    auto &offsets = offsets_ets.local();
    auto &neighbourhood = neighbourhood_ets.local();
    auto &edges_builder = edges_builder_ets.local();
    edges_builder.reset();

    const NodeID chunk = buffer.next();
    const auto [start, end] = chunks[chunk];

    try {
      if constexpr (kReadChunks) {
        const auto nodes = fetch_degree.offsets;
        const EdgeID first = nodes[start];
        const EdgeID count = nodes[end] - first;
        if (neighbourhood.size() < count) {
          neighbourhood.resize(count);
        }
        NeighbourhoodView values(neighbourhood.begin(), count);
        if (count > 0) {
          fetch_neighborhood(start, values);
        }
        for (NodeID u = start; u < end; ++u) {
          auto row = values.subspan(nodes[u] - first, nodes[u + 1] - nodes[u]);
          offsets.push_back(edges_builder.add(u, row));
        }
      } else {
        for (NodeID u = start; u < end; ++u) {
          const NodeID degree = fetch_degree(u);
          if (neighbourhood.size() < degree) {
            neighbourhood.resize(degree);
          }
          NeighbourhoodView neighborhood_view(neighbourhood.begin(), degree);
          fetch_neighborhood(u, neighborhood_view);
          offsets.push_back(edges_builder.add(u, neighborhood_view));
          if constexpr (!kUseOffsets) {
            neighbourhood.clear();
          }
        }
      }
    } catch (...) {
      // next() reserved this chunk's slot. Release it before propagating
      // e.g. an invalid endpoint, or subsequent chunks can wait forever.
      (void)buffer.fetch_and_update(chunk, 0);
      throw;
    }

    // Wait for the threads that process previous chunks to finish as well.
    const std::size_t chunk_size = edges_builder.size();
    const std::size_t offset = buffer.fetch_and_update(chunk, chunk_size);
    // Check after releasing our slot, before a wrapped offset could overwrite an earlier chunk.
    checked_compressed_offset<EdgeID>(offset + chunk_size);

    // Store the offset into the compressed edge array for each node in the chunk and copy the
    // compressed neighborhoods into the actual compressed edge array.
    for (NodeID u = start; u < end; ++u) {
      const EdgeID local_offset = offsets[u - start];
      builder.add_node(u, offset + local_offset);
    }
    offsets.clear();

    builder.add_compressed_edges(offset, chunk_size, edges_builder.compressed_data());
    builder.record_local_statistics(
        edges_builder.max_degree(),
        edges_builder.total_edge_weight(),
        edges_builder.num_high_degree_nodes(),
        edges_builder.num_high_degree_parts(),
        edges_builder.num_interval_nodes(),
        edges_builder.num_intervals()
    );
  });

  StaticArray<NodeWeight> node_weights_array;
  if (!node_weights.empty()) {
    node_weights_array = StaticArray<NodeWeight>(node_weights.begin(), node_weights.end());
  }

  return CompressedGraph(builder.build(), std::move(node_weights_array), sorted);
}

} // namespace

[[nodiscard]] Graph compress(const CSRGraph &graph);

[[nodiscard]] Graph parallel_compress(const CSRGraph &graph);

template <typename DegreeFetcher, typename NeighborhoodFetcher>
  requires std::invocable<DegreeFetcher, NodeID> &&
           std::convertible_to<std::invoke_result_t<DegreeFetcher, NodeID>, NodeID> &&
           std::invocable<NeighborhoodFetcher, NodeID, std::span<NodeID>>
[[nodiscard]] Graph parallel_compress(
    const NodeID num_nodes,
    const EdgeID num_edges,
    DegreeFetcher &&fetch_degree,
    NeighborhoodFetcher &&fetch_neighborhood,
    std::span<const NodeWeight> node_weights,
    const bool sorted
) {
  constexpr bool kHasEdgeWeights = false;
  return Graph(
      std::make_unique<CompressedGraph>(
          compress_graph<kHasEdgeWeights, DegreeFetcher, NeighborhoodFetcher>(
              num_nodes,
              num_edges,
              std::forward<DegreeFetcher>(fetch_degree),
              std::forward<NeighborhoodFetcher>(fetch_neighborhood),
              node_weights,
              sorted
          )
      )
  );
}

template <typename DegreeFetcher, typename NeighborhoodFetcher>
  requires std::invocable<DegreeFetcher, NodeID> &&
           std::convertible_to<std::invoke_result_t<DegreeFetcher, NodeID>, NodeID> &&
           std::invocable<NeighborhoodFetcher, NodeID, std::span<std::pair<NodeID, EdgeWeight>>>
[[nodiscard]] Graph parallel_compress_weighted(
    const NodeID num_nodes,
    const EdgeID num_edges,
    DegreeFetcher &&fetch_degree,
    NeighborhoodFetcher &&fetch_neighborhood,
    std::span<const NodeWeight> node_weights,
    const bool sorted
) {
  constexpr bool kHasEdgeWeights = true;
  return Graph(
      std::make_unique<CompressedGraph>(
          compress_graph<kHasEdgeWeights, DegreeFetcher, NeighborhoodFetcher>(
              num_nodes,
              num_edges,
              std::forward<DegreeFetcher>(fetch_degree),
              std::forward<NeighborhoodFetcher>(fetch_neighborhood),
              node_weights,
              sorted
          )
      )
  );
}

struct CompressedGraphBuilder::Impl {
  using CompressedNeighborhoodsBuilder =
      kaminpar::CompressedNeighborhoodsBuilder<NodeID, EdgeID, EdgeWeight>;

public:
  Impl(
      const NodeID num_nodes,
      const EdgeID num_edges,
      const bool has_node_weights,
      const bool has_edge_weights,
      const bool sorted
  )
      : _num_nodes(num_nodes),
        _num_edges(num_edges),
        _has_node_weights(has_node_weights),
        _has_edge_weights(has_edge_weights),
        _sorted(sorted),
        _cur_node(0),
        _cur_edge(0),
        _compressed_neighborhoods_builder(num_nodes, num_edges, has_edge_weights) {
    if (has_node_weights) {
      _node_weights.resize(num_nodes, static_cast<NodeWeight>(1), static_array::seq);
    }
  }

  void add_node(std::span<NodeID> neighbors) {
    KASSERT(_cur_node < _num_nodes, "Node ID out of bounds");
    KASSERT((_cur_edge += neighbors.size()) <= _num_edges, "Too many edges added");

    _compressed_neighborhoods_builder.add(_cur_node++, neighbors);
  }

  void add_node(std::span<std::pair<NodeID, EdgeWeight>> neighborhood) {
    KASSERT(_cur_node < _num_nodes, "Node ID out of bounds");
    KASSERT((_cur_edge += neighborhood.size()) <= _num_edges, "Too many edges added");

    _compressed_neighborhoods_builder.add(_cur_node, neighborhood);
    _cur_node++;
  }

  void add_node(std::span<NodeID> neighbors, std::span<EdgeWeight> edge_weights) {
    KASSERT(_cur_node < _num_nodes, "Node ID out of bounds");
    KASSERT((_cur_edge += neighbors.size()) <= _num_edges, "Too many edges added");
    KASSERT(
        neighbors.size() == edge_weights.size(), "Unequal number of neighbors and edge weights"
    );

    if (!_has_edge_weights || edge_weights.empty()) {
      _compressed_neighborhoods_builder.add(_cur_node, neighbors);
    } else {
      const std::size_t num_neighbors = neighbors.size();
      if (_neighborhood.size() < num_neighbors) {
        _neighborhood.resize(num_neighbors);
      }

      for (std::size_t i = 0; i < num_neighbors; ++i) {
        _neighborhood[i] = std::make_pair(neighbors[i], edge_weights[i]);
      }

      _compressed_neighborhoods_builder.add(
          _cur_node, std::span<std::pair<NodeID, EdgeWeight>>(_neighborhood)
      );
    }

    _cur_node++;
  }

  void add_node_weight(const NodeID node, const NodeWeight weight) {
    KASSERT(_has_node_weights, "Node weights are not stored");
    KASSERT(node < _num_nodes, "Node ID out of bounds");
    KASSERT(weight > 0, "Node weight must be positive");

    // Summing weights here would include the default weights of unread nodes
    // and could overflow before the reader has validated the total.
    _unit_node_weights &= weight == 1;
    _node_weights[node] = weight;
  }

  Graph build() {
    KASSERT(_cur_node == _num_nodes, "Not all nodes have been added");
    KASSERT(_cur_edge == _num_edges, "Not all edges have been added");

    if (_has_node_weights && _unit_node_weights) {
      _node_weights.free();
    }

    return Graph(
        std::make_unique<CompressedGraph>(
            _compressed_neighborhoods_builder.build(), std::move(_node_weights), _sorted
        )
    );
  }

private:
  NodeID _num_nodes;
  [[maybe_unused]] EdgeID _num_edges;
  bool _has_node_weights;
  bool _has_edge_weights;
  bool _sorted;

  NodeID _cur_node;
  [[maybe_unused]] EdgeID _cur_edge;
  CompressedNeighborhoodsBuilder _compressed_neighborhoods_builder;
  std::vector<std::pair<NodeID, EdgeWeight>> _neighborhood;
  bool _unit_node_weights = true;
  StaticArray<NodeWeight> _node_weights;
};

struct ParallelCompressedGraphBuilder::Impl {
  using CompressedEdgesBuilder = kaminpar::CompressedEdgesBuilder<NodeID, EdgeID, EdgeWeight>;
  using ParallelCompressedNeighborhoodsBuilder =
      kaminpar::ParallelCompressedNeighborhoodsBuilder<NodeID, EdgeID, EdgeWeight>;

public:
  Impl(
      const NodeID num_nodes,
      const EdgeID num_edges,
      const bool has_node_weights,
      const bool has_edge_weights,
      const bool sorted
  )
      : _num_nodes(num_nodes),
        _has_node_weights(has_node_weights),
        _has_edge_weights(has_edge_weights),
        _sorted(sorted),
        _computed_offsets(false),
        _offsets(num_nodes + 1, static_array::noinit),
        _builder(num_nodes, num_edges, has_edge_weights),
        _edges_builder_ets([=] {
          return CompressedEdgesBuilder(
              CompressedEdgesBuilder::num_edges_tag, num_nodes, num_edges, has_edge_weights
          );
        }) {
    if (has_node_weights) {
      _node_weights.resize(num_nodes, static_array::noinit);
    }
  }

  void register_neighborhood(const NodeID node, std::span<NodeID> neighbors) {
    KASSERT(node < _num_nodes, "Node ID out of bounds");
    KASSERT(!_computed_offsets, "Offsets have already been computed");

    auto &edges_builder = _edges_builder_ets.local();
    edges_builder.reset();

    edges_builder.add(node, neighbors);
    _offsets[node + 1] = checked_compressed_offset<EdgeID>(edges_builder.size());
  }

  void
  register_neighborhood(const NodeID node, std::span<std::pair<NodeID, EdgeWeight>> neighborhood) {
    KASSERT(node < _num_nodes, "Node ID out of bounds");
    KASSERT(!_computed_offsets, "Offsets have already been computed");

    auto &edges_builder = _edges_builder_ets.local();
    edges_builder.reset();

    edges_builder.add(node, neighborhood);
    _offsets[node + 1] = checked_compressed_offset<EdgeID>(edges_builder.size());
  }

  void register_neighborhood(
      const NodeID node, std::span<NodeID> neighbors, std::span<EdgeWeight> edge_weights
  ) {
    KASSERT(node < _num_nodes, "Node ID out of bounds");
    KASSERT(!_computed_offsets, "Offsets have already been computed");
    KASSERT(
        neighbors.size() == edge_weights.size(), "Unequal number of neighbors and edge weights"
    );

    auto &edges_builder = _edges_builder_ets.local();
    edges_builder.reset();

    if (!_has_edge_weights || edge_weights.empty()) {
      edges_builder.add(node, neighbors);
    } else {
      auto &neighborhood = _neighborhood_ets.local();

      const std::size_t num_neighbors = neighbors.size();
      if (neighborhood.size() < num_neighbors) {
        neighborhood.resize(num_neighbors);
      }

      for (std::size_t i = 0; i < num_neighbors; ++i) {
        neighborhood[i] = std::make_pair(neighbors[i], edge_weights[i]);
      }

      edges_builder.add(node, std::span<std::pair<NodeID, EdgeWeight>>(neighborhood));
    }

    _offsets[node + 1] = checked_compressed_offset<EdgeID>(edges_builder.size());
  }

  void register_neighborhoods(
      const NodeID node,
      std::span<EdgeID> nodes,
      std::span<std::pair<NodeID, EdgeWeight>> neighborhoods
  ) {
    KASSERT(node < _num_nodes, "Node ID out of bounds");
    KASSERT(!_computed_offsets, "Offsets have already been computed");

    auto &edges_builder = _edges_builder_ets.local();

    const std::size_t num_nodes = nodes.size();
    for (std::size_t i = 0; i < num_nodes; ++i) {
      const EdgeID begin = nodes[i];
      const EdgeID end = (i + 1 == num_nodes) ? neighborhoods.size() : nodes[i + 1];
      const EdgeID length = end - begin;
      auto neighborhood = neighborhoods.subspan(begin, length);

      const NodeID cur_node = node + i;
      edges_builder.reset();

      edges_builder.add(cur_node, neighborhood);
      _offsets[cur_node + 1] = checked_compressed_offset<EdgeID>(edges_builder.size());
    }
  }

  void compute_offsets() {
    KASSERT(!_computed_offsets, "Offsets have already been computed");
    _computed_offsets = true;

    _offsets[0] = 0;
    parallel::prefix_sum(_offsets.begin(), _offsets.end(), _offsets.begin());

    tbb::parallel_for<NodeID>(0, _num_nodes, [&](const NodeID node) {
      if (_offsets[node + 1] < _offsets[node]) [[unlikely]] {
        throw CompressedOffsetOverflow();
      }
      _builder.add_node(node, _offsets[node]);
    });
  }

  void add_neighborhood(const NodeID node, std::span<NodeID> neighbors) {
    KASSERT(node < _num_nodes, "Node ID out of bounds");
    KASSERT(_computed_offsets, "Offsets have not been computed");

    auto &edges_builder = _edges_builder_ets.local();

    edges_builder.reset();
    edges_builder.add(node, neighbors);

    _builder.add_compressed_edges(
        _offsets[node], edges_builder.size(), edges_builder.compressed_data()
    );
    _builder.record_local_statistics(
        edges_builder.max_degree(),
        edges_builder.total_edge_weight(),
        edges_builder.num_high_degree_nodes(),
        edges_builder.num_high_degree_parts(),
        edges_builder.num_interval_nodes(),
        edges_builder.num_intervals()
    );
  }

  void add_neighborhood(const NodeID node, std::span<std::pair<NodeID, EdgeWeight>> neighborhood) {
    KASSERT(node < _num_nodes, "Node ID out of bounds");
    KASSERT(_computed_offsets, "Offsets have not been computed");

    auto &edges_builder = _edges_builder_ets.local();

    edges_builder.reset();
    edges_builder.add(node, neighborhood);

    _builder.add_compressed_edges(
        _offsets[node], edges_builder.size(), edges_builder.compressed_data()
    );
    _builder.record_local_statistics(
        edges_builder.max_degree(),
        edges_builder.total_edge_weight(),
        edges_builder.num_high_degree_nodes(),
        edges_builder.num_high_degree_parts(),
        edges_builder.num_interval_nodes(),
        edges_builder.num_intervals()
    );
  }

  void add_neighborhood(
      const NodeID node, std::span<NodeID> neighbors, std::span<EdgeWeight> edge_weights
  ) {
    KASSERT(node < _num_nodes, "Node ID out of bounds");
    KASSERT(_computed_offsets, "Offsets have not been computed");
    KASSERT(
        neighbors.size() == edge_weights.size(), "Unequal number of neighbors and edge weights"
    );

    auto &edges_builder = _edges_builder_ets.local();
    edges_builder.reset();

    if (!_has_edge_weights || edge_weights.empty()) {
      edges_builder.add(node, neighbors);
    } else {
      auto &neighborhood = _neighborhood_ets.local();

      const std::size_t num_neighbors = neighbors.size();
      if (neighborhood.size() < num_neighbors) {
        neighborhood.resize(num_neighbors);
      }

      for (std::size_t i = 0; i < num_neighbors; ++i) {
        neighborhood[i] = std::make_pair(neighbors[i], edge_weights[i]);
      }

      edges_builder.add(node, std::span<std::pair<NodeID, EdgeWeight>>(neighborhood));
    }

    _builder.add_compressed_edges(
        _offsets[node], edges_builder.size(), edges_builder.compressed_data()
    );
    _builder.record_local_statistics(
        edges_builder.max_degree(),
        edges_builder.total_edge_weight(),
        edges_builder.num_high_degree_nodes(),
        edges_builder.num_high_degree_parts(),
        edges_builder.num_interval_nodes(),
        edges_builder.num_intervals()
    );
  }

  void add_neighborhoods(
      const NodeID node,
      std::span<EdgeID> nodes,
      std::span<std::pair<NodeID, EdgeWeight>> neighborhoods
  ) {
    KASSERT(node < _num_nodes, "Node ID out of bounds");
    KASSERT(_computed_offsets, "Offsets have not been computed");

    auto &edges_builder = _edges_builder_ets.local();
    edges_builder.reset();

    const std::size_t num_nodes = nodes.size();
    for (std::size_t i = 0; i < num_nodes; ++i) {
      const EdgeID begin = nodes[i];
      const EdgeID end = (i + 1 == num_nodes) ? neighborhoods.size() : nodes[i + 1];
      const EdgeID length = end - begin;
      auto neighborhood = neighborhoods.subspan(begin, length);

      const NodeID cur_node = node + i;
      edges_builder.add(cur_node, neighborhood);
    }

    _builder.add_compressed_edges(
        _offsets[node], edges_builder.size(), edges_builder.compressed_data()
    );
    _builder.record_local_statistics(
        edges_builder.max_degree(),
        edges_builder.total_edge_weight(),
        edges_builder.num_high_degree_nodes(),
        edges_builder.num_high_degree_parts(),
        edges_builder.num_interval_nodes(),
        edges_builder.num_intervals()
    );
  }

  void add_neighborhoods(
      const NodeID node,
      std::span<EdgeID> nodes,
      std::span<NodeID> neighbors,
      std::span<EdgeWeight> edge_weights
  ) {
    KASSERT(node < _num_nodes, "Node ID out of bounds");
    KASSERT(_computed_offsets, "Offsets have not been computed");
    KASSERT(
        neighbors.size() == edge_weights.size(), "Unequal number of neighbors and edge weights"
    );

    auto &neighborhood = _neighborhood_ets.local();
    auto &edges_builder = _edges_builder_ets.local();
    edges_builder.reset();

    const std::size_t num_nodes = nodes.size();
    for (std::size_t i = 0; i < num_nodes; ++i) {
      const EdgeID begin = nodes[i];
      const EdgeID end = (i + 1 == num_nodes) ? neighbors.size() : nodes[i + 1];
      const EdgeID length = end - begin;

      auto local_neighbors = neighbors.subspan(begin, length);
      auto local_edge_weights = edge_weights.subspan(begin, length);

      const NodeID cur_node = node + i;
      if (!_has_edge_weights || edge_weights.empty()) {
        edges_builder.add(cur_node, local_neighbors);
      } else {
        if (neighborhood.size() < length) {
          neighborhood.resize(length);
        }

        for (std::size_t i = 0; i < length; ++i) {
          neighborhood[i] = std::make_pair(local_neighbors[i], local_edge_weights[i]);
        }

        edges_builder.add(cur_node, std::span<std::pair<NodeID, EdgeWeight>>(neighborhood));
      }
    }

    _builder.add_compressed_edges(
        _offsets[node], edges_builder.size(), edges_builder.compressed_data()
    );
    _builder.record_local_statistics(
        edges_builder.max_degree(),
        edges_builder.total_edge_weight(),
        edges_builder.num_high_degree_nodes(),
        edges_builder.num_high_degree_parts(),
        edges_builder.num_interval_nodes(),
        edges_builder.num_intervals()
    );
  }

  void add_node_weight(const NodeID node, const NodeWeight weight) {
    KASSERT(_has_node_weights, "Node weights are not stored");
    KASSERT(node < _num_nodes, "Node ID out of bounds");
    KASSERT(weight > 0, "Node weight must be positive");

    _node_weights[node] = weight;
  }

  Graph build() {
    return Graph(
        std::make_unique<CompressedGraph>(_builder.build(), std::move(_node_weights), _sorted)
    );
  }

private:
  NodeID _num_nodes;
  [[maybe_unused]] bool _has_node_weights;
  bool _has_edge_weights;
  bool _sorted;

  bool _computed_offsets;
  StaticArray<EdgeID> _offsets;
  StaticArray<NodeWeight> _node_weights;
  ParallelCompressedNeighborhoodsBuilder _builder;
  tbb::enumerable_thread_specific<CompressedEdgesBuilder> _edges_builder_ets;
  tbb::enumerable_thread_specific<std::vector<std::pair<NodeID, EdgeWeight>>> _neighborhood_ets;
};

} // namespace kaminpar::shm
