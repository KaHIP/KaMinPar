/*******************************************************************************
 * Compressed edges builder.
 *
 * @file:   compressed_edges_builder.h
 * @author: Daniel Salwasser
 * @date:   09.07.2024
 ******************************************************************************/
#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#ifdef KAMINPAR_COMPRESSION_ADAPTIVE
#include "kaminpar-common/graph_compression/adaptive_sort.h"
#endif
#include "kaminpar-common/graph_compression/compressed_neighborhoods.h"
#include "kaminpar-common/heap_profiler.h"

namespace kaminpar {

/*!
 * A builder to construct compressed edges.
 *
 * @tparam NodeID The type of integer to use to identify a node.
 * @tparam EdgeID The type of integer to use to identify an edge.
 * @tparam EdgeWeight The type of integer to use for edge weights.
 */
template <typename NodeID, typename EdgeID, typename EdgeWeight> class CompressedEdgesBuilder {
  using CompressedNeighborhoods = kaminpar::CompressedNeighborhoods<NodeID, EdgeID, EdgeWeight>;

  static constexpr bool kHighDegreeEncoding = CompressedNeighborhoods::kHighDegreeEncoding;
  static constexpr NodeID kHighDegreeThreshold = CompressedNeighborhoods::kHighDegreeThreshold;
  static constexpr NodeID kHighDegreePartLength = CompressedNeighborhoods::kHighDegreePartLength;

  static constexpr NodeID kIntervalEncoding = CompressedNeighborhoods::kIntervalEncoding;
  static constexpr NodeID kIntervalLengthTreshold =
      CompressedNeighborhoods::kIntervalLengthTreshold;

  static constexpr bool kStreamVByteEncoding = CompressedNeighborhoods::kStreamVByteEncoding;
  static constexpr NodeID kStreamVByteThreshold = CompressedNeighborhoods::kStreamVByteThreshold;

  static constexpr NodeID kInvalidNodeID = std::numeric_limits<NodeID>::max();

  using SignedNodeID = std::int64_t;
  using SignedEdgeWeight = std::make_signed_t<EdgeWeight>;

  using StreamVByteGapEncoder =
      streamvbyte::StreamVByteEncoder<NodeID, streamvbyte::DifferentialCodingKind::D1>;

  using StreamVByteGapAndWeightEncoder =
      streamvbyte::StreamVByteEncoder<NodeID, streamvbyte::DifferentialCodingKind::D2>;

public:
  /*!
   * Returns the maximum size in bytes of the compressed edge array.
   *
   * @tparam kActualNumEdges Whether the number of edges given are of the whole graph instead of a
   * true subgraph.
   * @param num_nodes The number of nodes.
   * @param num_nodes The number of edges.
   * @param has_edge_weights Whether edge weights are stored.
   */
  template <bool kActualNumEdges = true>
  [[nodiscard]] static std::size_t compressed_edge_array_max_size(
      const NodeID num_nodes, const EdgeID num_edges, const bool has_edge_weights
  ) {
    std::size_t node_id_width = signed_varint_length(num_nodes);
    std::size_t edge_id_width;
    if constexpr (kActualNumEdges) {
      if constexpr (kIntervalEncoding) {
        edge_id_width = marked_varint_length(num_edges);
      } else {
        edge_id_width = varint_length(num_edges);
      }
    } else {
      edge_id_width = varint_max_length<EdgeID>();
    }

    // Empty rows write no bytes. A worker therefore needs space for at
    // most one row header per edge in the chunk, even in a very large graph.
    std::size_t rows = num_nodes;
#ifdef KAMINPAR_COMPRESSION_ADAPTIVE
    if constexpr (!kActualNumEdges) {
      rows = std::min<std::size_t>(num_nodes, num_edges);
    }
#endif
    std::size_t max_size = (rows + 1) * edge_id_width + num_edges * node_id_width;

    if constexpr (kHighDegreeEncoding) {
      max_size += rows * varint_max_length<NodeID>() +
                  (num_edges / kHighDegreePartLength) * varint_max_length<NodeID>();
    }

    if (has_edge_weights) {
      max_size += num_edges * varint_max_length<EdgeWeight>();
    }

#ifdef KAMINPAR_COMPRESSION_ADAPTIVE
    // Include a tag, a possible two-byte sparse mask, group controls and SIMD padding.
    max_size += 3ull * rows + num_edges + 15;
#endif
    return max_size;
  }

  struct num_edges_ctor {};
  static constexpr num_edges_ctor num_edges_tag{};

  struct degree_ctor {};
  static constexpr degree_ctor degree_tag{};

  /*!
   * Constructs a new CompressedEdgesBuilder.
   *
   * @param num_nodes The number of nodes of the graph to compress.
   * @param num_edges The number of edges of the graph to compress.
   * @param has_edge_weights Whether the graph to compress has edge weights.
   */
  CompressedEdgesBuilder(
      num_edges_ctor, const NodeID num_nodes, const EdgeID num_edges, const bool has_edge_weights
  )
      : _has_edge_weights(has_edge_weights) {
    const std::size_t max_size =
        compressed_edge_array_max_size(num_nodes, num_edges, has_edge_weights);
    _compressed_edges = heap_profiler::overcommit_memory<std::uint8_t>(max_size);
    _cur_compressed_edges = _compressed_edges.get();
    _compressed_data_max_size = 0;

    reset();
  }

  /*!
   * Constructs a worker's scratch buffer for a chunk of edges.
   *
   * @param num_nodes The number of nodes of the graph to compress.
   * @param max_edges The maximum number of edges in a chunk.
   * @param has_edge_weights Whether the graph to compress has edge weights.
   */
  CompressedEdgesBuilder(
      degree_ctor, const NodeID num_nodes, const EdgeID max_edges, const bool has_edge_weights
  )
      : _has_edge_weights(has_edge_weights) {
    const std::size_t max_size =
        compressed_edge_array_max_size<false>(num_nodes, max_edges, has_edge_weights);
    _compressed_edges = heap_profiler::overcommit_memory<std::uint8_t>(max_size);
    _cur_compressed_edges = _compressed_edges.get();
    _compressed_data_max_size = 0;

    reset();
  }

  /*!
   * Destructs the CompressedEdgesBuilder and records the memory space of the compressed
   * edge array to the heap profiler if the data has not been taken.
   */
  ~CompressedEdgesBuilder() {
    if constexpr (kHeapProfiling) {
      if (_compressed_edges) {
        const auto prev_compressed_data_size = size();
        const std::size_t compressed_data_size =
            std::max(_compressed_data_max_size, prev_compressed_data_size);

        heap_profiler::HeapProfiler::global().record_alloc(
            _compressed_edges.get(), compressed_data_size
        );
      }
    }
  }

  CompressedEdgesBuilder(const CompressedEdgesBuilder &) = delete;
  CompressedEdgesBuilder &operator=(const CompressedEdgesBuilder &) = delete;

  CompressedEdgesBuilder(CompressedEdgesBuilder &&) noexcept = default;
  CompressedEdgesBuilder &operator=(CompressedEdgesBuilder &&) noexcept = delete;

  /*!
   * Resets the builder.
   */
  void reset() {
    const auto prev_compressed_data_size = size();
    _compressed_data_max_size = std::max(_compressed_data_max_size, prev_compressed_data_size);
    _cur_compressed_edges = _compressed_edges.get();

    _max_degree = 0;
    _total_edge_weight = 0;

    _num_high_degree_nodes = 0;
    _num_high_degree_parts = 0;
    _num_interval_nodes = 0;
    _num_intervals = 0;
  }

  /*!
   * Adds the (possibly weighted) neighborhood of a node. Note that the neighbourhood vector is
   * modified.
   *
   * @param node The node whose neighborhood to add.
   * @param neighbourhood The neighbourhood of the node to add.
   * @return The offset into the compressed edge array of the node.
   */
  template <typename Neighbor> EdgeID add(const NodeID node, std::span<Neighbor> neighborhood) {
    constexpr bool kIsUnweightedNeighbor = std::is_same_v<Neighbor, NodeID>;
    constexpr bool kIsWeightedNeighbor = std::is_same_v<Neighbor, std::pair<NodeID, EdgeWeight>>;
    static_assert(kIsUnweightedNeighbor || kIsWeightedNeighbor, "Invalid neighbor type");

    const EdgeID offset = current_offset();
    const NodeID degree = neighborhood.size();
    if (degree == 0) [[unlikely]] {
      return offset;
    }
    _max_degree = std::max(_max_degree, degree);

    if constexpr (kIsWeightedNeighbor) {
      std::sort(neighborhood.begin(), neighborhood.end(), [](const auto &a, const auto &b) {
        return a.first < b.first;
      });
    } else {
#ifdef KAMINPAR_COMPRESSION_ADAPTIVE
      const bool gaps_ready = prepare_adaptive_row(neighborhood);
      if constexpr (kIntervalEncoding) {
        if (!kHighDegreeEncoding || degree < kHighDegreeThreshold) {
          auto *header = _cur_compressed_edges;
          marked_varint_encode(degree, false, &_cur_compressed_edges);
          if (add_adaptive_part(node, neighborhood, gaps_ready)) {
            *header |= 0x40; // Interval marker in the first marked-varint byte.
            ++_num_interval_nodes;
          }
          return offset;
        }
      }
#else
      std::sort(neighborhood.begin(), neighborhood.end());
#endif
    }

    NodeID num_intervals = 0;
    if constexpr (kIntervalEncoding) {
      bool has_intervals;
      if (kHighDegreeEncoding && degree >= kHighDegreeThreshold) {
        has_intervals = false;
      } else {
        num_intervals = count_intervals(neighborhood);
        has_intervals = num_intervals > 0;
        _num_interval_nodes += has_intervals ? 1 : 0;
      }

#ifdef KAMINPAR_COMPRESSION_PREFIX
      prefix_varint::encode((std::uint64_t{degree} << 1) | has_intervals, &_cur_compressed_edges);
#else
      marked_varint_encode(degree, has_intervals, &_cur_compressed_edges);
#endif
    } else {
      write_id(degree);
    }

    if constexpr (kHighDegreeEncoding) {
      const bool split_neighbourhood = degree >= kHighDegreeThreshold;

      if (split_neighbourhood) {
        const NodeID num_parts = math::div_ceil(degree, kHighDegreePartLength);
        const NodeID last_part_length = math::mod_ceil(degree, kHighDegreePartLength);

        std::uint8_t *part_ptr = _cur_compressed_edges;
        _cur_compressed_edges += sizeof(NodeID) * num_parts;

        bool has_intervals = false;
        for (NodeID i = 0; i < num_parts; ++i) {
          const bool last_part = (i + 1) == num_parts;
          const NodeID part_length = last_part ? last_part_length : kHighDegreePartLength;

          auto part_begin = neighborhood.begin() + i * kHighDegreePartLength;
          auto part_end = part_begin + part_length;
          auto part_neighborhood = std::span<Neighbor>(part_begin, part_end);

          NodeID part_offset = static_cast<NodeID>(_cur_compressed_edges - part_ptr);

          if (add_part(node, part_neighborhood)) {
            part_offset |= math::kSetMSB<NodeID>;
            has_intervals = true;
          }
          // The variable-length header need not end on a NodeID boundary.
          std::memcpy(part_ptr + i * sizeof(NodeID), &part_offset, sizeof(part_offset));
        }

        _num_high_degree_nodes += 1;
        _num_high_degree_parts += num_parts;
        _num_interval_nodes += has_intervals ? 1 : 0;
        return offset;
      }
    }

    add_edges(node, num_intervals, neighborhood);
    return offset;
  }

  /*!
   * Returns the number of bytes that the compressed data of the added neighborhoods take up.
   *
   * @return The number of bytes that the compressed data of the added neighborhoods take up.
   */
  [[nodiscard]] std::size_t size() const {
    return static_cast<std::size_t>(current_offset());
  }

  /*!
   * Returns a pointer to the start of the compressed data.
   *
   * @return A pointer to the start of the compressed data.
   */
  [[nodiscard]] const std::uint8_t *compressed_data() const {
    return _compressed_edges.get();
  }

  /*!
   * Returns ownership of the compressed data
   *
   * @return Ownership of the compressed data.
   */
  [[nodiscard]] heap_profiler::unique_ptr<std::uint8_t> take_compressed_data() {
    return std::move(_compressed_edges);
  }

  /*!
   * Returns the maximum degree.
   *
   * @return The maximum degree.
   */
  [[nodiscard]] std::size_t max_degree() const {
    return _max_degree;
  }

  /*!
   * Returns the total edge weight.
   *
   * @return The total edge weight.
   */
  [[nodiscard]] std::int64_t total_edge_weight() const {
    return _total_edge_weight;
  }

  /*!
   * Returns the number of nodes that have high degree.
   *
   * @returns The number of nodes that have high degree.
   */
  [[nodiscard]] std::size_t num_high_degree_nodes() const {
    return _num_high_degree_nodes;
  }

  /*!
   * Returns the total number of parts that result from splitting high degree neighborhoods.
   *
   * @returns The total number of parts that result from splitting high degree neighborhoods.
   */
  [[nodiscard]] std::size_t num_high_degree_parts() const {
    return _num_high_degree_parts;
  }

  /*!
   * Returns the number of nodes that have at least one interval.
   *
   * @returns The number of nodes that have at least one interval.
   */
  [[nodiscard]] std::size_t num_interval_nodes() const {
    return _num_interval_nodes;
  }

  /*!
   * Returns the total number of intervals.
   *
   * @returns The total number of intervals.
   */
  [[nodiscard]] std::size_t num_intervals() const {
    return _num_intervals;
  }

private:
  [[nodiscard]] std::uint64_t current_offset() const {
    return static_cast<std::uint64_t>(_cur_compressed_edges - _compressed_edges.get());
  }

  template <typename Neighbor>
  static void set_adjacent_node(
      std::span<Neighbor> neighborhood, const NodeID num_neighbor, const NodeID value
  ) {
    constexpr bool kIsWeightedNeighbor = std::is_same_v<Neighbor, std::pair<NodeID, EdgeWeight>>;

    if constexpr (kIsWeightedNeighbor) {
      neighborhood[num_neighbor].first = value;
    } else {
      neighborhood[num_neighbor] = value;
    }
  }

  template <typename Neighbor>
  [[nodiscard]] static NodeID
  get_adjacent_node(std::span<Neighbor> neighborhood, const NodeID num_neighbor) {
    constexpr bool kIsWeightedNeighbor = std::is_same_v<Neighbor, std::pair<NodeID, EdgeWeight>>;

    if constexpr (kIsWeightedNeighbor) {
      return neighborhood[num_neighbor].first;
    } else {
      return neighborhood[num_neighbor];
    }
  }

  template <typename Neighbor>
  [[nodiscard]] static EdgeWeight
  get_edge_weight(std::span<Neighbor> &neighborhood, const NodeID num_neighbor) {
    constexpr bool kIsWeightedNeighbor = std::is_same_v<Neighbor, std::pair<NodeID, EdgeWeight>>;

    if constexpr (kIsWeightedNeighbor) {
      return neighborhood[num_neighbor].second;
    } else {
      return 1;
    }
  }

  void write_id(NodeID value) {
#ifdef KAMINPAR_COMPRESSION_PREFIX
    prefix_varint::encode(value, &_cur_compressed_edges);
#else
    varint_encode(value, &_cur_compressed_edges);
#endif
  }

  void encode_edge_weight(const EdgeWeight edge_weight, EdgeWeight &prev_edge_weight) {
    const SignedEdgeWeight edge_weight_gap =
        edge_weight - static_cast<SignedEdgeWeight>(prev_edge_weight);
    signed_varint_encode(edge_weight_gap, &_cur_compressed_edges);

    prev_edge_weight = edge_weight;
    _total_edge_weight += edge_weight;
  }

  // Split neighborhoods carry an interval flag in each part offset.
  template <typename Neighbor> bool add_part(const NodeID node, std::span<Neighbor> row) {
#ifdef KAMINPAR_COMPRESSION_ADAPTIVE
    if constexpr (std::is_same_v<Neighbor, NodeID> && kIntervalEncoding) {
      return add_adaptive_part(node, row, false);
    }
#endif
    NodeID intervals = 0;
    if constexpr (kIntervalEncoding) {
      intervals = count_intervals(row);
    }
    add_edges(node, intervals, row);
    return intervals != 0;
  }

#ifdef KAMINPAR_COMPRESSION_ADAPTIVE
  // Return true when the row already contains gaps. Otherwise the caller
  // receives sorted IDs, ready for interval extraction or splitting.
  bool prepare_adaptive_row(std::span<NodeID> row) {
#ifdef __AVX512F__
    if (kIntervalEncoding && row.size() >= 4 && row.size() <= 16) {
      return batch_gaps::make_short_gaps(row);
    }
#endif
    sort_adaptive_row(row);
    return false;
  }

  // Symmetrizing a directed graph can leave a sorted list of out-neighbors
  // followed by a sorted list of in-neighbors. Merge up to four sorted
  // runs in the same scratch buffer that we use for radix sorting.
  bool try_merge_runs(std::span<NodeID> row) {
    const auto first = row.begin();
    const auto end = row.end();
    const auto second = std::is_sorted_until(first, end);
    if (second == end) {
      return true;
    }
    const auto third = std::is_sorted_until(second, end);
    const auto fourth = std::is_sorted_until(third, end);
    if (!std::is_sorted(fourth, end)) {
      return false;
    }

    if (_sort_buffer.size() < row.size()) {
      _sort_buffer.resize(row.size());
    }
    const auto mid = std::merge(first, second, second, third, _sort_buffer.begin());
    if (third == end) {
      std::copy_n(_sort_buffer.data(), row.size(), row.data());
    } else {
      const auto last = std::merge(third, fourth, fourth, end, mid);
      std::merge(_sort_buffer.begin(), mid, mid, last, first);
    }
    return true;
  }

  void sort_adaptive_row(std::span<NodeID> row) {
    if (row.size() > 256) {
      if (!try_merge_runs(row)) {
        radix_sort(row);
      }
      return;
    }
    const auto head = std::min<std::size_t>(4, row.size());
    if (std::is_sorted(row.begin(), row.begin() + head)) {
      unsigned disorder = 0;
      for (std::size_t i = head; i < row.size(); ++i)
        disorder |= row[i] < row[i - 1];
      if (!disorder)
        return;
    }
#ifdef __AVX512F__
    if (row.size() >= 6) {
      batch_gaps::sort_small(row);
      return;
    }
#endif
    if (row.size() < 192) {
      std::sort(row.begin(), row.end());
    } else {
      radix_sort(row);
    }
  }

  void radix_sort(std::span<NodeID> row) {
    // Sort only the varying bytes of a large unweighted ID list. The
    // histogram for every digit can be populated in one pass.
    std::array<std::array<NodeID, 256>, sizeof(NodeID)> counts{};
    NodeID different = 0;
    for (const NodeID v : row) {
      different |= v ^ row.front();
      for (unsigned j = 0; j < sizeof(NodeID); ++j)
        ++counts[j][static_cast<std::uint8_t>(v >> (8 * j))];
    }
    if (_sort_buffer.size() < row.size())
      _sort_buffer.resize(row.size());
    auto src = row.data(), dst = _sort_buffer.data();
    for (unsigned j = 0; j < sizeof(NodeID); ++j) {
      const auto shift = 8 * j;
      if (static_cast<std::uint8_t>(different >> shift) == 0)
        continue;
      auto &pos = counts[j];
      NodeID start = 0;
      for (auto &entry : pos) {
        const auto size = entry;
        entry = start;
        start += size;
      }
      for (std::size_t i = 0; i < row.size(); ++i) {
        const auto digit = static_cast<std::uint8_t>(src[i] >> shift);
        dst[pos[digit]++] = src[i];
      }
      std::swap(src, dst);
    }
    if (src != row.data())
      std::copy_n(src, row.size(), row.data());
  }

  // Emit the intervals and overwrite the remaining IDs with their gaps.
  // Reserve the first count byte when we find the first interval.
  NodeID peel_intervals(std::span<NodeID> row, NodeID &intervals) {
    static_assert(kIntervalLengthTreshold == 3);
    const NodeID degree = row.size();
    NodeID next_interval = 0;
#ifdef __AVX512F__
    if (degree >= 17 && degree <= 64) {
      const auto triples = batch_gaps::interval_triples(row);
      auto starts = triples & ~(triples << 1);
      auto ends = triples & ~(triples >> 1);
      intervals = std::popcount(starts);
      if (intervals) {
        ++_cur_compressed_edges;
        do {
          const auto start = std::countr_zero(starts);
          const auto end = std::countr_zero(ends);
          write_id(row[start] - next_interval);
          write_id(end - start);
          next_interval = row[end + 2] + 2;
          starts &= starts - 1;
          ends &= ends - 1;
        } while (starts);
      }
      return batch_gaps::compact_residuals(row, triples);
    }
#endif
    NodeID residuals = 0;
    NodeID previous = 0;
    for (NodeID i = 0; i < degree;) {
      const auto left = row[i];
      if (degree - i >= 3 && row[i + 1] == left + 1 && row[i + 2] == left + 2) {
        const auto start = i;
        i += 3;
        while (i < degree && row[i] == row[i - 1] + 1)
          ++i;
        if (intervals++ == 0)
          ++_cur_compressed_edges;
        write_id(left - next_interval);
        write_id(i - start - 3);
        next_interval = row[i - 1] + 2;
      } else {
        row[residuals++] = left - previous;
        previous = left;
        ++i;
      }
    }
    return residuals;
  }

  bool add_adaptive_part(const NodeID node, std::span<NodeID> row, const bool gaps_ready) {
    auto *count = _cur_compressed_edges;
    NodeID intervals = 0;
    const NodeID residuals =
        gaps_ready ? static_cast<NodeID>(row.size()) : peel_intervals(row, intervals);
    // More than 128 intervals in a single row are rare and need a wider count.
    if (intervals != 0) {
      if (intervals > 128) [[unlikely]] {
        const auto extra = varint_length(intervals - 1) - 1;
        std::memmove(count + 1 + extra, count + 1, _cur_compressed_edges - (count + 1));
        _cur_compressed_edges += extra;
      }
      varint_encode(intervals - 1, count);
      _num_intervals += intervals;
    }

    if (residuals == 0)
      return intervals > 0;
    signed_varint_encode(static_cast<SignedNodeID>(row[0]) - node, &_cur_compressed_edges);
    const auto gaps = row.subspan(1, residuals - 1);
    if (gaps.size() >= kStreamVByteThreshold) {
      _cur_compressed_edges = batch_gaps::encode<true>(gaps, _cur_compressed_edges);
    } else {
      for (const auto gap : gaps)
        write_id(gap - 1);
    }
    return intervals > 0;
  }
#endif

  template <typename Neighbor>
  void add_edges(const NodeID node, const NodeID num_intervals, std::span<Neighbor> neighborhood) {
    NodeID degree = neighborhood.size();
    EdgeWeight prev_edge_weight = 0;

    if constexpr (kIntervalEncoding) {
      const NodeID num_remaining_nodes =
          encode_intervals(num_intervals, prev_edge_weight, neighborhood);
      degree = num_remaining_nodes;
    }

    encode_gaps(node, degree, prev_edge_weight, neighborhood);
  }

  template <bool kInvalidate = false, typename Neighbor, typename Lambda>
  void parse_intervals(std::span<Neighbor> neighborhood, Lambda &&l) const {
    const NodeID degree = neighborhood.size();
    if (degree < kIntervalLengthTreshold) {
      return;
    }

    NodeID interval_len = 1;
    NodeID prev_adjacent_node = get_adjacent_node(neighborhood, 0);
    for (NodeID i = 1; i < degree; ++i) {
      const NodeID adjacent_node = get_adjacent_node(neighborhood, i);

      const bool not_successive_increment = prev_adjacent_node + 1 != adjacent_node;
      prev_adjacent_node = adjacent_node;
      if (not_successive_increment) {
        continue;
      }

      interval_len += 1;
      if ((i + 1 < degree) && (adjacent_node + 1 == get_adjacent_node(neighborhood, i + 1))) {
        continue;
      }

      if (interval_len >= kIntervalLengthTreshold) {
        const NodeID right_extreme = adjacent_node;
        const NodeID left_extreme = right_extreme - (interval_len - 1);
        l(left_extreme, right_extreme, interval_len, i - (interval_len - 1));
      }

      interval_len = 1;
    }
  }

  template <typename Neighbor>
  [[nodiscard]] NodeID count_intervals(std::span<Neighbor> neighborhood) const {
    NodeID num_intervals = 0;

    parse_intervals(neighborhood, [&](const NodeID, const NodeID, const NodeID, const NodeID) {
      num_intervals += 1;
    });

    return num_intervals;
  }

  template <typename Neighbor>
  NodeID encode_intervals(
      const NodeID num_intervals, EdgeWeight &prev_edge_weight, std::span<Neighbor> neighborhood
  ) {
    NodeID num_remaining_nodes = neighborhood.size();

    if (num_intervals > 0) {
      write_id(num_intervals - 1);
      _num_intervals += num_intervals;

      NodeID prev_right_extreme = 0;
      parse_intervals(
          neighborhood,
          [&](const NodeID left_extreme,
              const NodeID right_extreme,
              const NodeID interval_len,
              const NodeID index) {
            const NodeID left_extreme_gap = left_extreme - prev_right_extreme;
            const NodeID interval_len_gap = interval_len - kIntervalLengthTreshold;

            write_id(left_extreme_gap);
            write_id(interval_len_gap);

            prev_right_extreme = right_extreme + 2;
            num_remaining_nodes -= interval_len;
            for (NodeID i = 0; i < interval_len; ++i) {
              const NodeID pos = index + i;

              // Set the adjacent node to a special value, which indicates to the gap encoder
              // that the node has been encoded through an interval.
              set_adjacent_node(neighborhood, pos, kInvalidNodeID);

              if (_has_edge_weights) {
                const EdgeWeight edge_weight = get_edge_weight(neighborhood, pos);
                encode_edge_weight(edge_weight, prev_edge_weight);
              }
            }
          }
      );
    }

    return num_remaining_nodes;
  }

  template <typename Neighbor>
  void encode_gaps(
      const NodeID node,
      const NodeID degree,
      EdgeWeight &prev_edge_weight,
      std::span<Neighbor> neighborhood
  ) {
    constexpr bool kHasEdgeWeights = std::is_same_v<Neighbor, std::pair<NodeID, EdgeWeight>>;

    if (degree == 0) {
      return;
    }

    NodeID i = 0;
    while (get_adjacent_node(neighborhood, i) == kInvalidNodeID) {
      i += 1;
    }

    const NodeID first_adjacent_node = get_adjacent_node(neighborhood, i);
    const SignedNodeID first_gap = first_adjacent_node - static_cast<SignedNodeID>(node);
#ifdef KAMINPAR_COMPRESSION_PREFIX
    prefix_varint::encode(zigzag_encode(first_gap), &_cur_compressed_edges);
#else
    signed_varint_encode(first_gap, &_cur_compressed_edges);
#endif
    if (_has_edge_weights) {
      const EdgeWeight edge_weight = get_edge_weight(neighborhood, i);
      encode_edge_weight(edge_weight, prev_edge_weight);
    }

    i += 1;

    if constexpr (kStreamVByteEncoding) {
      const NodeID num_remaining_gaps = degree - 1;

      if (num_remaining_gaps >= kStreamVByteThreshold) [[likely]] {
        if constexpr (kHasEdgeWeights) {
          if (_has_edge_weights) {
            StreamVByteGapAndWeightEncoder encoder(num_remaining_gaps * 2, _cur_compressed_edges);

            while (i < neighborhood.size()) {
              const NodeID adjacent_node = get_adjacent_node(neighborhood, i);
              if (adjacent_node == kInvalidNodeID) {
                i += 1;
                continue;
              }

              const EdgeWeight weight = get_edge_weight(neighborhood, i);
              _cur_compressed_edges += encoder.add(adjacent_node);
              _cur_compressed_edges += encoder.add(weight);
              _total_edge_weight += weight;

              i += 1;
            }

            encoder.flush();
            return;
          }
        }

#ifdef KAMINPAR_COMPRESSION_ADAPTIVE
        // Compact residual gaps in place when the caller supplied a plain ID array.
        std::vector<std::uint32_t> scratch;
        std::span<std::uint32_t> gaps;
        if constexpr (std::is_same_v<Neighbor, std::uint32_t>) {
          gaps = neighborhood.first(num_remaining_gaps);
        } else {
          scratch.resize(num_remaining_gaps);
          gaps = scratch;
        }
        NodeID prev = first_adjacent_node;
        std::size_t next = 0;
        while (i < neighborhood.size()) {
          const NodeID v = get_adjacent_node(neighborhood, i++);
          if (v != kInvalidNodeID) {
            gaps[next++] = v - prev;
            prev = v;
          }
        }
        _cur_compressed_edges = batch_gaps::encode<true>(gaps, _cur_compressed_edges);
        return;
#else
        StreamVByteGapEncoder encoder(num_remaining_gaps, _cur_compressed_edges);
        while (i < neighborhood.size()) {
          const NodeID adjacent_node = get_adjacent_node(neighborhood, i++);
          if (adjacent_node == kInvalidNodeID) {
            continue;
          }

#ifdef KAMINPAR_COMPRESSION_ANCHOR
          _cur_compressed_edges += encoder.add(adjacent_node - first_adjacent_node);
#else
          _cur_compressed_edges += encoder.add(adjacent_node);
#endif
        }

        encoder.flush();
#endif
        return;
      }
    }

    NodeID prev_adjacent_node = first_adjacent_node;
    while (i < neighborhood.size()) {
      const NodeID adjacent_node = get_adjacent_node(neighborhood, i);
      if (adjacent_node == kInvalidNodeID) {
        i += 1;
        continue;
      }

      const NodeID gap = adjacent_node - prev_adjacent_node - 1;
      prev_adjacent_node = adjacent_node;

      write_id(gap);
      if (_has_edge_weights) {
        const EdgeWeight edge_weight = get_edge_weight(neighborhood, i);
        encode_edge_weight(edge_weight, prev_edge_weight);
      }

      i += 1;
    }
  }

private:
#ifdef KAMINPAR_COMPRESSION_ADAPTIVE
  std::vector<NodeID> _sort_buffer;
#endif
  const bool _has_edge_weights;

  heap_profiler::unique_ptr<std::uint8_t> _compressed_edges;
  std::uint8_t *_cur_compressed_edges;
  std::size_t _compressed_data_max_size;

  NodeID _max_degree;
  EdgeWeight _total_edge_weight;

  // Graph compression statistics
  std::size_t _num_high_degree_nodes;
  std::size_t _num_high_degree_parts;
  std::size_t _num_interval_nodes;
  std::size_t _num_intervals;
};

} // namespace kaminpar
