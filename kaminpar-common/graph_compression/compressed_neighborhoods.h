/*******************************************************************************
 * Compressed neighborhoods of a static graph.
 *
 * @file:   compressed_neighborhoods.h
 * @author: Daniel Salwasser
 * @date:   08.07.2024
 ******************************************************************************/
#pragma once

#include <array>
#include <bit>
#include <cstring>
#include <type_traits>
#include <utility>

#include "kaminpar-common/constexpr_utils.h"
#include "kaminpar-common/datastructures/compact_static_array.h"
#include "kaminpar-common/datastructures/static_array.h"
#ifdef KAMINPAR_COMPRESSION_BATCH
#include "kaminpar-common/graph_compression/batch_gaps.h"
#endif
#include "kaminpar-common/graph_compression/prefix_varint.h"
#include "kaminpar-common/graph_compression/streamvbyte.h"
#include "kaminpar-common/graph_compression/varint.h"
#ifdef KAMINPAR_COMPRESSION_BLOCKS
#include "kaminpar-common/graph_compression/blocked_offsets.h"
#endif
#include "kaminpar-common/math.h"

#define INVOKE_CALLBACKU(adjacent_node)                                                            \
  if constexpr (kNonStoppable) {                                                                   \
    callback(adjacent_node);                                                                       \
  } else {                                                                                         \
    const bool stop = callback(adjacent_node);                                                     \
    if (stop) [[unlikely]] {                                                                       \
      return true;                                                                                 \
    }                                                                                              \
  }

#define INVOKE_CALLBACKW(adjacent_node)                                                            \
  const SignedEdgeWeight edge_weight_gap = signed_varint_decode<SignedEdgeWeight>(&node_data);     \
  EdgeWeight edge_weight = static_cast<EdgeWeight>(edge_weight_gap + prev_edge_weight);            \
                                                                                                   \
  if constexpr (kNonStoppable) {                                                                   \
    callback(adjacent_node, edge_weight);                                                          \
  } else {                                                                                         \
    const bool stop = callback(adjacent_node, edge_weight);                                        \
    if (stop) [[unlikely]] {                                                                       \
      return true;                                                                                 \
    }                                                                                              \
  }                                                                                                \
                                                                                                   \
  prev_edge_weight = edge_weight;

#define INVOKE_CALLBACK(adjacent_node)                                                             \
  if constexpr (kHasEdgeWeights) {                                                                 \
    INVOKE_CALLBACKW(adjacent_node);                                                               \
  } else {                                                                                         \
    INVOKE_CALLBACKU(adjacent_node);                                                               \
  }

namespace kaminpar {

/*!
 * The neighborhoods of a graph, which are stored in compressed format through variable-length
 * encoding, gap encoding, interval encoding and high-degree encoding.
 *
 * @tparam NodeID The type of integer to use to identify a node.
 * @tparam EdgeID The type of integer to use to identify an edge.
 * @tparam EdgeWeight The type of integer to use for edge weights.
 */
template <typename NodeID, typename EdgeID, typename EdgeWeight> class CompressedNeighborhoods {
  static_assert(std::numeric_limits<NodeID>::is_integer);
  static_assert(std::numeric_limits<EdgeID>::is_integer);
  static_assert(std::numeric_limits<EdgeWeight>::is_integer);

  using SignedNodeID = std::int64_t;
  using SignedEdgeWeight = std::make_signed_t<EdgeWeight>;

  using StreamVByteGapDecoder =
      streamvbyte::StreamVByteDecoder<NodeID, false, streamvbyte::DifferentialCodingKind::D1>;

  using StreamVByteGapAndWeightsDecoder =
      streamvbyte::StreamVByteDecoder<NodeID, true, streamvbyte::DifferentialCodingKind::D2>;

  static constexpr EdgeWeight kDefaultEdgeWeight = 1;

public:
  /*!
   * Whether high-degree encoding is used.
   */
#ifdef KAMINPAR_COMPRESSION_HIGH_DEGREE_ENCODING
  static constexpr bool kHighDegreeEncoding = true;
#else
  static constexpr bool kHighDegreeEncoding = false;
#endif

  /*!
   * The minimum degree of a node to be considered high degree.
   */
  static constexpr NodeID kHighDegreeThreshold = 10000;

  /*!
   * The length of each part when splitting the neighbourhood of a high degree
   * node.
   */
  static constexpr NodeID kHighDegreePartLength = 1000;

  /*!
   * Whether interval encoding is used.
   */
#ifdef KAMINPAR_COMPRESSION_INTERVAL_ENCODING
  static constexpr bool kIntervalEncoding = true;
#else
  static constexpr bool kIntervalEncoding = false;
#endif

  /*!
   * The minimum length of an interval to encode if interval encoding is used.
   */
  static constexpr NodeID kIntervalLengthTreshold = 3;

  /*!
   * Whether StreamVByte encoding is used.
   */
#ifdef KAMINPAR_COMPRESSION_STREAMVBYTE_ENCODING
  static constexpr bool kStreamVByteEncoding = true;
#else
  static constexpr bool kStreamVByteEncoding = false;
#endif

  /*!
   * The minimum number of adjacent nodes required to use StreamVByte encoding.
   */
  static constexpr NodeID kStreamVByteThreshold = 3;

  static_assert(
      !kStreamVByteEncoding || sizeof(NodeID) == sizeof(EdgeWeight),
      "StreamVByte can only be used when the node IDs and edge weights have the same width."
  );

  /*!
   * Constructs a new CompressedNeighborhoods.
   *
   * @param nodes The offsets for each node into the compressed edges where the corresponding
   * adjacent nodes and edge weights are encoded.
   * @param compressed_edges The edges and edge weights in compresed format.
   * @param max_degree The maximum degree of the nodes.
   * @param num_edges The number of edges.
   * @param has_edge_weights Whether edge weights are stored.
   * @param total_edge_weight The total edge weight.
   * @param num_high_degree_nodes The number of nodes that have high degree.
   * @param num_high_degree_parts The total number of parts that result from splitting high degree
   * neighborhoods.
   * @param num_interval_nodes The number of nodes that have at least one interval.
   * @param num_intervals The total number of intervals.
   */
  CompressedNeighborhoods(
      CompactStaticArray<EdgeID> nodes,
      StaticArray<std::uint8_t> compressed_edges,
      const NodeID max_degree,
      const EdgeID num_edges,
      const bool has_edge_weights,
      const EdgeWeight total_edge_weight,
      std::size_t num_high_degree_nodes,
      std::size_t num_high_degree_parts,
      std::size_t num_interval_nodes,
      std::size_t num_intervals
  )
      : _nodes(std::move(nodes)),
        _compressed_edges(std::move(compressed_edges)),
        _num_edges(num_edges),
        _max_degree(max_degree),
        _has_edge_weights(has_edge_weights),
        _total_edge_weight(total_edge_weight),
        _num_high_degree_nodes(num_high_degree_nodes),
        _num_high_degree_parts(num_high_degree_parts),
        _num_interval_nodes(num_interval_nodes),
        _num_intervals(num_intervals) {
    KASSERT(kHighDegreeEncoding || _num_high_degree_nodes == 0);
    KASSERT(kHighDegreeEncoding || _num_high_degree_parts == 0);
    KASSERT(kIntervalEncoding || _num_interval_nodes == 0);
    KASSERT(kIntervalEncoding || _num_intervals == 0);
  }

  CompressedNeighborhoods(const CompressedNeighborhoods &) = delete;
  CompressedNeighborhoods &operator=(const CompressedNeighborhoods &) = delete;

  CompressedNeighborhoods(CompressedNeighborhoods &&) noexcept = default;
  CompressedNeighborhoods &operator=(CompressedNeighborhoods &&) noexcept = default;

  /*!
   * Returns the number of nodes.
   *
   * @return The number of nodes.
   */
  [[nodiscard]] EdgeID num_nodes() const {
    return _nodes.size() - 1;
  }

  /*!
   * Returns the number of edges.
   *
   * @return The number of edges.
   */
  [[nodiscard]] EdgeID num_edges() const {
    return _num_edges;
  }

  /*!
   * Returns whether the edges are weighted.
   *
   * @return Whether the edges are weighted.
   */
  [[nodiscard]] bool has_edge_weights() const {
    return _has_edge_weights;
  }

  /*!
   * Returns the total edge weight.
   *
   * @return The total edge weight.
   */
  [[nodiscard]] EdgeWeight total_edge_weight() const {
    return _total_edge_weight;
  }

  /*!
   * Returns the maximum degree of the nodes.
   *
   * @return The maximum degree of the nodes.
   */
  [[nodiscard]] NodeID max_degree() const {
    return _max_degree;
  }

  /*!
   * Returns the degree of a node.
   *
   * @param node The node whose degree is to be returned.
   * @return The degree of the node.
   */
  [[nodiscard]] NodeID degree(const NodeID node) const {
    const std::uint8_t *data = _compressed_edges.data();
    const auto [start, end] = offset_range(node);
    const std::uint8_t *node_data = data + start;
    const std::uint8_t *next_node_data = data + end;
    if (node_data == next_node_data) [[unlikely]] {
      return 0;
    }

    if constexpr (kIntervalEncoding) {
      const auto header = read_marked(&node_data);
      return header.first;
    } else {
      return read_id(&node_data);
    }
  }

  /*!
   * Decodes the adjacent nodes of a node.
   *
   * @tparam Callback The type of callback to invoke with the adjacent nodes.
   * @param node The node whose adjacent nodes are to be decoded.
   * @param callback The function to invoke with each adjacent node.
   */
  template <typename Callback> void adjacent_nodes(const NodeID node, Callback &&callback) const {
    decode_adjacent_nodes<false>(node, std::forward<Callback>(callback));
  }

#ifdef KAMINPAR_COMPRESSION_ADAPTIVE
  // The interval and gap writers may fill the last vector past degree.
  static constexpr std::size_t kRowPadding = 15;

  // LP already knows the degree. Skip its one- or two-byte header for
  // short unweighted rows, which cannot have a part directory.
  template <std::size_t Size>
  void decode_small_unweighted(
      const NodeID node, const NodeID degree, std::array<NodeID, Size> &out
  ) const {
    static_assert(Size > kRowPadding);
    constexpr auto capacity = Size - kRowPadding;
    static_assert(capacity < 8192); // 6 value bits in the first byte, 7 in the second.
    static_assert(!kHighDegreeEncoding || capacity < kHighDegreeThreshold);
    KASSERT(!_has_edge_weights && degree <= capacity && this->degree(node) == degree);
    if (degree == 0) {
      return;
    }
    const auto *data = _compressed_edges.data() + offset_range(node).first;
    const bool intervals = kIntervalEncoding && (*data & 0x40);
    data += 1 + (*data >> 7);
    decode_edges<false>(data, node, degree, intervals, PaddedWriter{{out.data()}});
  }
#endif

  // The destination must hold degree(node) entries.
  void decode_unweighted(const NodeID node, NodeID *output) const {
    KASSERT(!_has_edge_weights);
    decode<false, true, false>(node, RowWriter{output});
  }

  /*!
   * Decodes a part of the adjacent nodes of a node.
   *
   * @tparam Callback The type of callback to invoke with the neighbor.
   * @param node The node whose neighbors are to be decoded.
   * @param max_num_neighbors The maximum number of adjacent node to be decoded.
   * @param callback The function to invoke with each neighbor.
   */
  template <typename Callback>
  void
  adjacent_nodes(const NodeID node, const NodeID max_num_neighbors, Callback &&callback) const {
    static_assert(std::is_invocable_v<Callback, NodeID, EdgeWeight>);
    constexpr bool kNonStoppable =
        std::is_void_v<std::invoke_result_t<Callback, NodeID, EdgeWeight>>;

    NodeID num_neighbors_visited = 1;
    const auto invoke_and_check = [&](const NodeID v, const EdgeWeight w) {
      bool abort = num_neighbors_visited++ >= max_num_neighbors;

      if constexpr (kNonStoppable) {
        callback(v, w);
      } else {
        abort |= callback(v, w);
      }

      return abort;
    };

    constexpr bool kInvokeDirectly = true;
    constexpr bool kParallel = false;
    if (_has_edge_weights) [[unlikely]] {
      decode<true, kInvokeDirectly, kParallel>(node, [&](const NodeID v, const EdgeWeight w) {
        return invoke_and_check(v, w);
      });
    } else {
      decode<false, kInvokeDirectly, kParallel>(node, [&](const NodeID v) {
        return invoke_and_check(v, kDefaultEdgeWeight);
      });
    }
  }

  /*!
   * Decodes the adjacent nodes of a node in parallel.
   *
   * @tparam Callback The type of callback to invoke with the adjacent nodes.
   * @param node The node whose adjacent nodes are to be decoded.
   * @param callback The function to invoke with each adjacent node.
   */
  template <typename Callback>
  void parallel_adjacent_nodes(const NodeID node, Callback &&callback) const {
    decode_adjacent_nodes<true>(node, std::forward<Callback>(callback));
  }

  /*!
   * Restricts the node array to a specific number of nodes.
   *
   * @param new_num_nodes The new number of nodes.
   */
  void restrict_nodes(const NodeID new_num_nodes) {
    _nodes.restrict(new_num_nodes);
  }

  /*!
   * Unrestricts the node array.
   */
  void unrestrict_nodes() {
    _nodes.unrestrict();
  }

  /*!
   * Returns the used memory space in bytes.
   *
   * @return The used memory space in bytes.
   */
  [[nodiscard]] std::size_t memory_space() const {
    return _nodes.memory_space() + _compressed_edges.size();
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

  /*!
   * Returns ownership of the raw node array.
   *
   * @return Ownership of the raw node array.
   */
  [[nodiscard]] CompactStaticArray<EdgeID> &&take_raw_nodes() {
    return std::move(raw_nodes());
  }

  /*!
   * Returns a reference to the raw node array.
   *
   * @return A reference to the raw node array.
   */
  [[nodiscard]] CompactStaticArray<EdgeID> &raw_nodes() {
#ifdef KAMINPAR_COMPRESSION_BLOCKS
    return _nodes.flat();
#else
    return _nodes;
#endif
  }

  /*!
   * Returns a reference to the raw node array.
   *
   * @return A reference to the raw node array.
   */
  [[nodiscard]] const CompactStaticArray<EdgeID> &raw_nodes() const {
#ifdef KAMINPAR_COMPRESSION_BLOCKS
    return _nodes.flat();
#else
    return _nodes;
#endif
  }

  /*!
   * Returns a reference to the raw compressed edges.
   *
   * @return A reference to the raw compressed edges.
   */
  [[nodiscard]] const StaticArray<std::uint8_t> &raw_compressed_edges() const {
    return _compressed_edges;
  }

private:
  static NodeID read_id(const std::uint8_t **data) {
#ifdef KAMINPAR_COMPRESSION_PREFIX
    return prefix_varint::decode(data);
#elif defined(KAMINPAR_COMPRESSION_ADAPTIVE)
    if (**data < 128) {
      return *(*data)++;
    }
    return static_cast<NodeID>(batch_gaps::read_varint(data));
#else
    return varint_decode<NodeID>(data);
#endif
  }

  static std::pair<NodeID, bool> read_marked(const std::uint8_t **data) {
#ifdef KAMINPAR_COMPRESSION_PREFIX
    const auto value = prefix_varint::decode(data);
    return {static_cast<NodeID>(value >> 1), value & 1};
#else
    return marked_varint_decode<NodeID>(data);
#endif
  }

  struct RowWriter {
    NodeID *next;
    void operator()(NodeID v) {
      *next++ = v;
    }
  };

#ifdef KAMINPAR_COMPRESSION_ADAPTIVE
  struct PaddedWriter : RowWriter {
#ifdef __AVX2__
    void write_interval(const NodeID first, const NodeID length) {
      // The next group or the caller's padding absorbs any excess lanes.
#ifdef __AVX512F__
      for (NodeID j = 0; j < length; j += 16) {
        const auto ids = _mm512_add_epi32(
            _mm512_set1_epi32(first + j),
            _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
        );
        _mm512_storeu_si512(this->next + j, ids);
      }
#else
      for (NodeID j = 0; j < length; j += 8) {
        const auto ids = _mm256_add_epi32(
            _mm256_set1_epi32(first + j), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)
        );
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(this->next + j), ids);
      }
#endif
      this->next += length;
    }
#endif
  };
#endif

  template <typename Callback>
  static std::pair<NodeID, NodeID> read_interval(const std::uint8_t **data) {
#if defined(KAMINPAR_COMPRESSION_ADAPTIVE) && defined(__AVX2__) && defined(__BMI2__) &&            \
    defined(__x86_64__)
    if constexpr (std::is_same_v<std::remove_cvref_t<Callback>, PaddedWriter>) {
      // A short row has fewer than 8192 IDs. Its start gap (at most five
      // bytes) and length gap (at most two) always fit in a single load.
      std::uint64_t word;
      std::memcpy(&word, *data, sizeof(word));
      constexpr auto kBits = 0x7f7f7f7f7f7f7f7full;
      const auto ends = ~word & ~kBits;
      const auto next = ends & (ends - 1); // Clear the first varint terminator.
      const auto first = ends ^ (ends - 1);
      const auto both = next ^ (next - 1);
      *data += 1 + (std::countr_zero(next) >> 3);
      return {_pext_u64(word, first & kBits), _pext_u64(word, (both ^ first) & kBits)};
    }
#endif
    return {read_id(data), read_id(data)};
  }

  template <bool kParallel, typename Callback>
  void decode_adjacent_nodes(const NodeID node, Callback &&callback) const {
    constexpr bool kInvokeDirectly = std::is_invocable_v<Callback, NodeID, EdgeWeight>;

    if (_has_edge_weights) [[unlikely]] {
      decode<true, kInvokeDirectly, kParallel>(node, std::forward<Callback>(callback));
    } else {
      if constexpr (kInvokeDirectly) {
        decode<false, kInvokeDirectly, kParallel>(node, [&](const NodeID v) {
          return callback(v, kDefaultEdgeWeight);
        });
      } else {
        decode<false, kInvokeDirectly, kParallel>(node, [&](auto &&local_decode) {
          callback([&](auto &&actual_callback) {
            local_decode([&](const NodeID v) { return actual_callback(v, kDefaultEdgeWeight); });
          });
        });
      }
    }
  }

  template <bool kHasEdgeWeights, bool kInvokeDirectly, bool kParallel, typename Callback>
  void decode(const NodeID node, Callback &&callback) const {
    const std::uint8_t *data = _compressed_edges.data();
    const auto [start, end] = offset_range(node);
    const std::uint8_t *node_data = data + start;
    const std::uint8_t *next_node_data = data + end;
    if (node_data == next_node_data) [[unlikely]] {
      return;
    }

    auto [degree, has_intervals] = [&] {
      if constexpr (kIntervalEncoding) {
        return read_marked(&node_data);
      } else {
        return std::make_pair(read_id(&node_data), false);
      }
    }();

    if constexpr (kHighDegreeEncoding) {
      const bool split_neighbourhood = degree >= kHighDegreeThreshold;

      if (split_neighbourhood) [[unlikely]] {
        decode_parts<kHasEdgeWeights, kInvokeDirectly, kParallel>(
            node_data, node, degree, std::forward<Callback>(callback)
        );
        return;
      }
    }

    invoke_indirect<kInvokeDirectly>(std::forward<Callback>(callback), [&](auto &&actual_callback) {
      decode_edges<kHasEdgeWeights>(
          node_data,
          node,
          degree,
          has_intervals,
          std::forward<decltype(actual_callback)>(actual_callback)
      );
    });
  }

  template <bool kHasEdgeWeights, bool kInvokeDirectly, bool kParallel, typename Callback>
  void decode_parts(
      const std::uint8_t *node_data, const NodeID node, const NodeID degree, Callback &&callback
  ) const {
    const NodeID num_parts = math::div_ceil(degree, kHighDegreePartLength);
    const auto decode_part = [&](const NodeID part) {
      NodeID part_offset;
      std::memcpy(&part_offset, node_data + part * sizeof(NodeID), sizeof(part_offset));
      bool has_intervals = false;
      if constexpr (kIntervalEncoding) {
        has_intervals = math::is_msb_set(part_offset);
        part_offset &= ~math::kSetMSB<NodeID>;
      }

      const bool last_part = (part + 1) == num_parts;
      const NodeID part_degree =
          last_part ? (degree - part * kHighDegreePartLength) : kHighDegreePartLength;

      const std::uint8_t *part_data = node_data + part_offset;
      return invoke_indirect2<kInvokeDirectly, bool>(
          std::forward<Callback>(callback), [&](auto &&actual_callback) {
            return decode_edges<kHasEdgeWeights>(
                part_data,
                node,
                part_degree,
                has_intervals,
                std::forward<decltype(actual_callback)>(actual_callback)
            );
          }
      );
    };

    if constexpr (kParallel) {
      tbb::parallel_for<NodeID>(0, num_parts, decode_part);
    } else {
      for (NodeID part = 0; part < num_parts; ++part) {
        const bool stop = decode_part(part);
        if (stop) [[unlikely]] {
          return;
        }
      }
    }
  }

  template <bool kHasEdgeWeights, typename Callback>
  bool decode_edges(
      const std::uint8_t *node_data,
      const NodeID node,
      const NodeID degree,
      const bool has_intervals,
      Callback &&callback
  ) const {
    using CallbackReturnType = std::conditional_t<
        kHasEdgeWeights,
        std::invoke_result<Callback, NodeID, EdgeWeight>,
        std::invoke_result<Callback, NodeID>>::type;
    constexpr bool kNonStoppable = std::is_void_v<CallbackReturnType>;

    NodeID remaining_edges = degree;
    EdgeWeight prev_edge_weight = 0;
    if constexpr (kIntervalEncoding) {
      if (has_intervals) {
        NodeID num_intervals = read_id(&node_data) + 1;
        NodeID prev_right_extreme = 0;

        do {
          const auto [left_extreme_gap, length_gap] = read_interval<Callback>(&node_data);

          const NodeID left_extreme = left_extreme_gap + prev_right_extreme;
          const NodeID length = length_gap + kIntervalLengthTreshold;
          prev_right_extreme = left_extreme + (length - 1) + 2;

          if constexpr (!kHasEdgeWeights && requires {
                          callback.write_interval(left_extreme, length);
                        }) {
            callback.write_interval(left_extreme, length);
          } else {
            for (NodeID j = 0; j < length; ++j) {
              INVOKE_CALLBACK(left_extreme + j);
            }
          }

          num_intervals -= 1;
          remaining_edges -= length;
        } while (num_intervals > 0);

        if (remaining_edges == 0) [[unlikely]] {
          return false;
        }
      }
    }

#ifdef KAMINPAR_COMPRESSION_PREFIX
    const SignedNodeID first_gap = zigzag_decode(prefix_varint::decode(&node_data));
#elif defined(KAMINPAR_COMPRESSION_ADAPTIVE)
    const SignedNodeID first_gap = zigzag_decode(batch_gaps::read_varint(&node_data));
#else
    const SignedNodeID first_gap = signed_varint_decode<SignedNodeID>(&node_data);
#endif
    const NodeID first_adjacent_node = static_cast<NodeID>(first_gap + node);
    INVOKE_CALLBACK(first_adjacent_node);
    remaining_edges -= 1;

    if constexpr (kStreamVByteEncoding) {
      if (remaining_edges >= kStreamVByteThreshold) {
        bool stop = false;

        if constexpr (kHasEdgeWeights) {
          StreamVByteGapAndWeightsDecoder decoder(remaining_edges * 2, node_data);
          decoder.decode([&](const NodeID adjacent_node, const EdgeWeight edge_weight) {
            if constexpr (kNonStoppable) {
              callback(adjacent_node, edge_weight);
            } else {
              stop = callback(adjacent_node, edge_weight);
              return stop;
            }
          });
        } else {
#ifdef KAMINPAR_COMPRESSION_ANCHOR
          const NodeID initial = first_adjacent_node;
#else
          constexpr NodeID initial = 0;
#endif
#ifdef KAMINPAR_COMPRESSION_ADAPTIVE
          batch_gaps::Reader reader(node_data, remaining_edges);
          if constexpr (std::is_same_v<std::remove_cvref_t<Callback>, PaddedWriter>) {
            reader.read_batch(initial, callback.next, remaining_edges);
          } else if constexpr (std::is_same_v<std::remove_cvref_t<Callback>, RowWriter>) {
            reader.read(initial, callback.next, remaining_edges);
            callback.next += remaining_edges;
          } else {
            NodeID prev = initial;
            constexpr NodeID kBatchSize = 16;
            std::uint32_t batch[kBatchSize];
            while (remaining_edges) {
              const auto count = std::min(kBatchSize, remaining_edges);
              reader.read_batch(prev, batch, count);
              for (NodeID j = 0; j < count; ++j) {
                INVOKE_CALLBACKU(batch[j]);
              }
              remaining_edges -= count;
              prev = batch[count - 1];
            }
          }
#else
#ifdef KAMINPAR_COMPRESSION_BATCH
          if constexpr (std::is_same_v<std::remove_cvref_t<Callback>, RowWriter>) {
            batch_gaps::stream(node_data, initial, callback.next, remaining_edges);
            callback.next += remaining_edges;
            return false;
          }
#endif
          StreamVByteGapDecoder decoder(remaining_edges, node_data);
          decoder.decode([&](const NodeID adjacent_node) {
            if constexpr (kNonStoppable) {
              callback(initial + adjacent_node);
            } else {
              stop = callback(initial + adjacent_node);
              return stop;
            }
          });
#endif
        }

        return stop;
      }
    }

    NodeID prev_adjacent_node = first_adjacent_node;
    while (remaining_edges > 0) {
      const NodeID gap = read_id(&node_data);
      const NodeID adjacent_node = gap + prev_adjacent_node + 1;

      INVOKE_CALLBACK(adjacent_node);
      prev_adjacent_node = adjacent_node;
      remaining_edges -= 1;
    }

    return false;
  }

private:
  std::pair<EdgeID, EdgeID> offset_range(const std::size_t u) const {
#ifdef KAMINPAR_COMPRESSION_BLOCKS
    return _nodes.range(u);
#elif defined(KAMINPAR_COMPRESSION_FIXED)
    // CompactStaticArray reserves one full load at its last element.
    const std::size_t width = _nodes.byte_width();
    const auto *p = _nodes.data() + u * width;
    EdgeID a, b;
    std::memcpy(&a, p, sizeof(a));
    std::memcpy(&b, p + width, sizeof(b));
    const auto mask = std::numeric_limits<EdgeID>::max() >> (8 * (sizeof(EdgeID) - width));
    return {a & mask, b & mask};
#else
    return {_nodes[u], _nodes[u + 1]};
#endif
  }

#ifdef KAMINPAR_COMPRESSION_BLOCKS
  BlockedOffsets<EdgeID> _nodes;
#else
  CompactStaticArray<EdgeID> _nodes;
#endif
  StaticArray<std::uint8_t> _compressed_edges;

  EdgeID _num_edges;
  NodeID _max_degree;

  bool _has_edge_weights;
  EdgeWeight _total_edge_weight;

  std::size_t _num_high_degree_nodes;
  std::size_t _num_high_degree_parts;
  std::size_t _num_interval_nodes;
  std::size_t _num_intervals;
};

} // namespace kaminpar
