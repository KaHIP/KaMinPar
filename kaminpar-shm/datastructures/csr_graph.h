/*******************************************************************************
 * Static uncompressed CSR graph data structure.
 *
 * @file:   csr_graph.h
 * @author: Daniel Seemaier
 * @date:   21.09.2021
 ******************************************************************************/
#pragma once

#include <algorithm>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include "kaminpar-shm/datastructures/abstract_graph.h"
#include "kaminpar-shm/kaminpar.h"

#include "kaminpar-common/assert.h"
#include "kaminpar-common/constexpr_utils.h"
#include "kaminpar-common/datastructures/static_array.h"
#include "kaminpar-common/degree_buckets.h"
#include "kaminpar-common/inline.h"
#include "kaminpar-common/ranges.h"

namespace kaminpar::shm {

struct CSRGraphMemory {
  StaticArray<EdgeID> nodes;
  StaticArray<NodeID> edges;
  StaticArray<NodeWeight> node_weights;
  StaticArray<EdgeWeight> edge_weights;
  std::vector<NodeID> buckets;
};

class CSRGraph : public AbstractGraph {
public:
  // Data types used by this graph
  using AbstractGraph::EdgeID;
  using AbstractGraph::EdgeWeight;
  using AbstractGraph::NodeID;
  using AbstractGraph::NodeWeight;

  // Tag for the sequential ctor.
  struct seq {};

  CSRGraph();

  CSRGraph(const Graph &graph);

  CSRGraph(
      StaticArray<EdgeID> nodes,
      StaticArray<NodeID> edges,
      StaticArray<NodeWeight> node_weights = {},
      StaticArray<EdgeWeight> edge_weights = {},
      bool sorted = false
  );

  CSRGraph(
      seq,
      StaticArray<EdgeID> nodes,
      StaticArray<NodeID> edges,
      StaticArray<NodeWeight> node_weights = {},
      StaticArray<EdgeWeight> edge_weights = {},
      bool sorted = false,
      std::vector<NodeID> buckets = std::vector<NodeID>(kNumberOfDegreeBuckets<NodeID> + 1)
  );

  ~CSRGraph() override = default;

  CSRGraph(const CSRGraph &) = delete;
  CSRGraph &operator=(const CSRGraph &) = delete;

  CSRGraph(CSRGraph &&) noexcept = default;
  CSRGraph &operator=(CSRGraph &&) noexcept = default;

  //
  // Size of the graph
  //

  [[nodiscard]] component::Storage storage() const final {
    return component::Storage::CSR;
  }

  [[nodiscard]] inline NodeID n() const final {
    return static_cast<NodeID>(_nodes.size() - 1);
  }

  [[nodiscard]] inline EdgeID m() const final {
    return static_cast<EdgeID>(_edges.size());
  }

  //
  // Node and edge weights
  //

  [[nodiscard]] inline bool is_node_weighted() const final {
    return static_cast<NodeWeight>(n()) != total_node_weight();
  }

  [[nodiscard]] inline NodeWeight node_weight(const NodeID u) const final {
    KASSERT(!is_node_weighted() || u < _node_weights.size());
    return is_node_weighted() ? _node_weights[u] : 1;
  }

  [[nodiscard]] inline NodeWeight max_node_weight() const final {
    return _max_node_weight;
  }

  [[nodiscard]] inline NodeWeight total_node_weight() const final {
    return _total_node_weight;
  }

  void update_total_node_weight() final;

  [[nodiscard]] inline bool is_edge_weighted() const final {
    return static_cast<EdgeWeight>(m()) != total_edge_weight();
  }

  [[nodiscard]] inline EdgeWeight edge_weight(const EdgeID e) const {
    KASSERT(!is_edge_weighted() || e < _edge_weights.size());
    return is_edge_weighted() ? _edge_weights[e] : 1;
  }

  [[nodiscard]] inline EdgeWeight max_edge_weight() const {
    return _max_edge_weight;
  }

  [[nodiscard]] inline EdgeWeight total_edge_weight() const final {
    return _total_edge_weight;
  }

  //
  // Iterators for nodes / edges
  //

  [[nodiscard]] inline IotaRange<NodeID> nodes() const final {
    return {static_cast<NodeID>(0), n()};
  }

  [[nodiscard]] inline IotaRange<EdgeID> edges() const final {
    return {static_cast<EdgeID>(0), m()};
  }

  [[nodiscard]] inline IotaRange<EdgeID> incident_edges(const NodeID u) const {
    KASSERT(u + 1 < _nodes.size());
    return {_nodes[u], _nodes[u + 1]};
  }

  //
  // Node degree
  //

  [[nodiscard]] inline NodeID max_degree() const final {
    return _max_degree;
  }

  [[nodiscard]] inline NodeID degree(const NodeID u) const final {
    return static_cast<NodeID>(_nodes[u + 1] - _nodes[u]);
  }

  //
  // Graph operations not part of the interface
  //

  [[nodiscard]] EdgeID first_edge(const NodeID u) const {
    return _nodes[u];
  }

  [[nodiscard]] EdgeID first_invalid_edge(const NodeID u) const {
    return _nodes[u + 1];
  }

  [[nodiscard]] NodeID edge_target(const EdgeID e) const {
    return _edges[e];
  }

  //
  // Graph operations
  //

private:
  template <bool kWeighted, typename Lambda>
  static KAMINPAR_INLINE void visit_range(
      const EdgeID first,
      const EdgeID last,
      const NodeID *edges,
      const EdgeWeight *weights,
      Lambda &visit
  ) {
    const auto visit_edge = [&](const EdgeID edge) {
      if constexpr (std::is_invocable_v<Lambda &, NodeID, EdgeWeight>) {
        return visit(edges[edge], kWeighted ? weights[edge] : EdgeWeight{1});
      } else {
        return visit(edges[edge]);
      }
    };
    for (EdgeID edge = first; edge < last; ++edge) {
      if constexpr (std::is_void_v<decltype(visit_edge(edge))>) {
        visit_edge(edge);
      } else if (visit_edge(edge)) {
        break;
      }
    }
  }

  static EdgeID bounded_end(const EdgeID first, const EdgeID last, const NodeID limit) {
    return first + std::min<std::common_type_t<EdgeID, NodeID>>(last - first, limit);
  }

  template <bool kWeighted> class AdjacencyView {
  public:
    AdjacencyView(
        std::span<const EdgeID> offsets,
        std::span<const NodeID> edges,
        std::span<const EdgeWeight> weights
    ) : _offsets(offsets), _edges(edges), _weights(weights) {}

    [[nodiscard]] static constexpr bool is_edge_weighted() { return kWeighted; }

    [[nodiscard]] NodeID degree(const NodeID u) const {
      return static_cast<NodeID>(_offsets[u + 1] - _offsets[u]);
    }

    template <typename Lambda>
    KAMINPAR_INLINE void adjacent_nodes(const NodeID u, Lambda &&visit) const {
      KASSERT(u < _offsets.size() && _offsets.size() - u > 1);
      visit_edges(_offsets[u], _offsets[u + 1], visit);
    }

    template <typename Lambda>
    KAMINPAR_INLINE void adjacent_nodes(
        const NodeID u, const NodeID max_num_neighbors, Lambda &&visit
    ) const {
      KASSERT(u < _offsets.size() && _offsets.size() - u > 1);
      const EdgeID first = _offsets[u];
      visit_edges(first, bounded_end(first, _offsets[u + 1], max_num_neighbors), visit);
    }

  private:
    template <typename Lambda>
    KAMINPAR_INLINE void visit_edges(const EdgeID first, const EdgeID last, Lambda &visit) const {
      visit_range<kWeighted>(first, last, _edges.data(), _weights.data(), visit);
    }

    std::span<const EdgeID> _offsets;
    std::span<const NodeID> _edges;
    std::span<const EdgeWeight> _weights;
  };

  template <typename Lambda>
  KAMINPAR_INLINE void visit_edges(const EdgeID first, const EdgeID last, Lambda &visit) const {
    if constexpr (std::is_invocable_v<Lambda &, NodeID, EdgeWeight>) {
      if (is_edge_weighted()) {
        visit_range<true>(first, last, _edges.data(), _edge_weights.data(), visit);
        return;
      }
    }
    visit_range<false>(first, last, _edges.data(), nullptr, visit);
  }

public:
  // Select the weight mode once for a sequence of neighborhood traversals.
  template <typename Lambda> void with_adjacency(Lambda &&visit) const {
    if (is_edge_weighted()) {
      visit(AdjacencyView<true>(_nodes.view(), _edges.view(), _edge_weights.view()));
    } else {
      visit(AdjacencyView<false>(_nodes.view(), _edges.view(), _edge_weights.view()));
    }
  }

  template <typename Lambda>
  KAMINPAR_INLINE void adjacent_nodes(const NodeID u, Lambda &&visit) const {
    KASSERT(u < n());
    visit_edges(_nodes[u], _nodes[u + 1], visit);
  }

  template <typename Lambda>
  KAMINPAR_INLINE void adjacent_nodes(
      const NodeID u, const NodeID max_num_neighbors, Lambda &&visit
  ) const {
    KASSERT(u < n());
    const EdgeID first = _nodes[u];
    visit_edges(first, bounded_end(first, _nodes[u + 1], max_num_neighbors), visit);
  }

  template <typename Lambda> inline void neighbors(const NodeID u, Lambda &&l) const {
    KASSERT(u < n());

    constexpr bool kDontDecodeEdgeWeights = std::is_invocable_v<Lambda, EdgeID, NodeID>;
    constexpr bool kDecodeEdgeWeights = std::is_invocable_v<Lambda, EdgeID, NodeID, EdgeWeight>;
    static_assert(kDontDecodeEdgeWeights || kDecodeEdgeWeights);

    using LambdaReturnType = std::conditional_t<
        kDecodeEdgeWeights,
        std::invoke_result<Lambda, EdgeID, NodeID, EdgeWeight>,
        std::invoke_result<Lambda, EdgeID, NodeID>>::type;
    constexpr bool kNonStoppable = std::is_void_v<LambdaReturnType>;

    const auto decode_neighbors = [&](auto &&decode_edge_weight) {
      const auto invoke_caller = [&](const EdgeID edge) {
        if constexpr (kDecodeEdgeWeights) {
          return l(edge, _edges[edge], decode_edge_weight(edge));
        } else {
          return l(edge, _edges[edge]);
        }
      };

      const EdgeID from = _nodes[u];
      const EdgeID to = _nodes[u + 1];
      for (EdgeID edge = from; edge < to; ++edge) {
        if constexpr (kNonStoppable) {
          invoke_caller(edge);
        } else {
          const bool stop = invoke_caller(edge);
          if (stop) {
            return;
          }
        }
      }
    };

    if (is_edge_weighted()) {
      decode_neighbors([&](const EdgeID edge) { return _edge_weights[edge]; });
    } else {
      decode_neighbors([](const EdgeID) { return 1; });
    }
  }

  //
  // Parallel iteration
  //

  template <typename Lambda> inline void pfor_nodes_range(Lambda &&l) const {
    tbb::parallel_for(tbb::blocked_range<NodeID>(0, n()), std::forward<Lambda>(l));
  }

  template <typename Lambda> inline void pfor_nodes(Lambda &&l) const {
    tbb::parallel_for<NodeID>(0, n(), std::forward<Lambda>(l));
  }

  template <typename Lambda> inline void pfor_edges(Lambda &&l) const {
    tbb::parallel_for<EdgeID>(0, m(), std::forward<Lambda>(l));
  }

  template <typename Lambda>
  inline void pfor_adjacent_nodes(
      const NodeID u, const NodeID max_num_neighbors, const NodeID grainsize, Lambda &&l
  ) const {
    KASSERT(u < n());
    constexpr bool kInvokeDirectly = std::is_invocable_v<Lambda, NodeID, EdgeWeight>;

    const EdgeID from = _nodes[u];
    const NodeID degree = static_cast<NodeID>(_nodes[u + 1] - from);
    const EdgeID to = from + std::min(degree, max_num_neighbors);

    const auto visit_neighbors = [&](auto &&decode_edge_weight) {
      tbb::parallel_for(tbb::blocked_range<EdgeID>(from, to, grainsize), [&](const auto &range) {
        const auto end = range.end();

        invoke_indirect<kInvokeDirectly>(std::forward<Lambda>(l), [&](auto &&l2) {
          for (EdgeID e = range.begin(); e < end; ++e) {
            l2(_edges[e], decode_edge_weight(e));
          }
        });
      });
    };

    if (is_edge_weighted()) {
      visit_neighbors([&](const EdgeID e) { return _edge_weights[e]; });
    } else {
      visit_neighbors([](const EdgeID) { return 1; });
    }
  }

  //
  // Graph permutation
  //

  inline void set_permutation(StaticArray<NodeID> permutation) final {
    _permutation = std::move(permutation);
  }

  [[nodiscard]] inline bool permuted() const final {
    return !_permutation.empty();
  }

  [[nodiscard]] inline NodeID map_original_node(const NodeID u) const final {
    KASSERT(u < _permutation.size());
    return _permutation[u];
  }

  [[nodiscard]] inline StaticArray<NodeID> &&take_raw_permutation() final {
    return std::move(_permutation);
  }

  //
  // Degree buckets
  //

  [[nodiscard]] inline bool sorted() const final {
    return _sorted;
  }

  [[nodiscard]] inline std::size_t number_of_buckets() const final {
    return _number_of_buckets;
  }

  [[nodiscard]] inline std::size_t bucket_size(const std::size_t bucket) const final {
    return _buckets[bucket + 1] - _buckets[bucket];
  }

  [[nodiscard]] inline NodeID first_node_in_bucket(const std::size_t bucket) const final {
    return _buckets[bucket];
  }

  [[nodiscard]] inline NodeID first_invalid_node_in_bucket(const std::size_t bucket) const final {
    return first_node_in_bucket(bucket + 1);
  }

  //
  // Isolated nodes
  //

  void remove_isolated_nodes(NodeID num_isolated_nodes) final;

  NodeID integrate_isolated_nodes() final;

  //
  // Direct member access -- used for some "low level" operations
  //

  [[nodiscard]] inline StaticArray<EdgeID> &raw_nodes() {
    return _nodes;
  }

  [[nodiscard]] inline const StaticArray<EdgeID> &raw_nodes() const {
    return _nodes;
  }

  [[nodiscard]] inline StaticArray<NodeID> &raw_edges() {
    return _edges;
  }

  [[nodiscard]] inline const StaticArray<NodeID> &raw_edges() const {
    return _edges;
  }

  [[nodiscard]] inline StaticArray<NodeWeight> &raw_node_weights() {
    return _node_weights;
  }

  [[nodiscard]] inline const StaticArray<NodeWeight> &raw_node_weights() const {
    return _node_weights;
  }

  [[nodiscard]] inline StaticArray<EdgeWeight> &raw_edge_weights() {
    return _edge_weights;
  }

  [[nodiscard]] inline const StaticArray<EdgeWeight> &raw_edge_weights() const {
    return _edge_weights;
  }

  [[nodiscard]] inline StaticArray<EdgeID> &&take_raw_nodes() {
    return std::move(_nodes);
  }

  [[nodiscard]] inline StaticArray<NodeID> &&take_raw_edges() {
    return std::move(_edges);
  }

  [[nodiscard]] inline StaticArray<NodeWeight> &&take_raw_node_weights() {
    return std::move(_node_weights);
  }

  [[nodiscard]] inline StaticArray<EdgeWeight> &&take_raw_edge_weights() {
    return std::move(_edge_weights);
  }

  [[nodiscard]] inline std::vector<NodeID> &&take_raw_buckets() {
    return std::move(_buckets);
  }

private:
  void init_degree_buckets();

  StaticArray<EdgeID> _nodes;
  StaticArray<NodeID> _edges;
  StaticArray<NodeWeight> _node_weights;
  StaticArray<EdgeWeight> _edge_weights;

  NodeWeight _max_node_weight = kInvalidNodeWeight;
  NodeWeight _total_node_weight = kInvalidNodeWeight;
  EdgeWeight _max_edge_weight = kInvalidEdgeWeight;
  EdgeWeight _total_edge_weight = kInvalidEdgeWeight;

  NodeID _max_degree;

  StaticArray<NodeID> _permutation;
  bool _sorted;
  std::vector<NodeID> _buckets;
  std::size_t _number_of_buckets = 0;
};

namespace debug {

bool validate_graph(const CSRGraph &graph, bool undirected = true, NodeID num_pseudo_nodes = 0);

bool validate_graph(
    const NodeID n,
    const StaticArray<EdgeID> &xadj,
    const StaticArray<NodeID> &adjncy,
    const StaticArray<NodeWeight> &vwgt,
    const StaticArray<EdgeWeight> &adjwgt,
    bool undirected = true,
    NodeID num_pseudo_nodes = 0
);

CSRGraph sort_neighbors(CSRGraph graph);

} // namespace debug

} // namespace kaminpar::shm
