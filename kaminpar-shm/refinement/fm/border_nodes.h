/*******************************************************************************
 * @file:   border_tracker.h
 * @author: Daniel Seemaier
 * @date:   14.03.2023
 ******************************************************************************/
#pragma once

#include <bit>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include <tbb/blocked_range.h>
#include <tbb/enumerable_thread_specific.h>
#include <tbb/parallel_for.h>

#include "kaminpar-shm/datastructures/partitioned_graph.h"
#include "kaminpar-shm/kaminpar.h"
#include "kaminpar-shm/refinement/fm/node_tracker.h"

#include "kaminpar-common/parallel/atomic.h"
#include "kaminpar-common/random.h"

namespace kaminpar::shm::fm {

template <typename GainCache> class BorderNodes {
public:
  BorderNodes(GainCache &gain_cache, NodeTracker &node_tracker)
      : _gain_cache(gain_cache),
        _node_tracker(node_tracker) {}

  void init(const PartitionedGraph &p_graph) {
    init(p_graph, [&] {
      return [&](const NodeID u) {
        return _gain_cache.is_border_node(u, p_graph.block(u));
      };
    });
  }

  template <typename MakePredicate>
  void init(const PartitionedGraph &p_graph, MakePredicate &&make_predicate) {
    tbb::enumerable_thread_specific<std::vector<NodeID>> local_border_nodes;
    tbb::parallel_for(tbb::blocked_range<NodeID>(0, p_graph.n()), [&](const auto &range) {
      auto &nodes = local_border_nodes.local();
      auto is_border = make_predicate();
      for (NodeID u = range.begin(); u != range.end(); ++u) {
        if (is_border(u)) {
          nodes.push_back(u);
        }
        _node_tracker.set(u, NodeTracker::UNLOCKED);
      }
    });

    assign_from_thread_locals(local_border_nodes);
    _next_border_node = 0;
    _permutation_mask = 0;
  }

  template <typename Container>
  void init_precomputed(const PartitionedGraph &p_graph, const Container &border_nodes) {
    _border_nodes.assign(border_nodes.begin(), border_nodes.end());
    tbb::parallel_for<NodeID>(0, p_graph.graph().n(), [&](const NodeID u) {
      _node_tracker.set(u, 0);
    });
    _next_border_node = 0;
    _permutation_mask = 0;
  }

  template <typename Lambda> NodeID poll(const NodeID count, int id, Lambda &&lambda) {
    NodeID polled = 0;

    const NodeID size = static_cast<NodeID>(_border_nodes.size());
    NodeID from = _next_border_node.load(std::memory_order_relaxed);
    while (polled < count && from < size) {
      const NodeID to = from + std::min(count - polled, size - from);
      if (!_next_border_node.compare_exchange_weak(from, to, std::memory_order_relaxed)) {
        continue;
      }

      for (NodeID current = from; current < to; ++current) {
        const NodeID node = _border_nodes[shuffled_index(current)];
        if (_node_tracker.owner(node) == NodeTracker::UNLOCKED && _node_tracker.lock(node, id)) {
          lambda(node);
          ++polled;
        }
      }
      from = _next_border_node.load(std::memory_order_relaxed);
    }

    return polled;
  }

  [[nodiscard]] NodeID get() const {
    const NodeID position = _next_border_node.load(std::memory_order_relaxed);
    return position < _border_nodes.size() ? _border_nodes[shuffled_index(position)] : kInvalidNodeID;
  }

  [[nodiscard]] bool has_more() const {
    return _next_border_node < _border_nodes.size();
  }

  [[nodiscard]] std::size_t remaining() const {
    return _border_nodes.size() - std::min<std::size_t>(_border_nodes.size(), _next_border_node);
  }

  [[nodiscard]] std::size_t size() const {
    return _border_nodes.size();
  }

  void shuffle(const bool permute_on_demand = false) {
    if (permute_on_demand && _border_nodes.size() >= 4096) {
      // Permute the index space independently of worker scheduling. The odd
      // multiplication and xor-shift are bijections on the low bits.
      const unsigned bits = std::bit_width(_border_nodes.size() - 1);
      _permutation_mask = std::numeric_limits<std::size_t>::max() >>
                          (std::numeric_limits<std::size_t>::digits - bits);
      _shift = (bits + 1) / 2;
      auto &rng = Random::instance().generator();
      std::uniform_int_distribution<std::size_t> draw;
      _factor = draw(rng) | 1;
      _offset = draw(rng);
      return;
    }
    _permutation_mask = 0;
    Random::instance().shuffle(_border_nodes.begin(), _border_nodes.end());
  }

private:
  std::size_t shuffled_index(std::size_t i) const {
    if (_permutation_mask != 0) {
      // Cycle walking restricts the permutation to [0, size). Each padding
      // index is visited at most once across a complete traversal.
      do {
        i = (i * _factor + _offset) & _permutation_mask;
        i ^= i >> _shift;
        i = (i * std::size_t{0x9e3779b1}) & _permutation_mask;
        i ^= i >> _shift;
      } while (i >= _border_nodes.size());
    }
    return i;
  }

  void assign_from_thread_locals(
      const tbb::enumerable_thread_specific<std::vector<NodeID>> &local_border_nodes
  ) {
    std::vector<const std::vector<NodeID> *> local_vectors;
    std::vector<std::size_t> offsets;

    std::size_t total_size = 0;
    for (const std::vector<NodeID> &local_nodes : local_border_nodes) {
      local_vectors.push_back(&local_nodes);
      offsets.push_back(total_size);
      total_size += local_nodes.size();
    }

    _border_nodes.resize(total_size);
    tbb::parallel_for<std::size_t>(0, local_vectors.size(), [&](const std::size_t i) {
      std::copy(
          local_vectors[i]->begin(), local_vectors[i]->end(), _border_nodes.begin() + offsets[i]
      );
    });
  }

  GainCache &_gain_cache;
  NodeTracker &_node_tracker;

  parallel::Atomic<NodeID> _next_border_node;
  std::vector<NodeID> _border_nodes;
  std::size_t _permutation_mask = 0;
  std::size_t _factor = 1;
  std::size_t _offset = 0;
  unsigned _shift = 0;
};

} // namespace kaminpar::shm::fm
