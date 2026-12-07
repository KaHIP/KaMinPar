#pragma once

#include <algorithm>
#include <optional>
#include <utility>
#include <vector>

#include <tbb/blocked_range.h>
#include <tbb/enumerable_thread_specific.h>
#include <tbb/parallel_for.h>

#include "kaminpar-shm/datastructures/graph.h"
#include "kaminpar-shm/datastructures/partitioned_graph.h"

#include "kaminpar-common/datastructures/flat_hash_map.h"

namespace kaminpar::shm::ufm {

template <typename G, typename Refine>
std::optional<bool>
refine_small_boundary(const G &graph, PartitionedGraph &p_graph, Refine &&refine) {
  constexpr NodeID samples = 1024;
  if (graph.n() < 32768 || graph.is_edge_weighted() || p_graph.k() > 64 ||
      graph.m() > 16ull * graph.n()) {
    return std::nullopt;
  }
  auto is_boundary = [&](const NodeID u) {
    const auto home = p_graph.block(u);
    bool boundary = false;
    graph.adjacent_nodes(u, [&](const NodeID v) {
      boundary = p_graph.block(v) != home;
      return boundary;
    });
    return boundary;
  };
  unsigned hits = 0;
  for (NodeID i = 0; i < samples; ++i) {
    if (is_boundary((2ull * i + 1) * graph.n() / (2 * samples)) && ++hits > 2) {
      return std::nullopt;
    }
  }

  tbb::enumerable_thread_specific<std::vector<NodeID>> parts;
  tbb::parallel_for(tbb::blocked_range<NodeID>(0, graph.n(), 2048), [&](const auto &range) {
    auto &local = parts.local();
    for (NodeID u = range.begin(); u != range.end(); ++u) {
      if (is_boundary(u)) {
        local.push_back(u);
      }
    }
  });
  std::vector<NodeID> active;
  std::size_t volume = 0;
  const std::size_t limit = std::min<std::size_t>(100000, graph.n() / 32);
  for (const auto &part : parts) {
    for (const NodeID u : part) {
      if (graph.degree(u) > limit - volume) {
        return std::nullopt;
      }
      volume += graph.degree(u);
      active.push_back(u);
    }
  }
  if (active.empty()) {
    return false;
  }
  const auto frontier = active.size();
  for (std::size_t i = 0; i < frontier; ++i) {
    graph.adjacent_nodes(active[i], [&](const NodeID v) { active.push_back(v); });
  }
  std::sort(active.begin(), active.end());
  active.erase(std::unique(active.begin(), active.end()), active.end());
  const NodeID count = static_cast<NodeID>(active.size());
  const auto k = p_graph.k();
  FlatHashMap<NodeID, NodeID> index(count);
  for (NodeID i = 0; i < count; ++i) {
    index[active[i]] = i;
  }

  // Each omitted vertex has only same-block neighbors outside this boundary.
  // Aggregate omitted vertices into one weighted anchor per original block.
  const NodeID sub_n = count + k;
  std::vector<std::vector<std::pair<NodeID, EdgeWeight>>> rows(sub_n);
  StaticArray<NodeWeight> weights(sub_n, static_array::noinit);
  StaticArray<BlockID> labels(sub_n, static_array::noinit);
  for (BlockID b : p_graph.blocks()) {
    labels[count + b] = b;
    weights[count + b] = p_graph.block_weight(b);
  }
  for (NodeID i = 0; i < count; ++i) {
    const auto u = active[i];
    labels[i] = p_graph.block(u);
    const auto anchor = count + labels[i];
    weights[i] = graph.node_weight(u);
    weights[anchor] -= weights[i];
    EdgeWeight to_omitted = 0;
    graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
      if (const NodeID *j = index.get_if_contained(v)) {
        rows[i].emplace_back(*j, w);
      } else {
        to_omitted += w;
      }
    });
    if (to_omitted > 0) {
      rows[i].emplace_back(anchor, to_omitted);
      rows[anchor].emplace_back(i, to_omitted);
    }
  }
  StaticArray<EdgeID> offsets(sub_n + 1);
  for (NodeID i = 0; i < sub_n; ++i) {
    offsets[i + 1] = offsets[i] + rows[i].size();
  }
  StaticArray<NodeID> adjacent(offsets[sub_n], static_array::noinit);
  StaticArray<EdgeWeight> costs(offsets[sub_n], static_array::noinit);
  for (NodeID i = 0; i < sub_n; ++i) {
    EdgeID j = offsets[i];
    for (const auto [v, w] : rows[i]) {
      adjacent[j] = v;
      costs[j++] = w;
    }
  }
  Graph reduced(
      std::make_unique<CSRGraph>(
          CSRGraph::seq{},
          std::move(offsets),
          std::move(adjacent),
          std::move(weights),
          std::move(costs)
      )
  );
  if (!reduced.csr_graph().is_node_weighted() && reduced.csr_graph().max_node_weight() > 1) {
    return std::nullopt;
  }
  PartitionedGraph sub(reduced, k, std::move(labels));
  const bool improved = refine(sub);
  bool anchor_moved = false;
  for (BlockID b : p_graph.blocks()) {
    anchor_moved |= sub.block(count + b) != b;
  }
  if (anchor_moved) {
    graph.pfor_nodes([&](const NodeID u) {
      const auto from = p_graph.block(u);
      const auto i = std::as_const(index).get_if_contained(u);
      const auto to = sub.block(i ? *i : count + from);
      if (to != from) {
        p_graph.set_block(u, to);
      }
    });
  } else {
    for (NodeID i = 0; i < count; ++i) {
      if (p_graph.block(active[i]) != sub.block(i)) {
        p_graph.set_block(active[i], sub.block(i));
      }
    }
  }
  return improved;
}
} // namespace kaminpar::shm::ufm
