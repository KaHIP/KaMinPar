#pragma once

#include <optional>
#include <vector>

#include <tbb/blocked_range.h>
#include <tbb/enumerable_thread_specific.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>

#include "kaminpar-shm/datastructures/partitioned_graph.h"

#include "kaminpar-common/datastructures/fast_reset_array.h"
#include "kaminpar-common/random.h"

namespace kaminpar::shm::ufm {

struct ProbeResult {
  EdgeWeight gain;
  bool run_search;
};

template <typename G>
std::optional<ProbeResult>
try_interface_probe(const G &graph, PartitionedGraph &partition, const PartitionContext &p_ctx) {
  constexpr NodeID samples = 512;
  if (graph.n() < 8192 || partition.k() < 2 || partition.k() > 64 ||
      (graph.m() < 8ull * graph.n() && graph.max_degree() < 2048)) {
    return std::nullopt;
  }
  std::uint64_t volume = 0, crossing = 0;
  NodeID boundary = 0;
  for (NodeID i = 0; i < samples; ++i) {
    const auto u = static_cast<NodeID>((2ull * i + 1) * graph.n() / (2 * samples));
    const auto home = partition.block(u);
    bool is_boundary = false;
    graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
      volume += w;
      if (partition.block(v) != home) {
        crossing += w;
        is_boundary = true;
      }
    });
    boundary += is_boundary;
  }
  const bool hubs = !graph.is_edge_weighted() && graph.max_degree() > 2048 &&
                    256.0 * graph.m() / graph.n() < graph.max_degree();
  const double min_crossing = hubs ? .025 : .12;
  if (volume == 0 || static_cast<double>(crossing) < min_crossing * volume ||
      boundary < (hubs ? samples / 40 : samples / 4)) {
    return std::nullopt;
  }
  bool has_receiver_space = false;
  for (const BlockID b : partition.blocks()) {
    const BlockWeight weight = partition.block_weight(b);
    if (weight > p_ctx.max_block_weight(b) || weight < p_ctx.min_block_weight(b)) {
      return std::nullopt;
    }
    has_receiver_space |= weight < p_ctx.max_block_weight(b);
  }
  // When every block is full, feasible single moves cannot reveal profitable exchanges.
  if (!has_receiver_space) {
    return std::nullopt;
  }

  // At most one proposal per group of eight IDs. A neighbor's entry is found
  // with an integer division, without initializing a graph-sized gain cache.
  constexpr unsigned group = 8;
  struct Proposal {
    NodeID node = kInvalidNodeID;
    BlockID from, to;
    EdgeWeight gain = 0;
  };
  const NodeID groups = graph.n() / group + (graph.n() % group != 0);
  std::vector<Proposal> proposals(groups);
  const std::uint64_t key = Random::instance().generator()();
  tbb::enumerable_thread_specific<FastResetArray<EdgeWeight, BlockID>> conns([&] {
    return FastResetArray<EdgeWeight, BlockID>(partition.k());
  });
  tbb::parallel_for(tbb::blocked_range<NodeID>(0, groups, 256), [&](const auto &range) {
    auto &conn = conns.local();
    for (NodeID i = range.begin(); i != range.end(); ++i) {
      std::uint64_t x = (i + key) * 0x9e3779b97f4a7c15ull;
      x = (x ^ (x >> 29)) * 0xbf58476d1ce4e5b9ull;
      const auto offset = static_cast<NodeID>(x >> 61);
      if (offset >= graph.n() - group * i) {
        continue;
      }
      const NodeID u = group * i + offset;
      const auto home = partition.block(u);
      graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
        if (u != v) {
          conn[partition.block(v)] += w;
        }
      });
      const auto weight = graph.node_weight(u);
      EdgeWeight best = conn.get(home);
      BlockID to = home;
      for (const auto [b, value] : conn.entries()) {
        if (value > best && weight <= p_ctx.max_block_weight(b) - partition.block_weight(b)) {
          best = value;
          to = b;
        }
      }
      if (to != home) {
        proposals[i] = {u, home, to, best - conn.get(home)};
      }
      conn.clear();
    }
  });

  // Independent proposals keep the snapshot gain exactly. The block transaction
  // checks both bounds for accepted moves that share a donor or receiver.
  const EdgeWeight gain = tbb::parallel_reduce(
      tbb::blocked_range<NodeID>(0, groups, 256),
      EdgeWeight{0},
      [&](const auto &range, EdgeWeight sum) {
        for (auto i = range.begin(); i != range.end(); ++i) {
          const auto &p = proposals[i];
          if (p.gain == 0) {
            continue;
          }
          bool blocked = false;
          graph.adjacent_nodes(p.node, [&](const NodeID v) {
            const auto &other = proposals[v / group];
            blocked =
                other.node == v && (other.gain > p.gain || (other.gain == p.gain && v < p.node));
            return blocked;
          });
          if (!blocked &&
              partition.move(
                  p.node, p.from, p.to, p_ctx.max_block_weight(p.to), p_ctx.min_block_weight(p.from)
              )) {
            sum += p.gain;
          }
        }
        return sum;
      },
      std::plus{}
  );
  const double estimated_cut = .5 * graph.total_edge_weight() * crossing / volume;
  return ProbeResult{gain, group * static_cast<double>(gain) > .003 * estimated_cut};
}
} // namespace kaminpar::shm::ufm
