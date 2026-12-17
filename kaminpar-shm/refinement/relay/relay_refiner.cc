/**
 * @file relay_refiner.cc
 * @brief Searches transfers whose destination can make room by forwarding weight.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tbb/blocked_range.h>
#include <tbb/enumerable_thread_specific.h>
#include <tbb/parallel_for.h>

#include "kaminpar-shm/graph/graph.h"
#include "kaminpar-shm/refinement/catalog.h"
#include "kaminpar-shm/refinement/refiner.h"
#include "kaminpar-shm/refinement/relay/polish.h"
#include "kaminpar-shm/refinement/relay/prefix_matcher.h"
#include "kaminpar-shm/refinement/relay/transfer_chain.h"

#include "kaminpar-common/datastructures/fast_reset_array.h"
#include "kaminpar-common/random.h"
#include "kaminpar-common/timer.h"

namespace kaminpar::shm {
namespace {

using relay::Front;
using relay::Prefix;
using relay::Score;

struct Seed {
  NodeID node;
  BlockID target;
  Score gain;
  std::uint64_t rank;
};

// SplitMix64 finalizer. Sampling depends on the vertex and round, not TBB scheduling.
std::uint64_t sample_rank(std::uint64_t x) {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Keep half of the budget for high-gain seeds and sample the rest uniformly.
// A discarded seed cannot become eligible when merging two such samples.
void trim(std::vector<Seed> &seeds, const std::size_t count) {
  if (seeds.size() <= count) {
    return;
  }
  const auto middle = seeds.begin() + count / 2;
  std::nth_element(seeds.begin(), middle, seeds.end(), [](const Seed &l, const Seed &r) {
    return std::tie(l.gain, l.rank) > std::tie(r.gain, r.rank);
  });
  std::nth_element(middle, seeds.begin() + count, seeds.end(), [](const Seed &l, const Seed &r) {
    return l.rank < r.rank;
  });
  seeds.resize(count);
}

template <typename Graph>
std::vector<std::vector<Seed>> sample_seeds(
    const Graph &graph,
    const PartitionedGraph &p_graph,
    const std::size_t keep,
    const std::size_t budget,
    const std::uint64_t salt,
    std::vector<NodeID> *pool
) {
  SCOPED_TIMER("Sample boundary");
  const bool first = pool && pool->empty();
  const std::size_t n = pool && !first ? pool->size() : graph.n();
  struct Local {
    FastResetArray<Score> ratings;
    std::unordered_map<BlockID, std::vector<Seed>> seeds;
  };
  tbb::enumerable_thread_specific<Local> locals([&] {
    return Local{FastResetArray<Score>(p_graph.k()), {}};
  });

  tbb::parallel_for(tbb::blocked_range<std::size_t>(0, n, 256), [&](const auto &range) {
    auto &[ratings, seeds] = locals.local();
    for (std::size_t i = range.begin(); i != range.end(); ++i) {
      const NodeID u = pool && !first ? (*pool)[i] : static_cast<NodeID>(i);
      if (graph.degree(u) > budget) {
        continue;
      }
      const BlockID from = p_graph.block(u);
      BlockID to = from;
      Score internal = 0, best = 0;
      graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
        const BlockID b = p_graph.block(v);
        if (b == from) {
          internal += v == u ? 0 : w;
        } else {
          const Score rating = ratings[b] += w;
          if (rating > best) {
            best = rating;
            to = b;
          }
        }
      });
      if (to != from) {
        auto &row = seeds[from];
        row.push_back({u, to, best - internal, sample_rank(salt + u)});
        if (row.size() >= 4 * keep) {
          trim(row, keep);
        }
      }
      ratings.clear();
    }
  });

  std::vector<std::vector<Seed>> samples(p_graph.k());
  for (auto &local : locals) {
    for (auto &[block, row] : local.seeds) {
      auto &target = samples[block];
      target.insert(target.end(), row.begin(), row.end());
      trim(target, keep);
    }
  }
  if (first) {
    for (const auto &row : samples) {
      for (const Seed &seed : row) {
        pool->push_back(seed.node);
      }
    }
  }
  return samples;
}

// On large levels, scan the whole graph once. In later rounds re-rate
// the sample and explore the neighborhood of accepted transfers. Avoid
// flooding the sample with all the neighbors of a hub.
void update_pool(const Graph &graph, std::span<const NodeID> changed, std::vector<NodeID> &pool) {
  reified(graph, [&](const auto &g) {
    for (const NodeID u : changed) {
      pool.push_back(u);
      if (g.degree(u) <= 32) {
        g.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight) { pool.push_back(v); });
      }
    }
  });
  std::sort(pool.begin(), pool.end());
  pool.erase(std::unique(pool.begin(), pool.end()), pool.end());
}

struct Vertex {
  Score gain;
  double scale;
  bool closed;
};

struct Workspace {
  DynamicFlatMap<NodeID, Vertex> state;
  std::vector<std::tuple<double, Score, NodeID>> queue;
};

// A heavy transfer may need several light vertices from different parts
// of the receiving block to make room. Group them by destination and
// order each group by gain per unit of weight released.
template <typename Graph>
std::vector<Front> scatter(
    const Graph &graph,
    const PartitionedGraph &p_graph,
    const BlockID from,
    std::vector<Seed> candidates,
    const std::size_t sample_size,
    const std::size_t count,
    const std::size_t length,
    const std::size_t budget
) {
  trim(candidates, sample_size);
  const auto density = [&](const Seed &s) {
    return static_cast<double>(s.gain) / std::max<NodeWeight>(1, p_graph.node_weight(s.node));
  };
  const auto better = [&](const Seed &l, const Seed &r) {
    return std::pair{density(l), l.node} > std::pair{density(r), r.node};
  };
  std::sort(candidates.begin(), candidates.end(), [&](const Seed &l, const Seed &r) {
    return l.target == r.target ? better(l, r) : l.target < r.target;
  });

  std::vector<std::span<const Seed>> groups;
  for (std::size_t i = 0; i < candidates.size();) {
    std::size_t j = i + 1;
    while (j < candidates.size() && candidates[i].target == candidates[j].target) {
      ++j;
    }
    if (j - i >= 2) {
      groups.emplace_back(candidates.data() + i, j - i);
    }
    i = j;
  }
  // Bound the number of partners even if the block touches many others.
  std::sort(groups.begin(), groups.end(), [&](auto l, auto r) {
    return better(l.front(), r.front());
  });
  if (groups.size() > count) {
    groups.resize(count);
  }

  std::vector<Front> result;
  DynamicFlatMap<NodeID, bool> selected;
  for (const auto group : groups) {
    Front front{from, group.front().target, {}, {}};
    selected.clear();
    Prefix prefix{};
    std::size_t remaining = budget;
    for (const auto &s : group) {
      if (graph.degree(s.node) > remaining) {
        continue;
      }
      remaining -= graph.degree(s.node);
      prefix.weight += p_graph.node_weight(s.node);
      prefix.gain += s.gain;
      // Both individual gains charged this edge as newly cut. It remains
      // internal as soon as the second endpoint joins the prefix.
      graph.adjacent_nodes(s.node, [&](const NodeID v, const EdgeWeight w) {
        if (selected.contains(v)) {
          prefix.gain += 2 * static_cast<Score>(w);
        }
      });
      selected[s.node] = true;
      front.nodes.push_back(s.node);
      front.profile.push_back(prefix);
      if (front.nodes.size() == length) {
        break;
      }
    }
    if (front.nodes.size() >= 2) {
      result.push_back(std::move(front));
    }
  }
  return result;
}

// Grow a connected sequence inside one source block. Vertices can enter the
// queue with negative gain. The cumulative profile retains all breakpoints,
// including losses that can be paid for by a different transfer.
template <typename Graph>
void grow(
    const Graph &graph,
    const PartitionedGraph &p_graph,
    const Seed seed,
    const std::size_t length,
    std::size_t budget,
    Workspace &workspace,
    Front &front
) {
  auto &[state, queue] = workspace;
  state.clear();
  queue.clear();
  front.nodes.reserve(length);
  front.profile.reserve(length);
  const BlockWeight limit =
      std::max(p_graph.node_weight(seed.node), p_graph.block_weight(front.from) / 3);
  // Salt the final tie-break to explore different contours on plateaus.
  const NodeID mask = static_cast<NodeID>(seed.rank);
  state[seed.node] = {seed.gain, 1, false};
  auto top = std::tuple<double, Score, NodeID>{0, seed.gain, seed.node ^ mask};
  bool ready = true;
  Prefix prefix{};
  budget -= graph.degree(seed.node);

  while ((ready || !queue.empty()) && front.nodes.size() < length) {
    if (!ready) {
      std::pop_heap(queue.begin(), queue.end());
      top = queue.back();
      queue.pop_back();
    }
    const auto [priority, delta, key] = top;
    ready = false;
    const NodeID u = key ^ mask;
    auto &current = state[u];
    if (current.closed || current.gain != delta) {
      continue;
    }
    current.closed = true;
    if (p_graph.node_weight(u) > limit - prefix.weight) {
      continue;
    }
    prefix.weight += p_graph.node_weight(u);
    prefix.gain += delta;
    front.nodes.push_back(u);
    front.profile.push_back(prefix);
    if (front.nodes.size() == length) {
      break;
    }

    graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
      if (p_graph.block(v) != front.from) {
        return;
      }
      if (graph.degree(v) > budget && !state.contains(v)) {
        return;
      }
      auto &entry = state[v];
      if (entry.closed) {
        return;
      }
      if (entry.scale == 0) {
        budget -= graph.degree(v);
        Score degree = 0;
        graph.adjacent_nodes(v, [&](const NodeID z, const EdgeWeight weight) {
          const BlockID b = p_graph.block(z);
          if (z != v) {
            degree += weight;
            entry.gain += b == front.to ? weight : b == front.from ? -weight : 0;
          }
        });
        entry.scale = 1.0 / std::sqrt(static_cast<double>(std::max<Score>(1, degree)));
      }
      entry.gain += 2 * static_cast<Score>(w);
      auto item = std::tuple<double, Score, NodeID>{entry.gain * entry.scale, entry.gain, v ^ mask};
      if (!ready) {
        if (queue.empty() || item > queue.front()) {
          top = item;
          ready = true;
          return;
        }
      } else if (item > top) {
        std::swap(top, item);
      }
      queue.push_back(item);
      std::push_heap(queue.begin(), queue.end());
    });
  }
}

// Ignore edges between the two transfers for a cheap upper bound. With x
// increasing, the interval of compatible y weights slides to the right.
// A monotone queue finds the best compatible sum in O(|first| + |second|).
Score upper_bound_gain(
    const Front &first, const Front &second, const relay::Limits &limits, std::vector<Prefix> &queue
) {
  queue.clear();
  std::size_t head = 0, index = 0;
  Score best = 0;
  for (const auto &[x, gain] : first.profile) {
    if (x > limits.max_first) {
      break;
    }
    while (index < second.profile.size()) {
      const Prefix next = second.profile[index];
      if (next.weight > limits.max_second || next.weight - x > limits.max_outgoing) {
        break;
      }
      while (queue.size() > head && queue.back().gain <= next.gain) {
        queue.pop_back();
      }
      queue.push_back(next);
      ++index;
    }
    while (head < queue.size() && x - queue[head].weight > limits.max_incoming) {
      ++head;
    }
    if (head < queue.size()) {
      best = std::max(best, gain + queue[head].gain);
    }
  }
  return best;
}

struct Proposal {
  Score bound;
  std::size_t first;
  std::size_t second;
};

constexpr std::size_t kSingle = std::numeric_limits<std::size_t>::max();

std::vector<Proposal> pair_fronts(
    const PartitionedGraph &p_graph,
    const PartitionContext &p_ctx,
    const std::vector<Front> &fronts,
    const std::vector<std::size_t> &offset,
    const std::size_t max_hops
) {
  SCOPED_TIMER("Pair fronts");
  // Avoid scanning two profiles when even their independent maxima cannot
  // beat the current partner. A negative maximum is useful for pruning.
  std::vector<Score> peak(fronts.size());
  tbb::parallel_for(std::size_t{0}, fronts.size(), [&](const std::size_t i) {
    const auto &profile = fronts[i].profile;
    peak[i] =
        std::max_element(profile.begin(), profile.end(), [](const Prefix &l, const Prefix &r) {
          return l.gain < r.gain;
        })->gain;
  });
  std::vector<std::vector<Proposal>> by_front(fronts.size());
  tbb::parallel_for(tbb::blocked_range<std::size_t>(0, fronts.size(), 8), [&](const auto &range) {
    std::vector<Prefix> queue;
    for (std::size_t i = range.begin(); i < range.end(); ++i) {
      if (peak[i] <= 0) {
        continue;
      }
      const Front &first = fronts[i];
      const BlockID a = first.from, b = first.to;
      const relay::Limits direct(p_graph, p_ctx, a, b, a);
      Score single = 0;
      for (const auto &[mass, gain] : first.profile) {
        if (mass > direct.max_incoming) {
          break;
        }
        single = std::max(single, gain);
      }

      auto &proposals = by_front[i];
      // Retain a partner for every possible destination, so a failed swap
      // does not prevent a relay through a different border of block b.
      for (std::size_t j = offset[b]; max_hops > 1 && j < offset[b + 1]; ++j) {
        const Front &second = fronts[j];
        const Score optimistic = peak[i] + peak[j];
        if (optimistic <= 0) {
          continue;
        }
        const auto it = std::find_if(proposals.begin(), proposals.end(), [&](const Proposal &p) {
          return fronts[p.second].to == second.to;
        });
        if (it != proposals.end() && it->bound >= optimistic) {
          continue;
        }
        const Score bound =
            upper_bound_gain(first, second, relay::Limits(p_graph, p_ctx, a, b, second.to), queue);
        if (bound <= 0) {
          continue;
        }
        if (it == proposals.end()) {
          proposals.push_back({bound, i, j});
        } else if (bound > it->bound) {
          *it = {bound, i, j};
        }
      }
      if (single > 0) {
        proposals.push_back({single, i, kSingle});
      }
    }
  });

  std::vector<Proposal> result;
  for (const auto &row : by_front) {
    result.insert(result.end(), row.begin(), row.end());
  }
  std::sort(result.begin(), result.end(), [](const Proposal &l, const Proposal &r) {
    return std::tie(l.bound, l.first, l.second) > std::tie(r.bound, r.first, r.second);
  });
  return result;
}

void commit(
    PartitionedGraph &p_graph,
    const PartitionContext &p_ctx,
    const std::vector<Front> &fronts,
    const std::vector<Proposal> &proposals,
    std::vector<NodeID> &changed
) {
  SCOPED_TIMER("Match prefixes");
  relay::PrefixMatcher matcher;
  for (const auto &proposal : proposals) {
    const Front &first = fronts[proposal.first];
    if (p_graph.block(first.nodes.front()) != first.from) {
      continue;
    }

    BlockID to = first.from;
    std::span<const NodeID> second;
    if (proposal.second != kSingle) {
      const Front &other = fronts[proposal.second];
      second = other.nodes;
      to = other.to;
      if (p_graph.block(second.front()) != other.from) {
        continue;
      }
    }

    // Only the order comes from the parallel phase. Solve the coupled
    // problem on the current partition, including all earlier commits.
    const auto match =
        matcher.best_move(p_graph, p_ctx, first.from, first.to, to, first.nodes, second);
    if (match.gain > 0) {
      for (std::size_t i = 0; i < match.first; ++i) {
        p_graph.set_block(first.nodes[i], first.to);
        changed.push_back(first.nodes[i]);
      }
      for (std::size_t i = 0; i < match.second; ++i) {
        p_graph.set_block(second[i], to);
        changed.push_back(second[i]);
      }
    }
  }
}

class RelayRefiner final : public Refiner {
public:
  explicit RelayRefiner(const RefinerInputs inputs)
      : _config(inputs.config.relay),
        _final_k(inputs.partition.k) {}

  std::string name() const final {
    return "Relay Refinement";
  }

  bool refine(PartitionedGraph &p_graph, const PartitionContext &p_ctx) final {
    SCOPED_TIMER("Relay Refinement");
    if (p_graph.k() < 2 || p_graph.n() == 0 || _config.num_seed_nodes == 0 ||
        _config.max_prefix_length == 0 || _config.num_rounds == 0 || _config.max_hops == 0 ||
        (_config.final_only && (p_graph.graph().level() != 0 || p_graph.k() != _final_k))) {
      return false;
    }
    for (const BlockID b : p_graph.blocks()) {
      if (p_graph.block_weight(b) < p_ctx.min_block_weight(b) ||
          p_graph.block_weight(b) > p_ctx.max_block_weight(b)) {
        return false;
      }
    }

    // Taper the search on coarse levels and for large k. Keep the aggregate
    // number of prefix entries linear in the graph and block count.
    const std::size_t size = p_graph.n() / p_graph.k();
    const auto scale = std::max<std::size_t>(48, std::ceil(std::sqrt(size) / 3));
    const auto count =
        std::min({_config.num_seed_nodes, scale, std::max<std::size_t>(4, 1 + size / 16)});
    const auto length = std::min({_config.max_prefix_length, 4 * scale, 1 + 4 * size / count});
    const std::size_t budget = std::max<std::size_t>(4096, 64 * length);
    const std::size_t scatter_size = std::min(_config.max_scattered_candidates, 64 * count);
    const bool use_pool = _config.num_rounds > 1 && size >= 256 * count;
    std::vector<NodeID> pool;
    tbb::enumerable_thread_specific<Workspace> workspaces;

    bool improved = false;
    for (std::size_t round = 0; round < _config.num_rounds; ++round) {
      const auto salt = sample_rank(static_cast<unsigned>(Random::get_seed()) + round);
      std::vector<std::size_t> offset(p_graph.k() + 1);
      std::vector<Front> fronts;
      reified(p_graph.graph(), [&](const auto &graph) {
        const auto keep = std::max(scatter_size, use_pool && pool.empty() ? 6 * count : count);
        auto seeds = sample_seeds(graph, p_graph, keep, budget, salt, use_pool ? &pool : nullptr);
        std::vector<std::vector<Front>> scattered(p_graph.k());
        tbb::parallel_for(BlockID{0}, p_graph.k(), [&](const BlockID a) {
          auto &row = seeds[a];
          if (scatter_size >= 2 && length >= 2 && row.size() >= 2) {
            scattered[a] = scatter(
                graph,
                p_graph,
                a,
                row,
                scatter_size,
                std::min<std::size_t>(16, count),
                length,
                budget
            );
          }
          trim(row, count);
          std::sort(row.begin(), row.end(), [](const Seed &l, const Seed &r) {
            return l.node < r.node;
          });
        });
        for (const BlockID a : p_graph.blocks()) {
          for (const auto &seed : seeds[a]) {
            fronts.push_back({a, seed.target, {}, {}});
          }
          for (auto &front : scattered[a]) {
            fronts.push_back(std::move(front));
          }
          offset[a + 1] = fronts.size();
        }

        SCOPED_TIMER("Grow fronts");
        tbb::parallel_for(std::size_t{0}, fronts.size(), [&](const std::size_t i) {
          Front &front = fronts[i];
          if (!front.nodes.empty()) {
            return;
          }
          const auto &seed = seeds[front.from][i - offset[front.from]];
          grow(graph, p_graph, seed, length, budget, workspaces.local(), front);
        });
      });

      const auto proposals = pair_fronts(p_graph, p_ctx, fronts, offset, _config.max_hops);
      std::vector<NodeID> changed;
      relay::extend_transfers(p_graph, p_ctx, fronts, offset, _config.max_hops, changed);
      commit(p_graph, p_ctx, fronts, proposals, changed);
      if (changed.empty()) {
        break;
      }
      improved = true;
      if (use_pool && round + 1 < _config.num_rounds) {
        update_pool(p_graph.graph(), changed, pool);
      }
    }
    if (_config.polish && p_graph.graph().level() == 0 && p_graph.k() == _final_k) {
      improved |= relay::polish(p_graph, p_ctx);
    }
    return improved;
  }

private:
  RelayRefinementContext _config;
  BlockID _final_k;
};

void print_config(const RefinementContext &r_ctx, std::ostream &out) {
  if (r_ctx.includes_algorithm(RefinementAlgorithm::RELAY)) {
    out << "Relay refinement:\n"
        << "  Maximum rounds:             " << r_ctx.relay.num_rounds << "\n"
        << "  Seeds per block:            " << r_ctx.relay.num_seed_nodes << "\n"
        << "  Maximum prefix length:      " << r_ctx.relay.max_prefix_length << "\n"
        << "  Scattered candidates:       " << r_ctx.relay.max_scattered_candidates << "\n"
        << "  Maximum transfers:          " << r_ctx.relay.max_hops << "\n"
        << "  Final level only:           " << (r_ctx.relay.final_only ? "yes" : "no") << "\n"
        << "  Polish final partition:     " << (r_ctx.relay.polish ? "yes" : "no") << "\n";
  }
}

} // namespace

constinit const RefinerComponent relay_refiner_component{
    .id = RefinementAlgorithm::RELAY,
    .name = "relay",
    .aliases = {},
    .capabilities =
        {.storage = component::Storage::ANY,
         .minimum_weights = component::MinimumWeights::SUPPORTED,
         .restricted_communities = false},
    .make = [](RefinerInputs inputs) -> std::unique_ptr<Refiner> {
      return std::make_unique<RelayRefiner>(inputs);
    },
    .print_config = print_config,
};

} // namespace kaminpar::shm
