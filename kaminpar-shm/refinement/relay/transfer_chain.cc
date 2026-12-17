/**
 * @file transfer_chain.cc
 * @brief Propagates a capacity deficit along a short path of vertex transfers.
 */
#include "kaminpar-shm/refinement/relay/transfer_chain.h"

#include <algorithm>
#include <array>

#include <tbb/parallel_for.h>

#include "kaminpar-shm/graph/graph.h"

#include "kaminpar-common/timer.h"

namespace kaminpar::shm::relay {
namespace {

// Among prefixes that release at least w, a maximum-gain prefix occurs
// at a suffix maximum. Separate prefixes that fit at their destination
// from those that require another transfer. Store zero-based indices.
struct Offers {
  std::vector<std::size_t> terminal;
  std::vector<std::size_t> continuing;

  void build(const Front &front, const BlockWeight slack) {
    for (std::size_t i = front.profile.size(); i-- > 0;) {
      const auto [weight, gain] = front.profile[i];
      auto &choices = weight <= slack ? terminal : continuing;
      if (choices.empty() || gain >= front.profile[choices.back()].gain) {
        choices.push_back(i);
      }
    }
    std::reverse(terminal.begin(), terminal.end());
    std::reverse(continuing.begin(), continuing.end());
  }
};

struct Step {
  const Front *front;
  std::size_t index;

  Prefix prefix() const {
    return front->profile[index];
  }
};

struct Path {
  std::array<Step, RelayRefinementContext::kMaxHops> steps{};
  std::size_t size = 0;
  Score gain = 0;
  BlockWeight deficit = 0;

  Path extend(const Step step, const BlockWeight remaining) const {
    Path result = *this;
    result.steps[result.size++] = step;
    result.gain += step.prefix().gain;
    result.deficit = remaining;
    return result;
  }

  // Only the starting block may reappear, and then only as the endpoint.
  bool visited(const BlockID block) const {
    for (std::size_t i = 1; i < size; ++i) {
      if (steps[i].front->from == block) {
        return true;
      }
    }
    return false;
  }
};

bool better(const Path &l, const Path &r) {
  return l.gain > r.gain || (l.gain == r.gain && l.deficit < r.deficit);
}

void retain_best(std::vector<Path> &paths, const std::size_t count) {
  if (paths.size() > count) {
    std::partial_sort(paths.begin(), paths.begin() + count, paths.end(), better);
    paths.resize(count);
  }
}

struct Search {
  const PartitionedGraph &graph;
  const PartitionContext &ctx;
  std::span<const Front> fronts;
  std::span<const std::size_t> offset;
  std::span<const Offers> offers;
  std::size_t max_hops;

  BlockWeight slack(const BlockID b) const {
    return ctx.max_block_weight(b) - graph.block_weight(b);
  }

  BlockWeight available(const BlockID b) const {
    return graph.block_weight(b) - ctx.min_block_weight(b);
  }

  void find(const std::size_t start, std::vector<Path> &solutions) const {
    const Front &first = fronts[start];
    if (offers[start].continuing.empty()) {
      return;
    }
    const Step initial{&first, offers[start].continuing.front()};
    const auto [weight, gain] = initial.prefix();
    // A cycle can restore the starting block to its lower bound.
    if (gain <= 0) {
      return;
    }

    // Keep a small beam of profitable partial paths. A continuation may
    // lose cut quality, provided the partial path can pay for that loss.
    std::vector<Path> beam{Path{}.extend(initial, weight - slack(first.to))}, next;
    for (std::size_t depth = 2; depth <= max_hops && !beam.empty(); ++depth) {
      next.clear();
      for (const Path &path : beam) {
        const Step previous = path.steps[path.size - 1];
        const BlockID b = previous.front->to;
        const BlockWeight limit = available(b) + previous.prefix().weight;
        for (std::size_t i = offset[b]; i < offset[b + 1]; ++i) {
          const Front &front = fronts[i];
          const bool closes = front.to == first.from;
          if (path.visited(front.to) || (depth == 2 && closes)) {
            continue;
          }

          const auto consider = [&](const std::vector<std::size_t> &choices) {
            const auto it = std::lower_bound(
                choices.begin(), choices.end(), path.deficit, [&](std::size_t j, BlockWeight need) {
                  return front.profile[j].weight < need;
                }
            );
            if (it == choices.end()) {
              return;
            }
            const Step step{&front, *it};
            const auto [mass, delta] = step.prefix();
            if (mass > limit || path.gain + delta <= 0) {
              return;
            }
            const BlockWeight remaining = mass - slack(front.to);
            if (remaining <= (closes ? weight : 0) && depth >= 3) {
              solutions.push_back(path.extend(step, 0));
            } else if (remaining > 0 && !closes && depth < max_hops) {
              next.push_back(path.extend(step, remaining));
            }
          };
          if (depth >= 3) {
            consider(offers[i].terminal);
          }
          if (closes || depth < max_hops) {
            consider(offers[i].continuing);
          }
        }
      }
      retain_best(next, 4);
      retain_best(solutions, 2);
      beam.swap(next);
    }
  }

  bool feasible(const Path &path) const {
    const Step last = path.steps[path.size - 1];
    const bool cycle = last.front->to == path.steps.front().front->from;
    if (!cycle && last.prefix().weight > slack(last.front->to)) {
      return false;
    }
    BlockWeight incoming = cycle ? last.prefix().weight : 0;
    for (std::size_t i = 0; i < path.size; ++i) {
      const Step step = path.steps[i];
      const BlockWeight delta = incoming - step.prefix().weight;
      if (delta > slack(step.front->from) || -delta > available(step.front->from)) {
        return false;
      }
      incoming = step.prefix().weight;
    }
    return true;
  }
};

// Simulate the moves in order. Looking up the virtual label of the other
// endpoint makes the gains telescope, including all interactions inside
// and between groups. The actual partition remains untouched on failure.
template <typename Graph>
bool improves(
    const Graph &graph,
    const PartitionedGraph &p_graph,
    const Path &path,
    DynamicFlatMap<NodeID, BlockID> &moved
) {
  moved.clear();
  Score gain = 0;
  for (std::size_t i = 0; i < path.size; ++i) {
    const auto [front, index] = path.steps[i];
    for (std::size_t j = 0; j <= index; ++j) {
      const NodeID u = front->nodes[j];
      if (p_graph.block(u) != front->from) {
        return false;
      }
      graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
        if (v != u) {
          const auto *label = moved.get_if_contained(v);
          const BlockID block = label ? *label : p_graph.block(v);
          gain += block == front->to ? w : block == front->from ? -w : 0;
        }
      });
      moved[u] = front->to;
    }
  }
  return gain > 0;
}

} // namespace

void extend_transfers(
    PartitionedGraph &p_graph,
    const PartitionContext &p_ctx,
    const std::span<const Front> fronts,
    const std::span<const std::size_t> offset,
    const std::size_t max_hops,
    std::vector<NodeID> &changed
) {
  const std::size_t depth =
      std::min<std::size_t>({max_hops, p_graph.k(), RelayRefinementContext::kMaxHops});
  if (depth < 3 || fronts.empty()) {
    return;
  }
  SCOPED_TIMER("Extend transfers");
  std::vector<Offers> offers(fronts.size());
  const Search search{p_graph, p_ctx, fronts, offset, offers, depth};
  tbb::parallel_for(std::size_t{0}, fronts.size(), [&](const std::size_t i) {
    offers[i].build(fronts[i], search.slack(fronts[i].to));
  });
  std::vector<std::vector<Path>> by_front(fronts.size());
  tbb::parallel_for(std::size_t{0}, fronts.size(), [&](const std::size_t i) {
    search.find(i, by_front[i]);
  });

  std::vector<Path> paths;
  for (const auto &row : by_front) {
    paths.insert(paths.end(), row.begin(), row.end());
  }
  std::stable_sort(paths.begin(), paths.end(), better);
  DynamicFlatMap<NodeID, BlockID> moved;
  reified(p_graph.graph(), [&](const auto &graph) {
    for (const Path &path : paths) {
      if (!search.feasible(path) || !improves(graph, p_graph, path, moved)) {
        continue;
      }
      for (std::size_t i = 0; i < path.size; ++i) {
        const auto [front, index] = path.steps[i];
        for (std::size_t j = 0; j <= index; ++j) {
          p_graph.set_block(front->nodes[j], front->to);
          changed.push_back(front->nodes[j]);
        }
      }
    }
  });
}

} // namespace kaminpar::shm::relay
