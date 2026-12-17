/**
 * @file prefix_matcher.cc
 * @brief Searches an implicit grid of balanced prefix pairs.
 */
#include "kaminpar-shm/refinement/relay/prefix_matcher.h"

#include <algorithm>
#include <bit>
#include <limits>

#include "kaminpar-shm/graph/graph.h"

namespace kaminpar::shm::relay {

Limits::Limits(
    const PartitionedGraph &p_graph,
    const PartitionContext &p_ctx,
    const BlockID a,
    const BlockID b,
    const BlockID c
) {
  const auto give = [&](const BlockID u) {
    return p_graph.block_weight(u) - p_ctx.min_block_weight(u);
  };
  const auto take = [&](const BlockID u) {
    return p_ctx.max_block_weight(u) - p_graph.block_weight(u);
  };
  constexpr auto unlimited = std::numeric_limits<BlockWeight>::max();
  max_first = a == c ? unlimited : give(a);
  max_second = a == c ? unlimited : take(c);
  max_incoming = a == c ? std::min(take(b), give(a)) : take(b);
  max_outgoing = a == c ? std::min(give(b), take(a)) : give(b);
}

// The tree stores marginal gains of the second transfer. Each interval
// records its total and its best nonempty prefix. The extra leaf at index
// zero represents the empty second transfer.
PrefixMatcher::Interval PrefixMatcher::join(Interval left, Interval right) {
  if (left.sum + right.best > left.best) {
    left.best = left.sum + right.best;
    left.end = right.end;
  }
  left.sum += right.sum;
  return left;
}

void PrefixMatcher::build() {
  for (std::size_t i = _base - 1; i > 0; --i) {
    _tree[i] = join(_tree[2 * i], _tree[2 * i + 1]);
  }
}

void PrefixMatcher::discount(std::size_t index, const Score amount) {
  index += _base;
  _tree[index].sum -= amount;
  _tree[index].best -= amount;
  for (index /= 2; index > 0; index /= 2) {
    _tree[index] = join(_tree[2 * index], _tree[2 * index + 1]);
  }
}

PrefixMatcher::Interval PrefixMatcher::query(const std::size_t begin, const std::size_t end) const {
  KASSERT(begin < end && end <= _weights.size());
  Score before = 0;
  for (std::size_t i = _base + begin; i > 1; i /= 2) {
    if (i % 2 == 1) {
      before += _tree[i - 1].sum;
    }
  }

  Interval left{}, right{};
  bool has_left = false, has_right = false;
  for (std::size_t l = _base + begin, r = _base + end; l < r; l /= 2, r /= 2) {
    if (l % 2 == 1) {
      left = has_left ? join(left, _tree[l]) : _tree[l];
      has_left = true;
      ++l;
    }
    if (r % 2 == 1) {
      --r;
      right = has_right ? join(_tree[r], right) : _tree[r];
      has_right = true;
    }
  }

  Interval result = !has_right ? left : !has_left ? right : join(left, right);
  result.best += before;
  return result;
}

Match PrefixMatcher::best_move(
    const PartitionedGraph &p_graph,
    const PartitionContext &p_ctx,
    const BlockID a,
    const BlockID b,
    const BlockID c,
    const std::span<const NodeID> first,
    const std::span<const NodeID> second
) {
  KASSERT(a != b && b != c);
  const Limits limits(p_graph, p_ctx, a, b, c);
  _position.clear();
  _weights.clear();
  _weights.push_back(0);
  _base = std::bit_ceil(second.size() + 1);
  _tree.assign(2 * _base, {});

  Match best;
  reified(p_graph.graph(), [&](const auto &graph) {
    for (const NodeID u : second) {
      if (p_graph.block(u) != b) {
        break;
      }
      const BlockWeight weight = _weights.back() + p_graph.node_weight(u);
      if (weight > limits.max_second) {
        break;
      }
      Score delta = 0;
      graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
        if (v == u) {
          return;
        }
        const BlockID block = p_graph.block(v);
        if (block == b) {
          delta += _position.contains(v) ? w : -w;
        } else if (block == c) {
          delta += w;
        }
      });
      const std::size_t j = _weights.size();
      _weights.push_back(weight);
      _tree[_base + j] = {delta, delta, j};
      _position[u] = j;
    }
    build();

    // Both endpoints of the feasible weight interval move monotonically.
    // Sweep the first prefix and query the best second prefix in this interval.
    std::size_t begin = 0, end = 0;
    BlockWeight weight = 0;
    Score gain = 0;
    for (std::size_t i = 0; i <= first.size(); ++i) {
      if (i > 0) {
        const NodeID u = first[i - 1];
        if (p_graph.block(u) != a) {
          break;
        }
        weight += p_graph.node_weight(u);
        if (weight > limits.max_first || weight - _weights.back() > limits.max_incoming) {
          break;
        }
        graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
          if (v == u) {
            return;
          }
          const BlockID block = p_graph.block(v);
          if (block == a) {
            gain += _position.contains(v) ? w : -w;
          } else if (block == b) {
            gain += w;
            if (const auto *j = _position.get_if_contained(v)) {
              // This edge stays cut if both endpoints move. Counting the two
              // transfers independently credits it once, or twice for a swap.
              // Changing one marginal corrects every suffix containing v.
              discount(*j, (a == c ? 2 : 1) * static_cast<Score>(w));
            }
          }
        });
        _position[u] = i;
      }

      while (begin < _weights.size() && weight - _weights[begin] > limits.max_incoming) {
        ++begin;
      }
      while (end < _weights.size() && _weights[end] - weight <= limits.max_outgoing) {
        ++end;
      }
      if (begin < end) {
        const Interval choice = query(begin, end);
        if (gain + choice.best > best.gain) {
          best = {i, choice.end, gain + choice.best};
        }
      }
    }
  });
  return best;
}

} // namespace kaminpar::shm::relay
