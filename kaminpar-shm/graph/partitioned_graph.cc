/**
 * @file partitioned_graph.cc
 * @brief A dynamic graph partition on top of a static graph.
 */
#include "kaminpar-shm/graph/partitioned_graph.h"

#include "kaminpar-shm/graph/graph.h"
#include "kaminpar-shm/kaminpar.h"

#include "kaminpar-common/assert.h"
#include "kaminpar-common/datastructures/static_array.h"

namespace kaminpar::shm {

void PartitionedGraph::reinit_dense_block_weights(const bool sequentially) {
  if (sequentially) {
    for (const BlockID b : blocks()) {
      _dense_block_weights[b] = 0;
    }

    for (NodeID u = 0, n = _graph->n(); u < n; ++u) {
      const BlockID b = block(u);
      KASSERT(b < _k);

      _dense_block_weights[b] += node_weight(u);
    }
  } else {
    static constexpr BlockID kLowContentionThreshold = 65536;

    tbb::parallel_for<BlockID>(0, k(), [&](const BlockID b) { _dense_block_weights[b] = 0; });

    // If there are lots of block, assume we can sum block weights directly without causing too
    // much contention
    if (k() >= kLowContentionThreshold) {
      tbb::parallel_for<NodeID>(0, _graph->n(), [&](const NodeID u) {
        const BlockID b = block(u);
        KASSERT(b != kInvalidBlockID);

        __atomic_fetch_add(&_dense_block_weights[b], node_weight(u), __ATOMIC_RELAXED);
      });

      return;
    }

    // Otherwise, aggregate in thread-local buffers and accumulate afterwards to avoid contention
    tbb::enumerable_thread_specific<StaticArray<BlockWeight>> block_weights_ets([&] {
      // Avoid a CPU-count query and nested parallel loop per worker for small buffers.
      if (k() <= kDenseBlockWeightsThreshold) {
        return StaticArray<BlockWeight>(k(), static_array::seq);
      }
      return StaticArray<BlockWeight>(k());
    });

    tbb::parallel_for(tbb::blocked_range<NodeID>(0, _graph->n()), [&](const auto &r) {
      StaticArray<BlockWeight> &block_weights = block_weights_ets.local();

      for (NodeID u = r.begin(); u != r.end(); ++u) {
        const BlockID b = block(u);
        KASSERT(b != kInvalidBlockID);

        block_weights[b] += node_weight(u);
      }
    });

    tbb::parallel_for<BlockID>(0, k(), [&](const BlockID b) {
      BlockWeight sum = 0;

      for (const StaticArray<BlockWeight> &block_weights : block_weights_ets) {
        sum += block_weights[b];
      }

      _dense_block_weights[b] = sum;
    });
  }
}

void PartitionedGraph::reinit_aligned_block_weights(const bool sequentially) {
  if (!use_aligned_block_weights()) {
    return;
  }

  if (sequentially) {
    for (const BlockID b : blocks()) {
      _aligned_block_weights[b].value = _dense_block_weights[b];
    }
  } else {
    pfor_blocks([&](const BlockID b) {
      _aligned_block_weights[b].value = _dense_block_weights[b];
    });
  }
}

void PartitionedGraph::sync_dense_and_aligned_block_weights() const {
  // Avoid parallelism in the bipartite case (often used by sequential initial bipartitioning)
  if (_k == 2) {
    _dense_block_weights[0] = _aligned_block_weights[0].value;
    _dense_block_weights[1] = _aligned_block_weights[1].value;
  } else if (use_aligned_block_weights()) {
    tbb::parallel_for<BlockID>(0, _k, [&](const BlockID b) {
      _dense_block_weights[b] = _aligned_block_weights[b].value;
    });
  }
}

void PartitionedGraph::init_node_weights() {
  _node_weights =
      reified(*_graph, [](const auto &graph) { return graph.raw_node_weights().view(); });
}

void PartitionedGraph::alloc_block_weights(const bool sequentially) {
  if (sequentially) {
    _block_weight_locks.resize(_k, static_array::small, static_array::seq);
    if (_dense_block_weights.empty()) {
      _dense_block_weights.resize(_k, static_array::seq);
    }
    if (use_aligned_block_weights()) {
      _aligned_block_weights.resize(_k, static_array::small, static_array::seq);
    }
  } else {
    _block_weight_locks.resize(_k);
    if (_dense_block_weights.empty()) {
      _dense_block_weights.resize(_k);
    }
    if (use_aligned_block_weights()) {
      _aligned_block_weights.resize(_k);
    }
  }
}

} // namespace kaminpar::shm
