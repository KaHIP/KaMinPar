/*******************************************************************************
 * Interface for initial bipartitioning algorithms.
 *
 * @file:   initial_flat_bipartitioner.cc
 * @author: Daniel Seemaier
 * @date:   21.09.2021
 ******************************************************************************/
#include "kaminpar-shm/initial_partitioning/bipartitioning/initial_flat_bipartitioner.h"

#include "kaminpar-shm/datastructures/csr_graph.h"
#include "kaminpar-shm/kaminpar.h"

#include "kaminpar-common/assert.h"

namespace kaminpar::shm {

void InitialFlatBipartitioner::init(const CSRGraph &graph, const PartitionContext &p_ctx) {
  KASSERT(p_ctx.k == 2u, "must be initialized with a 2-way partition context");

  _graph = &graph;
  _p_ctx = &p_ctx;
}

std::array<BlockWeight, 2> InitialFlatBipartitioner::bipartition(std::span<BlockID> partition) {
  _partition = partition.first(_graph->n());
#if KASSERT_ENABLED(ASSERTION_LEVEL_NORMAL)
  std::fill(_partition.begin(), _partition.end(), kInvalidBlockID);
#endif

  _block_weights = {};
  if (!_partition.empty()) {
    fill_bipartition();
  }
  return _block_weights;
}

} // namespace kaminpar::shm
