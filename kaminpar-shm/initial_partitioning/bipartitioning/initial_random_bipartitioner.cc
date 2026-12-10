/*******************************************************************************
 * Random initial bipartitioner that uses actual PRNG.
 *
 * @file:   initial_random_bipartitioner.cc
 * @author: Daniel Seemaier
 * @date:   21.09.2021
 ******************************************************************************/
#include "kaminpar-shm/initial_partitioning/bipartitioning/initial_random_bipartitioner.h"

#include "kaminpar-shm/initial_partitioning/bipartitioning/catalog.h"
#include "kaminpar-shm/kaminpar.h"

namespace kaminpar::shm {

void InitialRandomBipartitioner::fill_bipartition() {
  for (const NodeID u : _graph->nodes()) {
    const std::size_t block = _rand.random_index(0, 2);

    if (_block_weights[block] + _graph->node_weight(u) <
        _p_ctx->perfectly_balanced_block_weight(block)) {
      set_block(u, block);
    } else {
      add_to_smaller_block(u);
    }
  }
}

constinit const InitialBipartitionerComponent random_component{
    .id = InitialBipartitioningAlgorithm::RANDOM,
    .name = "random",
    .capabilities =
        {.storage = component::Storage::CSR,
         .minimum_weights = component::MinimumWeights::UNSUPPORTED,
         .restricted_communities = false},
    .enabled_in_default_portfolio = &InitialPoolPartitionerContext::enable_random_bipartitioner,
    .create =
        [](const InitialPoolPartitionerContext &) -> std::unique_ptr<InitialFlatBipartitioner> {
      return std::make_unique<InitialRandomBipartitioner>();
    }
};

} // namespace kaminpar::shm
