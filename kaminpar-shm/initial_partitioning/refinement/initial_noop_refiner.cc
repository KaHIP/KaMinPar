/*******************************************************************************
 * Initial refiner that does nothing.
 *
 * @file:   initial_noop_refiner.cc
 * @author: Daniel Seemaier
 * @date:   21.09.2021
 ******************************************************************************/
#include "kaminpar-shm/initial_partitioning/refinement/initial_noop_refiner.h"

#include "kaminpar-shm/datastructures/csr_graph.h"
#include "kaminpar-shm/datastructures/partitioned_graph.h"
#include "kaminpar-shm/initial_partitioning/refinement/catalog.h"
#include "kaminpar-shm/kaminpar.h"

namespace kaminpar::shm {

void InitialNoopRefiner::init(const CSRGraph &) {}

bool InitialNoopRefiner::refine(PartitionedGraph &, const PartitionContext &) {
  return false;
}

constinit const InitialRefinerComponent initial_noop_component{
    .id = InitialRefinementAlgorithm::NOOP,
    .name = "noop",
    .capabilities =
        {.storage = component::Storage::CSR,
         .minimum_weights = component::MinimumWeights::SUPPORTED,
         .restricted_communities = true},
    .create = [](const InitialRefinementContext &) -> std::unique_ptr<InitialRefiner> {
      return std::make_unique<InitialNoopRefiner>();
    },
};

} // namespace kaminpar::shm
