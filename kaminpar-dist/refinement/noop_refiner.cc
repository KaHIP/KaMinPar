/*******************************************************************************
 * Pseudo-refiner that does nothing.
 *
 * @file:   noop_refiner.cc
 * @author: Daniel Seemaier
 * @date:   06.11.2021
 ******************************************************************************/
#include "kaminpar-dist/refinement/noop_refiner.h"

#include "kaminpar-dist/catalog.h"
#include "kaminpar-dist/context_io.h"
#include "kaminpar-dist/datastructures/distributed_partitioned_graph.h"
#include "kaminpar-dist/dkaminpar.h"

namespace kaminpar::dist {

std::unique_ptr<GlobalRefiner>
NoopRefinerFactory::create(DistributedPartitionedGraph &, const PartitionContext &) {
  return std::make_unique<NoopRefiner>();
}

void NoopRefiner::initialize() {}

bool NoopRefiner::refine() {
  return false;
}

constinit const RefinerComponent noop_component{
    .id = RefinementAlgorithm::NOOP,
    .name = "noop",
    .aliases = {},
    .capabilities =
        {.storage = component::Storage::ANY,
         .minimum_weights = component::MinimumWeights::UNSUPPORTED,
         .restricted_communities = false},
    .description = "Disable refinement",
    .accepts_external_gain_cache = false,
    .make = [](const Context &) -> std::unique_ptr<GlobalRefinerFactory> {
      return std::make_unique<NoopRefinerFactory>();
    }
};

} // namespace kaminpar::dist
