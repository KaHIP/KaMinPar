/**
 * @file kaminpar-shm/refinement/refiner.cc
 * @brief Registers the no-op refiner in the shared-memory component catalog.
 */
#include "kaminpar-shm/refinement/refiner.h"

#include "kaminpar-shm/refinement/catalog.h"

namespace kaminpar::shm {

constinit const RefinerComponent noop_refiner_component{
    .id = RefinementAlgorithm::NOOP,
    .name = "noop",
    .aliases = {},
    .capabilities =
        {.storage = component::Storage::ANY,
         .minimum_weights = component::MinimumWeights::SUPPORTED,
         .restricted_communities = true},
    .make = [](RefinerInputs) -> std::unique_ptr<Refiner> {
      return std::make_unique<NoopRefiner>();
    },
};

} // namespace kaminpar::shm
