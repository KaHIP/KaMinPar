#include "kaminpar-shm/refinement/refiner.h"

#include "kaminpar-shm/refinement/catalog.h"

namespace kaminpar::shm {

constinit const RefinerComponent noop_refiner_component{
    .id = RefinementAlgorithm::NOOP,
    .name = "noop",
    .aliases = {},
    .capabilities = {component::Storage::ANY, component::MinimumWeights::SUPPORTED, true},
    .make = [](RefinerInputs) -> std::unique_ptr<Refiner> {
      return std::make_unique<NoopRefiner>();
    },
};

} // namespace kaminpar::shm
