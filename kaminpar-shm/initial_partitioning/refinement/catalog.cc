/**
 * @file kaminpar-shm/initial_partitioning/refinement/catalog.cc
 * @brief Collects the refinement algorithms available to the initial bipartitioner.
 */
#include "kaminpar-shm/initial_partitioning/refinement/catalog.h"

namespace kaminpar::shm {

std::span<const InitialRefinerComponent> initial_refiner_components() {
  static const InitialRefinerComponent components[] = {
      initial_noop_component,
      initial_simple_fm_component,
      initial_adaptive_fm_component,
      initial_twoway_flow_component,
  };
  return components;
}

} // namespace kaminpar::shm
