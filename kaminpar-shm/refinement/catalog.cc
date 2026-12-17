/**
 * @file kaminpar-shm/refinement/catalog.cc
 * @brief Collects the linked shared-memory refinement algorithms.
 */
#include "kaminpar-shm/refinement/catalog.h"

namespace kaminpar::shm {

std::span<const RefinerComponent> refiner_components() {
  static const RefinerComponent components[]{
      noop_refiner_component,
      overload_refiner_component,
      underload_refiner_component,
      lp_refiner_component,
      ulp_refiner_component,
      fm_refiner_component,
      ufm_refiner_component,
      flow_refiner_component,
      jet_refiner_component,
      relay_refiner_component,
  };
  return components;
}

} // namespace kaminpar::shm
