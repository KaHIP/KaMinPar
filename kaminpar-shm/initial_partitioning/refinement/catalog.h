/**
 * @file kaminpar-shm/initial_partitioning/refinement/catalog.h
 * @brief Declares the catalog and factories for initial bipartition refinement.
 */
#pragma once

#include <memory>
#include <span>
#include <string_view>

#include "kaminpar-shm/kaminpar.h"

#include "kaminpar-common/component.h"

namespace kaminpar::shm {

class InitialRefiner;

struct InitialRefinerComponent {
  InitialRefinementAlgorithm id;
  std::string_view name;
  component::Capabilities capabilities;
  std::unique_ptr<InitialRefiner> (*create)(const InitialRefinementContext &);
};

extern const InitialRefinerComponent initial_noop_component;
extern const InitialRefinerComponent initial_simple_fm_component;
extern const InitialRefinerComponent initial_adaptive_fm_component;
extern const InitialRefinerComponent initial_twoway_flow_component;

std::span<const InitialRefinerComponent> initial_refiner_components();

} // namespace kaminpar::shm
