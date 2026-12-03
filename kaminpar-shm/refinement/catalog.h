/**
 * @file kaminpar-shm/refinement/catalog.h
 * @brief Declares refiner descriptors, factory inputs and construction functions.
 */
#pragma once

#include <array>
#include <memory>
#include <span>
#include <string_view>

#include "kaminpar-shm/kaminpar.h"

#include "kaminpar-common/component.h"

namespace kaminpar::shm {

class Refiner;

struct RefinerInputs {
  const RefinementContext &config;
  const PartitionContext &partition;
  const ParallelContext &parallel;
};

struct RefinerComponent {
  RefinementAlgorithm id;
  std::string_view name;
  std::array<std::string_view, 1> aliases;
  component::Capabilities capabilities;
  std::unique_ptr<Refiner> (*make)(RefinerInputs);
  // Some presets intentionally run this stage only on levels with a supported representation.
  bool skip_unsupported_storage = false;
  void (*print_config)(const RefinementContext &, std::ostream &) = nullptr;

  void require_restricted_communities() const;
};

std::span<const RefinerComponent> refiner_components();
std::unique_ptr<Refiner> make_refiner(const RefinerComponent &component, RefinerInputs inputs);

extern const RefinerComponent noop_refiner_component;
extern const RefinerComponent overload_refiner_component;
extern const RefinerComponent underload_refiner_component;
extern const RefinerComponent lp_refiner_component;
extern const RefinerComponent ulp_refiner_component;
extern const RefinerComponent fm_refiner_component;
extern const RefinerComponent ufm_refiner_component;
extern const RefinerComponent flow_refiner_component;
extern const RefinerComponent jet_refiner_component;

} // namespace kaminpar::shm
