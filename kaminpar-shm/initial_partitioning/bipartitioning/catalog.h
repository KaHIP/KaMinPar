/**
 * @file kaminpar-shm/initial_partitioning/bipartitioning/catalog.h
 * @brief Declares the initial bipartitioner catalog and the selection of portfolio members.
 */
#pragma once

#include <iosfwd>
#include <memory>
#include <span>
#include <string_view>

#include "kaminpar-shm/kaminpar.h"

#include "kaminpar-common/component.h"
#include "kaminpar-common/component_instance.h"

namespace kaminpar::shm {

class InitialFlatBipartitioner;

struct InitialBipartitionerComponent {
  InitialBipartitioningAlgorithm id;
  std::string_view name;
  component::Capabilities capabilities;
  bool InitialPoolPartitionerContext::*enabled_in_default_portfolio;
  std::unique_ptr<InitialFlatBipartitioner> (*create)(const InitialPoolPartitionerContext &);
};

using InitialBipartitionerCandidate =
    component::Instance<InitialBipartitionerComponent, InitialFlatBipartitioner>;

extern const InitialBipartitionerComponent bfs_alternating_component;
extern const InitialBipartitionerComponent bfs_lighter_block_component;
extern const InitialBipartitionerComponent bfs_longer_queue_component;
extern const InitialBipartitionerComponent bfs_shorter_queue_component;
extern const InitialBipartitionerComponent bfs_sequential_component;
extern const InitialBipartitionerComponent ggg_component;
extern const InitialBipartitionerComponent random_component;

std::span<const InitialBipartitionerComponent> initial_bipartitioner_components();

std::vector<InitialBipartitioningAlgorithm>
selected_initial_bipartitioners(const InitialPoolPartitionerContext &config);

std::ostream &operator<<(std::ostream &out, InitialBipartitioningAlgorithm algorithm);

} // namespace kaminpar::shm
