/**
 * @file kaminpar-shm/initial_partitioning/bipartitioning/catalog.cc
 * @brief Registers initial bipartitioners and resolves the configured candidate portfolio.
 */
#include "kaminpar-shm/initial_partitioning/bipartitioning/catalog.h"

namespace kaminpar::shm {

std::span<const InitialBipartitionerComponent> initial_bipartitioner_components() {
  static const InitialBipartitionerComponent components[] = {
      bfs_alternating_component,
      bfs_lighter_block_component,
      bfs_longer_queue_component,
      bfs_shorter_queue_component,
      bfs_sequential_component,
      ggg_component,
      random_component,
  };
  return components;
}

std::vector<InitialBipartitioningAlgorithm>
selected_initial_bipartitioners(const InitialPoolPartitionerContext &config) {
  if (!config.algorithms.empty()) {
    return config.algorithms;
  }

  std::vector<InitialBipartitioningAlgorithm> selected;
  for (const auto &entry : initial_bipartitioner_components()) {
    if (config.*entry.enabled_in_default_portfolio) {
      selected.push_back(entry.id);
    }
  }
  return selected;
}

std::ostream &operator<<(std::ostream &out, const InitialBipartitioningAlgorithm algorithm) {
  return out << component::name(initial_bipartitioner_components(), algorithm);
}

} // namespace kaminpar::shm
