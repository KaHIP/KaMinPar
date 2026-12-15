/**
 * @file kaminpar-common/component_instance.h
 * @brief Checks component capabilities against the inputs to a partitioning stage.
 */
#pragma once

#include <memory>
#include <stdexcept>
#include <string>

#include "include/component_info.h"

namespace kaminpar::component {

template <typename Entry> void require_storage(const Entry &entry, const Storage actual) {
  if (!entry.capabilities.supports_storage(actual)) {
    throw std::invalid_argument(
        std::string(entry.name) + " does not support this graph representation"
    );
  }
}

template <typename Entry> void require_minimum_weights(const Entry &entry, const bool required) {
  if (required && entry.capabilities.minimum_weights == MinimumWeights::UNSUPPORTED) {
    throw std::invalid_argument(
        std::string(entry.name) + " does not support minimum block weights"
    );
  }
}

template <typename Entry> void require_communities(const Entry &entry, const bool required) {
  if (required && !entry.capabilities.restricted_communities) {
    throw std::invalid_argument(std::string(entry.name) + " does not support V-cycle communities");
  }
}

void require_capabilities(const auto &entry, const auto &graph, const auto &partition) {
  require_storage(entry, graph.storage());
  require_minimum_weights(entry, partition.has_min_block_weights());
}

// Bind a reused implementation to the requirements of its current invocation.
template <typename Entry, typename Worker> struct Instance {
  const Entry &component;
  std::unique_ptr<Worker> worker;

  Worker &bind(const auto &graph) const {
    require_storage(component, graph.storage());
    return *worker;
  }

  Worker &bind(const auto &graph, const auto &partition) const {
    require_capabilities(component, graph, partition);
    return *worker;
  }

  Worker &bind(const auto &graph, const auto &partition, const auto &communities) const {
    auto &bound = bind(graph, partition);
    require_communities(component, !communities.empty());
    return bound;
  }
};

} // namespace kaminpar::component
