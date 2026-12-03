/**
 * @file kaminpar-shm/coarsening/coarsener.cc
 * @brief Checks graph storage and community support before invoking the selected coarsener.
 */
#include "kaminpar-shm/coarsening/coarsener.h"

#include "kaminpar-shm/coarsening/components.h"

namespace kaminpar::shm {

void Coarsener::initialize(const Graph *graph) {
  const auto &selected = component::lookup(coarsening_components(), _algorithm);
  if (!selected.capabilities.supports_storage(graph->storage())) {
    throw std::invalid_argument(
        std::string(selected.name) + " coarsening does not support this graph representation"
    );
  }
  initialize_impl(graph);
}

void Coarsener::use_communities(const std::span<const NodeID> communities) {
  const auto &selected = component::lookup(coarsening_components(), _algorithm);
  if (!communities.empty() && !selected.capabilities.restricted_communities) {
    throw std::invalid_argument(
        std::string(selected.name) + " coarsening does not support V-cycle communities"
    );
  }
  use_communities_impl(communities);
}

} // namespace kaminpar::shm
