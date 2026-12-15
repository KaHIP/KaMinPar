/**
 * @file kaminpar-shm/coarsening/coarsener.cc
 * @brief Checks graph storage and community support before invoking the selected coarsener.
 */
#include "kaminpar-shm/coarsening/coarsener.h"

#include "kaminpar-shm/coarsening/components.h"

#include "kaminpar-common/component_instance.h"

namespace kaminpar::shm {

void Coarsener::initialize(const Graph *graph) {
  const auto &selected = component::lookup(coarsening_components(), _algorithm);
  component::require_storage(selected, graph->storage());
  initialize_impl(graph);
}

void Coarsener::use_communities(const std::span<const NodeID> communities) {
  const auto &selected = component::lookup(coarsening_components(), _algorithm);
  component::require_communities(selected, !communities.empty());
  use_communities_impl(communities);
}

} // namespace kaminpar::shm
