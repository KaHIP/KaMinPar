/*******************************************************************************
 * Contracts clusterings and constructs the coarse graph.
 *
 * @file:   cluster_contraction.cc
 * @author: Daniel Seemaier
 * @author: Daniel Salwasser
 * @date:   21.09.2021
 ******************************************************************************/
#include "kaminpar-shm/coarsening/contraction/cluster_contraction.h"

#include <memory>

#include "kaminpar-shm/coarsening/components.h"
#include "kaminpar-shm/datastructures/graph.h"
#include "kaminpar-shm/kaminpar.h"

#include "kaminpar-common/datastructures/static_array.h"

namespace kaminpar::shm {

using namespace contraction;

std::unique_ptr<CoarseGraph> contract_clustering(
    const Graph &graph, StaticArray<NodeID> clustering, const ContractionCoarseningContext &con_ctx
) {
  MemoryContext m_ctx;
  return contract_clustering(graph, std::move(clustering), con_ctx, m_ctx);
}

std::unique_ptr<CoarseGraph> contract_clustering(
    const Graph &graph,
    StaticArray<NodeID> clustering,
    const ContractionCoarseningContext &con_ctx,
    MemoryContext &m_ctx
) {
  const auto &component = component::lookup(contraction_components(), con_ctx.algorithm);
  if (!component.capabilities.supports_storage(graph.storage())) {
    throw std::invalid_argument(
        std::string(component.name) + " contraction does not support this graph representation"
    );
  }
  return component.contract(graph, std::move(clustering), con_ctx, m_ctx);
}

} // namespace kaminpar::shm
