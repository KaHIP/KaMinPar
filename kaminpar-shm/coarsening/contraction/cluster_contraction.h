/*******************************************************************************
 * Contracts clusterings and constructs the coarse graph.
 *
 * @file:   cluster_contraction.h
 * @author: Daniel Seemaier
 * @author: Daniel Salwasser
 * @date:   21.09.2021
 ******************************************************************************/
#pragma once

#include <span>

#include "kaminpar-shm/graph/graph.h"
#include "kaminpar-shm/kaminpar.h"

#include "kaminpar-common/datastructures/scalable_vector.h"
#include "kaminpar-common/datastructures/static_array.h"
#include "kaminpar-common/datastructures/ts_navigable_linked_list.h"

namespace kaminpar::shm {

class CoarseGraph {
public:
  virtual ~CoarseGraph() = default;

  [[nodiscard]] virtual const Graph &get() const = 0;
  virtual Graph &get() = 0;

  virtual void project_up(std::span<const BlockID> coarse, std::span<BlockID> fine) = 0;

  virtual void project_down(std::span<const NodeID> fine, std::span<NodeID> coarse) = 0;
};

namespace contraction {

struct Edge {
  NodeID target;
  EdgeWeight weight;
};

struct MemoryContext {
  // Preprocessing releases leader_mapping as soon as it has computed the coarse node IDs.
  void free_level_buffers() {
    buckets.free();
    buckets_index.free();
    all_buffered_nodes.free();
  }

  void free() {
    free_level_buffers();
    leader_mapping.free();
  }

  StaticArray<NodeID> buckets;
  StaticArray<NodeID> buckets_index;
  StaticArray<NodeID> leader_mapping;
  StaticArray<NavigationMarker<NodeID, Edge, ScalableVector>> all_buffered_nodes;
};

} // namespace contraction

std::unique_ptr<CoarseGraph> contract_clustering(
    const Graph &graph, StaticArray<NodeID> clustering, const ContractionCoarseningContext &con_ctx
);

std::unique_ptr<CoarseGraph> contract_clustering(
    const Graph &graph,
    StaticArray<NodeID> clustering,
    const ContractionCoarseningContext &con_ctx,
    contraction::MemoryContext &m_ctx
);

} // namespace kaminpar::shm
