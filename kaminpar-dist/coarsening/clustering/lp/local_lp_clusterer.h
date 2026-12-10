/*******************************************************************************
 * Label propagation clustering that only clusters node within a PE (i.e.,
 * ignores ghost nodes).
 *
 * @file:   local_lp_clusterer.h
 * @author: Daniel Seemaier
 * @date:   30.09.2021
 ******************************************************************************/
#pragma once

#include <memory>

#include "kaminpar-dist/coarsening/clusterer.h"
#include "kaminpar-dist/datastructures/distributed_graph.h"
#include "kaminpar-dist/dkaminpar.h"

namespace kaminpar::dist {

class LocalLPClusterer final : public Clusterer {
public:
  explicit LocalLPClusterer(const LocalLabelPropagationCoarseningContext &config);

  LocalLPClusterer(const LocalLPClusterer &) = delete;
  LocalLPClusterer &operator=(const LocalLPClusterer &) = delete;

  LocalLPClusterer(LocalLPClusterer &&);
  LocalLPClusterer &operator=(LocalLPClusterer &&);

  ~LocalLPClusterer() override;

  void set_communities(const StaticArray<BlockID> &communities) final;
  void clear_communities() final;

  void set_max_cluster_weight(GlobalNodeWeight weight) final;

  // Owned vertices receive representatives in this rank's local numbering.
  void cluster_local(StaticArray<NodeID> &clustering, const DistributedGraph &graph);
  void cluster(StaticArray<GlobalNodeID> &clustering, const DistributedGraph &graph) final;

private:
  struct Workspace;
  std::unique_ptr<Workspace> _workspace;
  LocalLabelPropagationCoarseningContext _config;
  const BlockID *_partition = nullptr;
  GlobalNodeWeight _max_cluster_weight = std::numeric_limits<NodeWeight>::max();
};

} // namespace kaminpar::dist
