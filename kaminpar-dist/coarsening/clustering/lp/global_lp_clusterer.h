/*******************************************************************************
 * Label propagation with clusters that can grow to multiple PEs.
 *
 * @file:   global_lp_clusterer.h
 * @author: Daniel Seemaier
 * @date:   29.09.2021
 ******************************************************************************/
#pragma once

#include <memory>

#include "kaminpar-dist/coarsening/clusterer.h"
#include "kaminpar-dist/datastructures/distributed_graph.h"
#include "kaminpar-dist/dkaminpar.h"

namespace kaminpar::dist {

class GlobalLPClusterer final : public Clusterer {
public:
  GlobalLPClusterer(
      const LabelPropagationCoarseningContext &config, const ParallelContext &parallel
  );

  GlobalLPClusterer(const GlobalLPClusterer &) = delete;
  GlobalLPClusterer &operator=(const GlobalLPClusterer &) = delete;

  GlobalLPClusterer(GlobalLPClusterer &&);
  GlobalLPClusterer &operator=(GlobalLPClusterer &&);

  ~GlobalLPClusterer() override;

  void set_max_cluster_weight(GlobalNodeWeight weight) final;

  void cluster(StaticArray<GlobalNodeID> &clustering, const DistributedGraph &graph) final;

private:
  struct Workspace;
  std::unique_ptr<Workspace> _workspace;
  GlobalNodeWeight _max_cluster_weight = std::numeric_limits<NodeWeight>::max();
};

} // namespace kaminpar::dist
