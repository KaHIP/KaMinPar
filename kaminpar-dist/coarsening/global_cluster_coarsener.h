/*******************************************************************************
 * Graph coarsener based on global clusterings.
 *
 * @file:   global_cluster_coarsener.h
 * @author: Daniel Seemaier
 * @date:   28.04.2022
 ******************************************************************************/
#pragma once

#include <vector>

#include "kaminpar-dist/coarsening/clusterer.h"
#include "kaminpar-dist/coarsening/coarsener.h"
#include "kaminpar-dist/coarsening/contraction.h"
#include "kaminpar-dist/component_selection.h"
#include "kaminpar-dist/dkaminpar.h"
#include "kaminpar-dist/graph/distributed_graph.h"
#include "kaminpar-dist/graph/distributed_partitioned_graph.h"

namespace kaminpar::dist {

class GlobalClusterCoarsener : public Coarsener {
public:
  GlobalClusterCoarsener(
      const CoarseningContext &config,
      const PartitionContext &partition,
      SelectedClusterer clusterer
  );

  void initialize(const DistributedGraph *graph) final;

  GlobalNodeWeight max_cluster_weight() const final;

  bool coarsen() final;

  [[nodiscard]] virtual std::size_t level() const final;

  [[nodiscard]] virtual const DistributedGraph &current() const final;

  DistributedPartitionedGraph uncoarsen(DistributedPartitionedGraph &&p_graph) final;

private:
  bool has_converged(const DistributedGraph &before, const DistributedGraph &after) const;

  const CoarseningContext &_config;
  const PartitionContext &_partition;

  const DistributedGraph *_input_graph = nullptr;
  SelectedClusterer _clusterer;
  std::vector<std::unique_ptr<CoarseGraph>> _graph_hierarchy;
};

} // namespace kaminpar::dist
