/*******************************************************************************
 * Clusterer via heavy edge matching.
 *
 * @file:   hem_clusterer.h
 * @author: Daniel Seemaier
 * @date:   19.12.2022
 ******************************************************************************/
#pragma once

#include <memory>

#include "kaminpar-dist/coarsening/clusterer.h"
#include "kaminpar-dist/dkaminpar.h"

namespace kaminpar::dist {

class HEMClusterer final : public Clusterer {
public:
  HEMClusterer(const HEMCoarseningContext &config, const ParallelContext &parallel);

  HEMClusterer(const HEMClusterer &) = delete;
  HEMClusterer &operator=(const HEMClusterer &) = delete;

  HEMClusterer(HEMClusterer &&) noexcept;
  HEMClusterer &operator=(HEMClusterer &&) = delete;

  ~HEMClusterer() override;

  void set_max_cluster_weight(const GlobalNodeWeight max_cluster_weight) final;

  void cluster(StaticArray<GlobalNodeID> &matching, const DistributedGraph &graph) final;

private:
  struct Workspace;
  std::unique_ptr<Workspace> _workspace;
  GlobalNodeWeight _max_cluster_weight = 0;
};

} // namespace kaminpar::dist
