/*******************************************************************************
 * Clustering via heavy edge matching with label propagation fallback.
 *
 * @file:   hem_lp_clusterer.h
 * @author: Daniel Seemaier
 * @date:   19.12.2022
 ******************************************************************************/
#pragma once

#include "kaminpar-dist/coarsening/clusterer.h"
#include "kaminpar-dist/component_selection.h"
#include "kaminpar-dist/dkaminpar.h"

namespace kaminpar::dist {

class HEMLPClusterer final : public Clusterer {
public:
  HEMLPClusterer(SelectedClusterer hem, SelectedClusterer lp);

  HEMLPClusterer(const HEMLPClusterer &) = delete;
  HEMLPClusterer &operator=(const HEMLPClusterer &) = delete;

  HEMLPClusterer(HEMLPClusterer &&) noexcept = default;
  HEMLPClusterer &operator=(HEMLPClusterer &&) = delete;

  void set_max_cluster_weight(GlobalNodeWeight weight) final;

  void cluster(StaticArray<GlobalNodeID> &clustering, const DistributedGraph &graph) final;

private:
  static GlobalNodeID compute_size_after_matching_contraction(
      const StaticArray<GlobalNodeID> &clustering, const DistributedGraph &graph
  );

  bool _fallback = false;

  SelectedClusterer _lp;
  SelectedClusterer _hem;
};

} // namespace kaminpar::dist
