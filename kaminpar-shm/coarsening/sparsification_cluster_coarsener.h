/*******************************************************************************
 * Coarsens the graph by contracting clusters and sparsifying the coarse edges.
 *
 * @file:   sparsification_cluster_coarsener.h
 * @author: Dominik Rosch, Daniel Seemaier
 * @date:   28.03.2025
 ******************************************************************************/
#pragma once

#include "kaminpar-shm/coarsening/abstract_cluster_coarsener.h"
#include "kaminpar-shm/coarsening/contraction/cluster_contraction.h"
#include "kaminpar-shm/kaminpar.h"

namespace kaminpar::shm {
class SparsificationClusterCoarsener : public AbstractClusterCoarsener {
public:
  SparsificationClusterCoarsener(
      const CoarseningContext &config,
      const PartitionContext &p_ctx,
      int num_threads,
      std::unique_ptr<Clusterer> clusterer
  );

  SparsificationClusterCoarsener(const SparsificationClusterCoarsener &) = delete;
  SparsificationClusterCoarsener &operator=(const SparsificationClusterCoarsener) = delete;

  SparsificationClusterCoarsener(SparsificationClusterCoarsener &&) = delete;
  SparsificationClusterCoarsener &operator=(SparsificationClusterCoarsener &&) = delete;

  bool coarsen() final;

  std::string explain() final;

private:
  std::unique_ptr<CoarseGraph> recontract_with_threshold_sparsification(
      NodeID c_n,
      EdgeID c_m,
      StaticArray<EdgeWeight> c_edge_weights,
      StaticArray<NodeID> mapping,
      EdgeID target_m
  );

  std::unique_ptr<CoarseGraph> recontract_with_weighted_uniform_sampling(
      NodeID c_n, EdgeWeight total_edge_weight, StaticArray<NodeID> mapping, EdgeID target_m
  );

  EdgeID sparsification_target(EdgeID old_m, NodeID old_n, EdgeID new_m) const;

  const SparsificationClusterCoarseningContext &_s_ctx;

  EdgeID _prev_unsparsified_m = 0;
  EdgeID _prev_sparsified_m = 0;
  EdgeID _prev_sparsification_target_m = 0;
};

} // namespace kaminpar::shm
