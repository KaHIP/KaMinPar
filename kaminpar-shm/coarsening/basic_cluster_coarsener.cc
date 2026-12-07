/*******************************************************************************
 * Coarsener that is optimized to contract clusterings.
 *
 * @file:   basic_cluster_coarsener.cc
 * @author: Daniel Seemaier
 * @date:   29.09.2021
 ******************************************************************************/
#include "kaminpar-shm/coarsening/basic_cluster_coarsener.h"

#include "kaminpar-shm/coarsening/components.h"
#include "kaminpar-shm/coarsening/contraction/cluster_contraction.h"
#include "kaminpar-shm/factories.h"
#include "kaminpar-shm/kaminpar.h"

#include "kaminpar-common/datastructures/static_array.h"
#include "kaminpar-common/heap_profiler.h"

namespace kaminpar::shm {

namespace {

SET_DEBUG(false);

}

BasicClusterCoarsener::BasicClusterCoarsener(
    const CoarseningContext &config,
    const PartitionContext &p_ctx,
    int num_threads,
    std::unique_ptr<Clusterer> clusterer
)
    : AbstractClusterCoarsener(config, p_ctx, num_threads, std::move(clusterer)) {}

bool BasicClusterCoarsener::coarsen() {
  START_HEAP_PROFILER("Allocation");
  StaticArray<NodeID> clustering(current().n(), static_array::noinit);
  STOP_HEAP_PROFILER();

  const bool free_allocated_memory = !keep_allocated_memory();
  const NodeID prev_n = current().n();

  compute_clustering_for_current_graph(clustering);
  contract_current_graph_and_push(clustering);

  if (free_allocated_memory) {
    _contraction_m_ctx.buckets.free();
    _contraction_m_ctx.buckets_index.free();
    _contraction_m_ctx.all_buffered_nodes.free();
  }

  return has_not_converged(prev_n);
}

constinit const CoarseningComponent basic_cluster_coarsener_component{
    .id = CoarseningAlgorithm::BASIC_CLUSTERING,
    .name = "basic-clustering",
    .aliases = {"clustering"},
    .capabilities =
        {
            .storage = component::Storage::ANY,
            .minimum_weights = component::MinimumWeights::SUPPORTED,
            .restricted_communities = true,
        },
    .make = factory::make_cluster_coarsener<BasicClusterCoarsener>,
};

} // namespace kaminpar::shm
