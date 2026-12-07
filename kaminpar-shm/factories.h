/*******************************************************************************
 * Constructs the selected shared-memory partitioning components.
 *
 * @file:   factories.h
 * @author: Daniel Seemaier
 * @date:   21.09.2021
 ******************************************************************************/
#pragma once

#include "kaminpar-shm/coarsening/clusterer.h"
#include "kaminpar-shm/coarsening/coarsener.h"
#include "kaminpar-shm/kaminpar.h"
#include "kaminpar-shm/partitioning/partitioner.h"
#include "kaminpar-shm/refinement/refiner.h"

namespace kaminpar::shm::factory {

std::unique_ptr<Partitioner> create_partitioner(const Graph &graph, const Context &ctx);
std::unique_ptr<Partitioner>
create_partitioner(const Graph &graph, const Context &ctx, PartitioningMode mode);

std::unique_ptr<Clusterer> create_clusterer(const ClusterCoarseningContext &ctx);

template <typename CoarsenerType>
std::unique_ptr<Coarsener> make_cluster_coarsener(
    const CoarseningContext &config, const PartitionContext &partition, const int threads
) {
  return std::make_unique<CoarsenerType>(
      config, partition, threads, create_clusterer(config.clustering)
  );
}

std::unique_ptr<Coarsener> create_coarsener(const Context &ctx, const PartitionContext &p_ctx);

std::unique_ptr<Coarsener> create_coarsener(const Context &ctx);

std::unique_ptr<Refiner> create_refiner(const Context &ctx);

} // namespace kaminpar::shm::factory
