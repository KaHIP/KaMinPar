/*******************************************************************************
 * Constructs the distributed partitioning components selected in the context.
 *
 * @file:   factories.cc
 * @author: Daniel Seemaier
 * @date:   06.11.2021
 ******************************************************************************/
#include "kaminpar-dist/factories.h"

#include <memory>

#include "kaminpar-dist/catalog.h"
#include "kaminpar-dist/datastructures/distributed_graph.h"
#include "kaminpar-dist/dkaminpar.h"
#include "kaminpar-dist/refinement/balancer/node_balancer.h"
#include "kaminpar-dist/refinement/multi_refiner.h"

// Gain caches
#include "kaminpar-dist/refinement/gains/on_the_fly_gain_cache.h"

#ifdef KAMINPAR_EXPERIMENTAL
#include "kaminpar-dist/refinement/gains/compact_hashing_gain_cache.h"
#include "kaminpar-dist/refinement/gains/lazy_compact_hashing_gain_cache.h"
#endif // KAMINPAR_EXPERIMENTAL

// Coarsening
#include "kaminpar-dist/coarsening/global_cluster_coarsener.h"

namespace kaminpar::dist::factory {

std::unique_ptr<Partitioner>
create_partitioner(const Context &ctx, const DistributedGraph &graph, const PartitioningMode mode) {
  return component::lookup(partitioner_components(), mode).make(ctx, graph);
}

std::unique_ptr<Partitioner> create_partitioner(const Context &ctx, const DistributedGraph &graph) {
  return create_partitioner(ctx, graph, ctx.partitioning.mode);
}

std::unique_ptr<InitialPartitioner>
create_initial_partitioner(const Context &ctx, const InitialPartitioningAlgorithm algorithm) {
  return component::lookup(initial_partitioner_components(), algorithm)
      .make(ctx.initial_partitioning);
}

std::unique_ptr<InitialPartitioner> create_initial_partitioner(const Context &ctx) {
  return create_initial_partitioner(ctx, ctx.initial_partitioning.algorithm);
}

std::unique_ptr<GlobalRefinerFactory>
create_refiner(const Context &ctx, const RefinementAlgorithm algorithm) {
  return component::lookup(refiner_components(), algorithm).make(ctx);
}

std::unique_ptr<GlobalRefinerFactory> create_refiner(const Context &ctx) {
  if (ctx.refinement.algorithms.size() == 1) {
    return create_refiner(ctx, ctx.refinement.algorithms.front());
  }

  std::unordered_map<RefinementAlgorithm, std::unique_ptr<GlobalRefinerFactory>> factories;
  for (const RefinementAlgorithm algorithm : ctx.refinement.algorithms) {
    if (factories.find(algorithm) == factories.end()) {
      factories[algorithm] = create_refiner(ctx, algorithm);
    }
  }

  return std::make_unique<MultiRefinerFactory>(std::move(factories), ctx.refinement.algorithms);
}

template <typename GainCache>
std::unique_ptr<GlobalRefinerFactory> create_refiner_with_decoupled_gain_cache(
    const NodeBalancerContext &config,
    BlockID input_k,
    const RefinementAlgorithm algorithm,
    GainCache &gain_cache
) {
  const auto &selected = component::lookup(refiner_components(), algorithm);
  if (!selected.accepts_external_gain_cache) {
    throw std::invalid_argument(std::string(selected.name) + " cannot use an external gain cache");
  }
  return std::make_unique<NodeBalancerWithDecoupledGainCacheFactory<GainCache>>(
      config, input_k, gain_cache
  );
}

template std::unique_ptr<GlobalRefinerFactory>
create_refiner_with_decoupled_gain_cache<OnTheFlyGainCache<DistributedCSRGraph>>(
    const NodeBalancerContext &config,
    BlockID input_k,
    const RefinementAlgorithm algorithm,
    OnTheFlyGainCache<DistributedCSRGraph> &gain_cache
);

#ifdef KAMINPAR_EXPERIMENTAL
template std::unique_ptr<GlobalRefinerFactory>
create_refiner_with_decoupled_gain_cache<CompactHashingGainCache<DistributedCSRGraph>>(
    const NodeBalancerContext &config,
    BlockID input_k,
    const RefinementAlgorithm algorithm,
    CompactHashingGainCache<DistributedCSRGraph> &gain_cache
);

template std::unique_ptr<GlobalRefinerFactory>
create_refiner_with_decoupled_gain_cache<LazyCompactHashingGainCache<DistributedCSRGraph>>(
    const NodeBalancerContext &config,
    BlockID input_k,
    const RefinementAlgorithm algorithm,
    LazyCompactHashingGainCache<DistributedCSRGraph> &gain_cache
);
#endif // KAMINPAR_EXPERIMENTAL

std::unique_ptr<Coarsener> create_coarsener(const Context &ctx) {
  return global_coarsener_component.make(ctx.coarsening, ctx.partition, create_clusterer(ctx));
}

std::unique_ptr<Clusterer>
create_clusterer(const Context &ctx, const ClusteringAlgorithm algorithm) {
  return component::lookup(clustering_components(), algorithm).make(ctx.coarsening, ctx.parallel);
}

std::unique_ptr<Clusterer> create_clusterer(const Context &ctx) {
  return create_clusterer(ctx, ctx.coarsening.global_clustering_algorithm);
}

} // namespace kaminpar::dist::factory
