/*******************************************************************************
 * Selects distributed partitioning components and checks their requirements.
 *
 * @file:   component_selection.cc
 * @author: Daniel Seemaier
 * @date:   06.11.2021
 ******************************************************************************/
#include "kaminpar-dist/component_selection.h"

#include <memory>

#include "kaminpar-dist/catalog.h"
#include "kaminpar-dist/coarsening/contraction.h"
#include "kaminpar-dist/dkaminpar.h"
#include "kaminpar-dist/graph/distributed_graph.h"
#include "kaminpar-dist/refinement/balancer/node_balancer.h"
#include "kaminpar-dist/refinement/multi_refiner.h"

// Gain caches
#include "kaminpar-dist/refinement/gains/on_the_fly_gain_cache.h"

#ifdef KAMINPAR_EXPERIMENTAL
#include "kaminpar-dist/refinement/gains/compact_hashing_gain_cache.h"
#include "kaminpar-dist/refinement/gains/lazy_compact_hashing_gain_cache.h"
#endif // KAMINPAR_EXPERIMENTAL

namespace kaminpar::dist::selection {

std::unique_ptr<Partitioner>
create_partitioner(const Context &ctx, const DistributedGraph &graph, const PartitioningMode mode) {
  const auto &scheme = component::lookup(partitioner_components(), mode);
  component::require_storage(scheme, graph.storage());
  return scheme.make(ctx, graph);
}

std::unique_ptr<Partitioner> create_partitioner(const Context &ctx, const DistributedGraph &graph) {
  return create_partitioner(ctx, graph, ctx.partitioning.mode);
}

namespace {

class CheckedInitialPartitioner final : public InitialPartitioner {
public:
  CheckedInitialPartitioner(
      const InitialPartitionerComponent &entry, const InitialPartitioningContext &config
  )
      : _selected{entry, entry.make(config)} {}

  shm::PartitionedGraph
  initial_partition(const shm::Graph &graph, const shm::PartitionContext &partition) final {
    return _selected
        .bind({.storage = graph.storage(), .minimum_weights = partition.has_min_block_weights()})
        .initial_partition(graph, partition);
  }

private:
  component::Instance<InitialPartitionerComponent, InitialPartitioner> _selected;
};

class CheckedRefinerFactory final : public GlobalRefinerFactory {
public:
  CheckedRefinerFactory(
      const RefinerComponent &entry, std::unique_ptr<GlobalRefinerFactory> factory
  )
      : _selected{entry, std::move(factory)} {}

  std::unique_ptr<GlobalRefiner>
  create(DistributedPartitionedGraph &graph, const PartitionContext &partition) final {
    return _selected.bind({.storage = graph.graph().storage()}).create(graph, partition);
  }

private:
  component::Instance<RefinerComponent, GlobalRefinerFactory> _selected;
};

} // namespace

std::unique_ptr<InitialPartitioner>
create_initial_partitioner(const Context &ctx, const InitialPartitioningAlgorithm algorithm) {
  return std::make_unique<CheckedInitialPartitioner>(
      component::lookup(initial_partitioner_components(), algorithm), ctx.initial_partitioning
  );
}

std::unique_ptr<InitialPartitioner> create_initial_partitioner(const Context &ctx) {
  return create_initial_partitioner(ctx, ctx.initial_partitioning.algorithm);
}

std::unique_ptr<GlobalRefinerFactory>
create_refiner(const Context &ctx, const RefinementAlgorithm algorithm) {
  const auto &entry = component::lookup(refiner_components(), algorithm);
  return std::make_unique<CheckedRefinerFactory>(entry, entry.make(ctx));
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
  return std::make_unique<CheckedRefinerFactory>(
      selected,
      std::make_unique<NodeBalancerWithDecoupledGainCacheFactory<GainCache>>(
          config, input_k, gain_cache
      )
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

SelectedClusterer create_clusterer(
    const CoarseningContext &config,
    const ParallelContext &parallel,
    const ClusteringAlgorithm algorithm
) {
  const auto &entry = component::lookup(clustering_components(), algorithm);
  return {entry, entry.make(config, parallel)};
}

SelectedClusterer create_clusterer(const Context &ctx) {
  return create_clusterer(ctx.coarsening, ctx.parallel, ctx.coarsening.global_clustering_algorithm);
}

std::unique_ptr<CoarseGraph> contract_clustering(
    const DistributedGraph &graph,
    StaticArray<GlobalNodeID> &clustering,
    const CoarseningContext &config
) {
  component::require_storage(global_contraction_component, graph.storage());
  return global_contraction_component.contract(graph, clustering, config);
}

} // namespace kaminpar::dist::selection
