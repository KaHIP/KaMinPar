/*******************************************************************************
 * Selects distributed partitioning components and checks their requirements.
 *
 * @file:   component_selection.h
 * @author: Daniel Seemaier
 * @date:   06.11.2021
 ******************************************************************************/
#pragma once

#include <memory>

#include "kaminpar-dist/dkaminpar.h"

#include "kaminpar-common/component_instance.h"

namespace kaminpar {
template <typename T> class StaticArray;
} // namespace kaminpar

namespace kaminpar::dist {
class Partitioner;
class InitialPartitioner;
class GlobalRefinerFactory;
class Coarsener;
class CoarseGraph;
class Clusterer;
struct ClusteringComponent;
using SelectedClusterer = component::Instance<ClusteringComponent, Clusterer>;
} // namespace kaminpar::dist

namespace kaminpar::dist::selection {

std::unique_ptr<Partitioner>
create_partitioner(const Context &ctx, const DistributedGraph &graph, PartitioningMode mode);

std::unique_ptr<Partitioner> create_partitioner(const Context &ctx, const DistributedGraph &graph);

std::unique_ptr<InitialPartitioner>
create_initial_partitioner(const Context &ctx, InitialPartitioningAlgorithm algorithm);

std::unique_ptr<InitialPartitioner> create_initial_partitioner(const Context &ctx);

std::unique_ptr<GlobalRefinerFactory>
create_refiner(const Context &ctx, RefinementAlgorithm algorithm);

std::unique_ptr<GlobalRefinerFactory> create_refiner(const Context &ctx);

template <typename GainCache>
std::unique_ptr<GlobalRefinerFactory> create_refiner_with_decoupled_gain_cache(
    const NodeBalancerContext &config,
    BlockID input_k,
    RefinementAlgorithm algorithm,
    GainCache &gain_cache
);

std::unique_ptr<Coarsener> create_coarsener(const Context &ctx);

SelectedClusterer create_clusterer(
    const CoarseningContext &config, const ParallelContext &parallel, ClusteringAlgorithm algorithm
);

SelectedClusterer create_clusterer(const Context &ctx);

std::unique_ptr<CoarseGraph> contract_clustering(
    const DistributedGraph &graph,
    StaticArray<GlobalNodeID> &clustering,
    const CoarseningContext &config
);

} // namespace kaminpar::dist::selection
