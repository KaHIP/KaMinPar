/*******************************************************************************
 * Selects shared-memory partitioning components and checks their requirements.
 *
 * @file:   component_selection.h
 * @author: Daniel Seemaier
 * @date:   21.09.2021
 ******************************************************************************/
#pragma once

#include <memory>
#include <vector>

#include "kaminpar-shm/kaminpar.h"
#include "kaminpar-shm/partitioning/initial_strategies.h"

#include "kaminpar-common/component_instance.h"

namespace kaminpar {
template <typename T> class StaticArray;
} // namespace kaminpar

namespace kaminpar::shm {
class Partitioner;
struct PreviousPartition;
class Coarsener;
class CoarseGraph;
class Clusterer;
struct ClusteringComponent;
using SelectedClusterer = component::Instance<ClusteringComponent, Clusterer>;

namespace contraction {
struct MemoryContext;
}

class Refiner;
struct RefinerComponent;
struct RefinerInputs;
class InitialRefiner;
class InitialFlatBipartitioner;
struct InitialBipartitionerComponent;
using InitialBipartitionerCandidate =
    component::Instance<InitialBipartitionerComponent, InitialFlatBipartitioner>;
} // namespace kaminpar::shm

namespace kaminpar::shm::selection {

std::unique_ptr<Partitioner> create_partitioner(const Graph &graph, const Context &ctx);
std::unique_ptr<Partitioner>
create_partitioner(const Graph &graph, const Context &ctx, PartitioningMode mode);

std::unique_ptr<Partitioner>
create_deep_partitioner(const Graph &graph, const Context &ctx, PreviousPartition previous);

const DeepInitialStrategy &
select_deep_initial_strategy(const Context &ctx, const PreviousPartition *previous);
const KwayInitialStrategy &select_kway_initial_strategy(const Context &ctx);

std::unique_ptr<CoarseGraph> contract_clustering(
    const Graph &graph, StaticArray<NodeID> clustering, const ContractionCoarseningContext &con_ctx
);

std::unique_ptr<CoarseGraph> contract_clustering(
    const Graph &graph,
    StaticArray<NodeID> clustering,
    const ContractionCoarseningContext &con_ctx,
    contraction::MemoryContext &m_ctx
);

SelectedClusterer create_clusterer(const ClusterCoarseningContext &ctx);

std::unique_ptr<Coarsener> create_coarsener(const Context &ctx, const PartitionContext &p_ctx);

std::unique_ptr<Coarsener> create_coarsener(const Context &ctx);

std::unique_ptr<Refiner> create_refiner(const Context &ctx);
std::unique_ptr<Refiner> create_refiner(const RefinerComponent &entry, RefinerInputs inputs);

std::unique_ptr<InitialRefiner> create_initial_refiner(const InitialRefinementContext &config);
std::vector<InitialBipartitionerCandidate>
create_initial_bipartitioners(const InitialPoolPartitionerContext &config);

} // namespace kaminpar::shm::selection
