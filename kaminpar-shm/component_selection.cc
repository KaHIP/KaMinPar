/*******************************************************************************
 * Selects shared-memory partitioning components and checks their requirements.
 *
 * @file:   component_selection.cc
 * @author: Daniel Seemaier
 * @date:   21.09.2021
 ******************************************************************************/
#include "kaminpar-shm/component_selection.h"

#include <algorithm>
#include <memory>
#include <utility>

#include "kaminpar-shm/coarsening/catalog.h"
#include "kaminpar-shm/coarsening/clusterer.h"
#include "kaminpar-shm/coarsening/coarsener.h"
#include "kaminpar-shm/coarsening/contraction/cluster_contraction.h"
#include "kaminpar-shm/initial_partitioning/bipartitioning/catalog.h"
#include "kaminpar-shm/initial_partitioning/bipartitioning/initial_flat_bipartitioner.h"
#include "kaminpar-shm/initial_partitioning/refinement/catalog.h"
#include "kaminpar-shm/initial_partitioning/refinement/initial_refiner.h"
#include "kaminpar-shm/partitioning/catalog.h"
#include "kaminpar-shm/partitioning/partitioner.h"
#include "kaminpar-shm/refinement/catalog.h"
#include "kaminpar-shm/refinement/multi_refiner.h"
#include "kaminpar-shm/refinement/refiner.h"

#include "kaminpar-common/logger.h"
#include "kaminpar-common/math.h"

namespace kaminpar::shm::selection {

struct FactoryAccess {
  template <typename... Args> static auto invoke(const auto &factory, Args &&...args) {
    return factory._create(std::forward<Args>(args)...);
  }
};

namespace {

std::unique_ptr<Partitioner> create_partitioner(
    const Graph &graph,
    const Context &ctx,
    const PartitionerComponent &scheme,
    const PreviousPartition *previous
) {
  SCOPED_HEAP_PROFILER("Create partitioner");
  component::require_capabilities(scheme, graph, ctx.partition);
  component::require_communities(scheme, previous != nullptr);
  if (scheme.power_of_two_blocks_only && !math::is_power_of_2(ctx.partition.k)) {
    throw std::invalid_argument(std::string(scheme.name) + " requires k to be a power of two");
  }
  return FactoryAccess::invoke(scheme.create, graph, ctx, previous);
}

} // namespace

std::unique_ptr<Partitioner> create_partitioner(const Graph &graph, const Context &ctx) {
  return create_partitioner(graph, ctx, ctx.partitioning.mode);
}

std::unique_ptr<Partitioner>
create_partitioner(const Graph &graph, const Context &ctx, const PartitioningMode mode) {
  return create_partitioner(graph, ctx, component::lookup(partitioner_components(), mode), nullptr);
}

std::unique_ptr<Partitioner>
create_deep_partitioner(const Graph &graph, const Context &ctx, const PreviousPartition previous) {
  if (previous.communities.size() != graph.n() || previous.context.k == 0 ||
      previous.context.k > ctx.partition.k) {
    throw std::invalid_argument("Invalid previous partition for deep partitioning");
  }
  return create_partitioner(graph, ctx, deep_scheme, &previous);
}

namespace {

template <typename Strategy, typename Mode>
const Strategy &select_initial_strategy(
    const std::span<const Strategy> strategies,
    const Mode mode,
    const PartitionContext &partition,
    const PreviousPartition *previous
) {
  const auto &strategy = component::lookup(strategies, mode);
  if (strategy.requires_previous_partition && previous == nullptr) {
    throw std::invalid_argument(
        std::string(strategy.name) + " initial partitioning requires a previous partition"
    );
  }
  if (strategy.power_of_two_blocks_only && !math::is_power_of_2(partition.k)) {
    throw std::invalid_argument(
        std::string(strategy.name) + " initial partitioning requires k to be a power of two"
    );
  }
  component::require_minimum_weights(strategy, partition.has_min_block_weights());
  component::require_communities(strategy, previous != nullptr);
  return strategy;
}

} // namespace

const DeepInitialStrategy &
select_deep_initial_strategy(const Context &ctx, const PreviousPartition *previous) {
  return select_initial_strategy(
      deep_initial_strategies(),
      ctx.partitioning.deep_initial_partitioning_mode,
      ctx.partition,
      previous
  );
}

const KwayInitialStrategy &select_kway_initial_strategy(const Context &ctx) {
  return select_initial_strategy(
      kway_initial_strategies(),
      ctx.partitioning.kway_initial_partitioning_mode,
      ctx.partition,
      nullptr
  );
}

std::unique_ptr<CoarseGraph> contract_clustering(
    const Graph &graph, StaticArray<NodeID> clustering, const ContractionCoarseningContext &con_ctx
) {
  contraction::MemoryContext m_ctx;
  return contract_clustering(graph, std::move(clustering), con_ctx, m_ctx);
}

std::unique_ptr<CoarseGraph> contract_clustering(
    const Graph &graph,
    StaticArray<NodeID> clustering,
    const ContractionCoarseningContext &con_ctx,
    contraction::MemoryContext &m_ctx
) {
  const auto &selected = component::lookup(contraction_components(), con_ctx.algorithm);
  component::require_storage(selected, graph.storage());
  return FactoryAccess::invoke(selected.contract, graph, std::move(clustering), con_ctx, m_ctx);
}

SelectedClusterer create_clusterer(const ClusterCoarseningContext &config) {
  const auto &entry = component::lookup(clustering_components(), config.algorithm);
  return {entry, FactoryAccess::invoke(entry.make, config)};
}

std::unique_ptr<Coarsener> create_coarsener(const Context &ctx, const PartitionContext &p_ctx) {
  const auto &coarsener = component::lookup(coarsening_components(), ctx.coarsening.algorithm);
  component::require_minimum_weights(coarsener, p_ctx.has_min_block_weights());
  return FactoryAccess::invoke(coarsener.make, ctx.coarsening, p_ctx, ctx.parallel.num_threads);
}

std::unique_ptr<Coarsener> create_coarsener(const Context &ctx) {
  return create_coarsener(ctx, ctx.partition);
}

namespace {

class CheckedRefiner final : public Refiner {
public:
  CheckedRefiner(const RefinerComponent &component, std::unique_ptr<Refiner> implementation)
      : _component(component),
        _implementation(std::move(implementation)) {}

  std::string name() const final {
    return _implementation->name();
  }

  void initialize(const Graph &graph) final {
    if (!_skip_for_communities && accepts_graph(graph)) {
      _implementation->set_output_prefix(_output_prefix);
      _implementation->set_output_level(_output_level);
      _implementation->initialize(graph);
    }
  }

  bool refine(PartitionedGraph &graph, const PartitionContext &partition) final {
    if (_skip_for_communities) {
      return false;
    }
    if (!accepts_graph(graph.graph())) {
      LOG_WARNING << "Skipping " << _component.name << " on a level with unsupported graph storage";
      return false;
    }
    component::require_minimum_weights(_component, partition.has_min_block_weights());
    return _implementation->refine(graph, partition);
  }

  void set_communities(const std::span<const NodeID> communities) final {
    const bool skip = !communities.empty() && !_component.capabilities.restricted_communities;
    if (skip && !_skip_for_communities) {
      LOG << "Skipping " << _component.name << " during community-restricted refinement";
    }
    _skip_for_communities = skip;
    if (!_skip_for_communities) {
      _implementation->set_communities(communities);
    }
  }

private:
  bool accepts_graph(const Graph &graph) const {
    if (_component.skip_unsupported_storage) {
      return _component.capabilities.supports_storage(graph.storage());
    }
    component::require_storage(_component, graph.storage());
    return true;
  }

  RefinerComponent _component;
  std::unique_ptr<Refiner> _implementation;
  bool _skip_for_communities = false;
};

} // namespace

std::unique_ptr<Refiner> create_refiner(const RefinerComponent &entry, RefinerInputs inputs) {
  return std::make_unique<CheckedRefiner>(entry, FactoryAccess::invoke(entry.make, inputs));
}

namespace {

std::unique_ptr<Refiner> create_refiner(const Context &ctx, const RefinementAlgorithm algorithm) {
  return selection::create_refiner(
      component::lookup(refiner_components(), algorithm),
      {ctx.refinement, ctx.partition, ctx.parallel}
  );
}

} // namespace

std::unique_ptr<Refiner> create_refiner(const Context &ctx) {
  SCOPED_HEAP_PROFILER("Refiner Allocation");

  if (ctx.refinement.algorithms.empty()) {
    return create_refiner(ctx, RefinementAlgorithm::NOOP);
  }
  if (ctx.refinement.algorithms.size() == 1) {
    return create_refiner(ctx, ctx.refinement.algorithms.front());
  }

  std::unordered_map<RefinementAlgorithm, std::unique_ptr<Refiner>> refiners;
  for (const RefinementAlgorithm algorithm : ctx.refinement.algorithms) {
    if (refiners.find(algorithm) == refiners.end()) {
      refiners[algorithm] = create_refiner(ctx, algorithm);
    }
  }

  return std::make_unique<MultiRefiner>(std::move(refiners), ctx.refinement.algorithms);
}

namespace {

class CheckedInitialRefiner final : public InitialRefiner {
public:
  CheckedInitialRefiner(
      const InitialRefinerComponent &entry, std::unique_ptr<InitialRefiner> worker
  )
      : _selected{entry, std::move(worker)} {}

  void init(const CSRGraph &graph) final {
    _selected.worker->init(graph);
  }

  bool refine(PartitionedGraph &graph, const PartitionContext &partition) final {
    return _selected.bind(graph.graph(), partition).refine(graph, partition);
  }

  std::optional<EdgeWeight> last_edge_cut() const final {
    return _selected.worker->last_edge_cut();
  }

private:
  component::Instance<InitialRefinerComponent, InitialRefiner> _selected;
};

std::unique_ptr<InitialRefiner> create_initial_refiner(
    const InitialRefinementContext &r_ctx, const InitialRefinementAlgorithm algorithm
) {
  const auto &entry = component::lookup(initial_refiner_components(), algorithm);
  component::require_storage(entry, component::Storage::CSR);
  auto worker = FactoryAccess::invoke(entry.create, r_ctx);
  // Initial refinement always receives CSR. Only lower bounds can vary between calls.
  if (entry.capabilities.minimum_weights == component::MinimumWeights::UNSUPPORTED) {
    return std::make_unique<CheckedInitialRefiner>(entry, std::move(worker));
  }
  return worker;
}

} // namespace

std::unique_ptr<InitialRefiner> create_initial_refiner(const InitialRefinementContext &r_ctx) {
  if (r_ctx.algorithms.empty()) {
    return create_initial_refiner(r_ctx, initial_noop_component.id);
  }

  if (r_ctx.algorithms.size() == 1) {
    return create_initial_refiner(r_ctx, r_ctx.algorithms.front());
  }

  std::unordered_map<InitialRefinementAlgorithm, std::unique_ptr<InitialRefiner>> refiners;
  for (const InitialRefinementAlgorithm algorithm : r_ctx.algorithms) {
    if (refiners.contains(algorithm)) {
      continue;
    }

    refiners[algorithm] = create_initial_refiner(r_ctx, algorithm);
  }

  return std::make_unique<InitialMultiRefiner>(std::move(refiners), r_ctx.algorithms);
}

std::vector<InitialBipartitionerCandidate>
create_initial_bipartitioners(const InitialPoolPartitionerContext &config) {
  std::vector<InitialBipartitionerCandidate> candidates;
  for (const auto id : selected_initial_bipartitioners(config)) {
    const auto &entry = component::lookup(initial_bipartitioner_components(), id);
    if (std::ranges::any_of(candidates, [id](const auto &candidate) {
          return candidate.component.id == id;
        })) {
      throw std::invalid_argument("Duplicate initial bipartitioner: " + std::string(entry.name));
    }
    component::require_storage(entry, component::Storage::CSR);
    candidates.push_back({entry, FactoryAccess::invoke(entry.create, config)});
  }
  if (candidates.empty()) {
    throw std::invalid_argument("The initial bipartitioner pool needs at least one algorithm");
  }
  return candidates;
}

} // namespace kaminpar::shm::selection
