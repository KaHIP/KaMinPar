/*******************************************************************************
 * Parallel k-way label propagation refiner.
 *
 * @file:   lp_refiner.cc
 * @author: Daniel Seemaier
 * @date:   30.09.2021
 ******************************************************************************/
#include "kaminpar-shm/refinement/lp/lp_refiner.h"

#include <limits>
#include <memory>
#include <span>

#include "kaminpar-shm/algorithms/iteration_order.h"
#include "kaminpar-shm/algorithms/label_propagation/balanced_node_processor.h"
#include "kaminpar-shm/algorithms/label_propagation/balanced_state.h"
#include "kaminpar-shm/algorithms/label_propagation/node_processing.h"
#include "kaminpar-shm/algorithms/label_propagation/rating_map_pool.h"
#include "kaminpar-shm/context.h"
#include "kaminpar-shm/datastructures/graph.h"
#include "kaminpar-shm/refinement/catalog.h"

#include "kaminpar-common/heap_profiler.h"
#include "kaminpar-common/timer.h"

namespace kaminpar::shm {

using BalancedRatingMaps =
    lp::RatingMapPool<BlockID, EdgeWeight, lp::adaptive_rating_map::SparseMap>;

class LPRefinementWorkspace {
public:
  explicit LPRefinementWorkspace(const LabelPropagationRefinementContext &config)
      : config(config),
        chunk_shuffled(permutations) {}

  void ensure_capacity(const BlockID num_blocks) {
    rating_maps.ensure_capacity(num_blocks);
  }

  void begin_round() {
    statistics.clear();
  }

  void free() {
    state.free();
    rating_maps.free();
    statistics.clear();
  }

  lp::BalancedState state;
  BalancedRatingMaps rating_maps;
  lp::RoundStatistics statistics;

  const LabelPropagationRefinementContext &config;
  ChunkShuffledIterationOrder::Permutations permutations;
  InOrderIterationOrder in_order;
  ChunkShuffledIterationOrder chunk_shuffled;
};

namespace {

template <typename Graph> class LPRefinementRunner {
  static constexpr std::size_t kInfiniteIterations = std::numeric_limits<std::size_t>::max();

public:
  LPRefinementRunner(
      const Graph &graph,
      PartitionedGraph &p_graph,
      const PartitionContext &p_ctx,
      const std::span<const NodeID> communities,
      LPRefinementWorkspace &workspace
  )
      : _graph(graph),
        _p_graph(p_graph),
        _p_ctx(p_ctx),
        _communities(communities),
        _workspace(workspace) {}

  bool run() {
    _workspace.ensure_capacity(_p_ctx.k);
    _workspace.state.reset(_p_graph, _p_ctx, _communities, false);

    lp::BalancedNodeProcessor processor(
        _graph, _workspace.state, _workspace.rating_maps, _workspace.statistics, _p_ctx.k
    );

    const std::size_t max_iterations = _workspace.config.num_iterations == 0
                                           ? kInfiniteIterations
                                           : _workspace.config.num_iterations;
    for (std::size_t iteration = 0; iteration < max_iterations; ++iteration) {
      SCOPED_TIMER(iteration == 0 ? "Initial iteration" : "Remaining iterations");
      _workspace.begin_round();

      const bool is_first = (iteration == 0);
      if (is_first) {
        auto kernel = lp::make_first_iter_kernel(processor);
        for_each(kernel);
      } else {
        auto kernel = lp::make_single_phase_kernel(processor);
        for_each(kernel);
      }

      if (_workspace.statistics.totals().moved == 0) {
        break;
      }
    }

    return true;
  }

private:
  template <typename Kernel> void for_each(Kernel &kernel) {
    if (_workspace.config.iteration_order == LabelPropagationIterationOrder::IN_ORDER) {
      _workspace.in_order.for_each(kernel);
    } else {
      _workspace.chunk_shuffled.for_each(kernel);
    }
  }

  const Graph &_graph;
  PartitionedGraph &_p_graph;
  const PartitionContext &_p_ctx;
  std::span<const NodeID> _communities;
  LPRefinementWorkspace &_workspace;
};

} // namespace

LabelPropagationRefiner::LabelPropagationRefiner(const LabelPropagationRefinementContext &config)
    : _workspace(std::make_unique<LPRefinementWorkspace>(config)) {}

LabelPropagationRefiner::LabelPropagationRefiner(LabelPropagationRefiner &&) noexcept = default;

LabelPropagationRefiner &
LabelPropagationRefiner::operator=(LabelPropagationRefiner &&) noexcept = default;

LabelPropagationRefiner::~LabelPropagationRefiner() = default;

std::string LabelPropagationRefiner::name() const {
  return "Label Propagation";
}

void LabelPropagationRefiner::initialize(const Graph &graph) {
  if (_workspace->config.iteration_order == LabelPropagationIterationOrder::IN_ORDER) {
    _workspace->in_order.initialize(graph.n());
  } else {
    reified(graph, [&](const auto &concrete) { _workspace->chunk_shuffled.initialize(concrete); });
  }
}

bool LabelPropagationRefiner::refine(PartitionedGraph &p_graph, const PartitionContext &p_ctx) {
  SCOPED_HEAP_PROFILER("Label Propagation");
  SCOPED_TIMER("Label Propagation");

  return reified(p_graph.graph(), [&]<typename ConcreteGraph>(const ConcreteGraph &graph) {
    return LPRefinementRunner<ConcreteGraph>(graph, p_graph, p_ctx, _communities, *_workspace)
        .run();
  });
}

void LabelPropagationRefiner::set_communities(const std::span<const NodeID> communities) {
  _communities = communities;
}

namespace {

void print_config(const RefinementContext &r_ctx, std::ostream &out) {
  if (r_ctx.includes_algorithm(RefinementAlgorithm::LABEL_PROPAGATION) ||
      r_ctx.includes_algorithm(RefinementAlgorithm::UNCONSTRAINED_LABEL_PROPAGATION)) {
    out << "Label propagation:\n";
    out << "  Number of iterations:       " << r_ctx.lp.num_iterations << "\n";
    if (r_ctx.includes_algorithm(RefinementAlgorithm::UNCONSTRAINED_LABEL_PROPAGATION)) {
      out << "  Unconstrained min gain:     "
          << 100.0 * r_ctx.lp.unconstrained_min_improvement_factor << "%\n";
      if (r_ctx.lp.unconstrained_weak_strong_balancing) {
        out << "  Unconstrained balancing:    weak/strong (gain density)\n";
      }
    }
    if (r_ctx.includes_algorithm(RefinementAlgorithm::LABEL_PROPAGATION)) {
      out << "  Iteration order:            " << r_ctx.lp.iteration_order << "\n";
    }
  }
}

} // namespace

constinit const RefinerComponent lp_refiner_component{
    .id = RefinementAlgorithm::LABEL_PROPAGATION,
    .name = "lp",
    .aliases = {},
    .capabilities =
        {.storage = component::Storage::ANY,
         .minimum_weights = component::MinimumWeights::SUPPORTED,
         .restricted_communities = true},
    .make = [](RefinerInputs inputs) -> std::unique_ptr<Refiner> {
      return std::make_unique<LabelPropagationRefiner>(inputs.config.lp);
    },
    .print_config = print_config,
};

} // namespace kaminpar::shm
