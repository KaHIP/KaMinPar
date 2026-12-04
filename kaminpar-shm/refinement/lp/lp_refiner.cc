/*******************************************************************************
 * Parallel k-way label propagation refiner.
 *
 * @file:   lp_refiner.cc
 * @author: Daniel Seemaier
 * @date:   30.09.2021
 ******************************************************************************/
#include "kaminpar-shm/refinement/lp/lp_refiner.h"

#include <limits>
#include <span>

#include "kaminpar-shm/algorithms/iteration_order.h"
#include "kaminpar-shm/algorithms/label_propagation/balanced_node_processor.h"
#include "kaminpar-shm/algorithms/label_propagation/balanced_state.h"
#include "kaminpar-shm/algorithms/label_propagation/node_processing.h"
#include "kaminpar-shm/algorithms/label_propagation/rating_map_pool.h"
#include "kaminpar-shm/context.h"
#include "kaminpar-shm/refinement/catalog.h"

#include "kaminpar-common/heap_profiler.h"
#include "kaminpar-common/timer.h"

namespace kaminpar::shm {

using BalancedRatingMaps =
    lp::RatingMapPool<BlockID, EdgeWeight, lp::adaptive_rating_map::SparseMap>;

class LPRefinementWorkspace {
public:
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
};

namespace {

template <typename Graph> class LPRefinementRunner {
  static constexpr std::size_t kInfiniteIterations = std::numeric_limits<std::size_t>::max();

public:
  LPRefinementRunner(
      const Graph &graph,
      PartitionedGraph &p_graph,
      const PartitionContext &p_ctx,
      const LabelPropagationRefinementContext &lp_ctx,
      const std::span<const NodeID> communities,
      LPRefinementWorkspace &workspace,
      InOrderIterationOrder &in_order,
      ChunkShuffledIterationOrder &chunk_shuffled
  )
      : _graph(graph),
        _p_graph(p_graph),
        _p_ctx(p_ctx),
        _lp_ctx(lp_ctx),
        _communities(communities),
        _workspace(workspace),
        _in_order(in_order),
        _chunk_shuffled(chunk_shuffled) {}

  bool run() {
    _workspace.ensure_capacity(_p_ctx.k);
    _workspace.state.reset(_p_graph, _p_ctx, _communities, false);

    lp::BalancedNodeProcessor processor(
        _graph, _workspace.state, _workspace.rating_maps, _workspace.statistics, _p_ctx.k
    );

    const std::size_t max_iterations =
        _lp_ctx.num_iterations == 0 ? kInfiniteIterations : _lp_ctx.num_iterations;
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
    if (_lp_ctx.iteration_order == LabelPropagationIterationOrder::IN_ORDER) {
      _in_order.for_each(kernel);
    } else {
      _chunk_shuffled.for_each(kernel);
    }
  }

  const Graph &_graph;
  PartitionedGraph &_p_graph;
  const PartitionContext &_p_ctx;
  const LabelPropagationRefinementContext &_lp_ctx;
  std::span<const NodeID> _communities;
  LPRefinementWorkspace &_workspace;
  InOrderIterationOrder &_in_order;
  ChunkShuffledIterationOrder &_chunk_shuffled;
};

} // namespace

class LPRefinerImplWrapper {
public:
  explicit LPRefinerImplWrapper(const LabelPropagationRefinementContext &config)
      : _lp_ctx(config),
        _chunk_shuffled(_permutations) {}

  void initialize(const Graph &graph) {
    if (_lp_ctx.iteration_order == LabelPropagationIterationOrder::IN_ORDER) {
      _in_order.initialize(graph.n());
    } else {
      reified(graph, [&](const auto &concrete) { _chunk_shuffled.initialize(concrete); });
    }
  }

  bool refine(PartitionedGraph &p_graph, const PartitionContext &p_ctx) {
    SCOPED_HEAP_PROFILER("Label Propagation");
    SCOPED_TIMER("Label Propagation");

    return reified(p_graph, [&]<typename ConcreteGraph>(const ConcreteGraph &graph) {
      return LPRefinementRunner<ConcreteGraph>(
                 graph,
                 p_graph,
                 p_ctx,
                 _lp_ctx,
                 _communities,
                 _workspace,
                 _in_order,
                 _chunk_shuffled
      )
          .run();
    });
  }

  void set_communities(const std::span<const NodeID> communities) {
    _communities = communities;
  }

private:
  const LabelPropagationRefinementContext &_lp_ctx;
  LPRefinementWorkspace _workspace;

  ChunkShuffledIterationOrder::Permutations _permutations;
  InOrderIterationOrder _in_order;
  ChunkShuffledIterationOrder _chunk_shuffled;

  std::span<const NodeID> _communities;
};

LabelPropagationRefiner::LabelPropagationRefiner(const LabelPropagationRefinementContext &config)
    : _impl_wrapper(std::make_unique<LPRefinerImplWrapper>(config)) {}

LabelPropagationRefiner::~LabelPropagationRefiner() = default;

std::string LabelPropagationRefiner::name() const {
  return "Label Propagation";
}

void LabelPropagationRefiner::initialize(const Graph &graph) {
  _impl_wrapper->initialize(graph);
}

bool LabelPropagationRefiner::refine(PartitionedGraph &p_graph, const PartitionContext &p_ctx) {
  return _impl_wrapper->refine(p_graph, p_ctx);
}

void LabelPropagationRefiner::set_communities(std::span<const NodeID> communities) {
  _impl_wrapper->set_communities(communities);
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
    .capabilities = {component::Storage::ANY, component::MinimumWeights::SUPPORTED, true},
    .make = [](RefinerInputs inputs) -> std::unique_ptr<Refiner> {
      return std::make_unique<LabelPropagationRefiner>(inputs.config.lp);
    },
    .print_config = print_config,
};

} // namespace kaminpar::shm
