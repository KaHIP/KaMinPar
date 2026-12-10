/**
 * @file kaminpar-shm/initial_partitioning/refinement/initial_twoway_flow_refiner.cc
 * @brief Applies two-way flow refinement to the initial bipartition.
 */
#include "kaminpar-shm/initial_partitioning/refinement/initial_twoway_flow_refiner.h"

#include "kaminpar-shm/initial_partitioning/refinement/catalog.h"

namespace kaminpar::shm {

InitialTwowayFlowRefiner::InitialTwowayFlowRefiner(const TwowayFlowRefinementContext &f_ctx)
    : _par_ctx(1),
      _refiner(_par_ctx, f_ctx) {
  KASSERT(f_ctx.run_sequentially);
  KASSERT(!f_ctx.scheduler.parallel);
}

void InitialTwowayFlowRefiner::init(const CSRGraph &graph) {
  _graph = &graph;
}

bool InitialTwowayFlowRefiner::refine(PartitionedGraph &p_graph, const PartitionContext &p_ctx) {
  return _refiner.refine(p_graph, *_graph, p_ctx);
}

constinit const InitialRefinerComponent initial_twoway_flow_component{
    .id = InitialRefinementAlgorithm::TWOWAY_FLOW,
    .name = "twoway-flow",
    .capabilities =
        {.storage = component::Storage::CSR,
         .minimum_weights = component::MinimumWeights::SUPPORTED,
         .restricted_communities = false},
    .create = [](const InitialRefinementContext &config) -> std::unique_ptr<InitialRefiner> {
      return std::make_unique<InitialTwowayFlowRefiner>(config.twoway_flow);
    },
};

} // namespace kaminpar::shm
