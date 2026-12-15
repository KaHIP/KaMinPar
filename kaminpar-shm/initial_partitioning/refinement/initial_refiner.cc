/*******************************************************************************
 * Interface for initial refinement algorithms.
 *
 * @file:   initial_refiner.cc
 * @author: Daniel Seemaier
 * @date:   21.09.2021
 ******************************************************************************/
#include "kaminpar-shm/initial_partitioning/refinement/initial_refiner.h"

#include <utility>

namespace kaminpar::shm {

InitialMultiRefiner::InitialMultiRefiner(
    std::unordered_map<InitialRefinementAlgorithm, std::unique_ptr<InitialRefiner>> refiners,
    std::vector<InitialRefinementAlgorithm> order
)
    : _refiners(std::move(refiners)),
      _order(std::move(order)) {}

void InitialMultiRefiner::init(const CSRGraph &graph) {
  _graph = &graph;
}

bool InitialMultiRefiner::refine(PartitionedGraph &p_graph, const PartitionContext &p_ctx) {
  bool found_improvement = false;

  for (InitialRefinementAlgorithm algorithm : _order) {
    InitialRefiner &refiner = *_refiners[algorithm];
    refiner.init(*_graph);

    const bool current_refiner_found_improvement = refiner.refine(p_graph, p_ctx);
    found_improvement |= current_refiner_found_improvement;
  }

  return found_improvement;
}

} // namespace kaminpar::shm
