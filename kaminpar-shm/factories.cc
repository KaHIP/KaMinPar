/*******************************************************************************
 * Factory functions to instantiate partitioning composed based on their
 * respective enum constant.
 *
 * @file:   factories.cc
 * @author: Daniel Seemaier
 * @date:   21.09.2021
 ******************************************************************************/
#include "kaminpar-shm/factories.h"

#include <memory>

#include "kaminpar-shm/partitioning/catalog.h"

#include "kaminpar-common/math.h"

// Refinement
#include "kaminpar-shm/refinement/catalog.h"
#include "kaminpar-shm/refinement/multi_refiner.h"

namespace kaminpar::shm::factory {

std::unique_ptr<Partitioner> create_partitioner(const Graph &graph, const Context &ctx) {
  return create_partitioner(graph, ctx, ctx.partitioning.mode);
}

std::unique_ptr<Partitioner>
create_partitioner(const Graph &graph, const Context &ctx, const PartitioningMode mode) {
  SCOPED_HEAP_PROFILER("Create partitioner");
  const auto &scheme = component::lookup(partitioner_components(), mode);
  if (scheme.power_of_two_blocks_only && !math::is_power_of_2(ctx.partition.k)) {
    throw std::invalid_argument(std::string(scheme.name) + " requires k to be a power of two");
  }
  return scheme.create(graph, ctx);
}

namespace {

std::unique_ptr<Refiner> create_refiner(const Context &ctx, const RefinementAlgorithm algorithm) {
  return make_refiner(
      component::lookup(refiner_components(), algorithm),
      {ctx.refinement, ctx.partition, ctx.parallel}
  );
}

} // namespace

std::unique_ptr<Refiner> create_refiner(const Context &ctx) {
  SCOPED_HEAP_PROFILER("Refiner Allocation");

  if (ctx.refinement.algorithms.empty()) {
    return std::make_unique<NoopRefiner>();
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

} // namespace kaminpar::shm::factory
