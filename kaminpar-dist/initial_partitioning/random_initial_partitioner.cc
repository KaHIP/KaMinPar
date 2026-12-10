/*******************************************************************************
 * Initial partitioner that assigns nodes to blocks randomly.
 *
 * @file:   random_initial_partitioner.cc
 * @author: Daniel Seemaier
 * @date:   06.11.2021
 ******************************************************************************/
#include "kaminpar-dist/initial_partitioning/random_initial_partitioner.h"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include "kaminpar-dist/catalog.h"
#include "kaminpar-dist/dkaminpar.h"

#include "kaminpar-shm/datastructures/graph.h"
#include "kaminpar-shm/datastructures/partitioned_graph.h"
#include "kaminpar-shm/kaminpar.h"

#include "kaminpar-common/datastructures/static_array.h"
#include "kaminpar-common/random.h"

namespace kaminpar::dist {

shm::PartitionedGraph RandomInitialPartitioner::initial_partition(
    const shm::Graph &graph, const shm::PartitionContext &p_ctx
) {
  StaticArray<BlockID> partition(graph.n());

  tbb::parallel_for(tbb::blocked_range<NodeID>(0, graph.n()), [&](const auto &r) {
    auto &rand = Random::instance();
    for (NodeID u = r.begin(); u != r.end(); ++u) {
      partition[u] = rand.random_index(0, p_ctx.k);
    }
  });

  return {graph, p_ctx.k, std::move(partition)};
}

constinit const InitialPartitionerComponent random_initial_partitioner_component{
    .id = InitialPartitioningAlgorithm::RANDOM,
    .name = "random",
    .aliases = {},
    .capabilities =
        {.storage = component::Storage::ANY,
         .minimum_weights = component::MinimumWeights::UNSUPPORTED,
         .restricted_communities = false},
    .make = [](const InitialPartitioningContext &) -> std::unique_ptr<InitialPartitioner> {
      return std::make_unique<RandomInitialPartitioner>();
    },
};

} // namespace kaminpar::dist
