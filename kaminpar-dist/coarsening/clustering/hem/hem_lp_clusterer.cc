/*******************************************************************************
 * Clustering via heavy edge matching with label propagation fallback.
 *
 * @file:   hem_lp_clusterer.cc
 * @author: Daniel Seemaier
 * @date:   19.12.2022
 ******************************************************************************/
#include "kaminpar-dist/coarsening/clustering/hem/hem_lp_clusterer.h"

#include <functional>
#include <memory>

#include <tbb/enumerable_thread_specific.h>

#include "kaminpar-mpi/wrapper.h"

#include "kaminpar-dist/catalog.h"
#include "kaminpar-dist/component_selection.h"

namespace kaminpar::dist {

HEMLPClusterer::HEMLPClusterer(SelectedClusterer hem, SelectedClusterer lp)
    : _lp(std::move(lp)),
      _hem(std::move(hem)) {}

void HEMLPClusterer::set_max_cluster_weight(const GlobalNodeWeight weight) {
  _lp.worker->set_max_cluster_weight(weight);
  _hem.worker->set_max_cluster_weight(weight);
}

void HEMLPClusterer::cluster(StaticArray<GlobalNodeID> &clustering, const DistributedGraph &graph) {
  if (_fallback) {
    _lp.bind({.storage = graph.storage()}).cluster(clustering, graph);
    return;
  }

  _hem.bind({.storage = graph.storage()}).cluster(clustering, graph);
  // Switch to label propagation if matching shrinks the graph by less than 10%.
  const GlobalNodeID new_size = compute_size_after_matching_contraction(clustering, graph);
  if (1.0 * new_size / graph.global_n() > 0.9) {
    _fallback = true;
    _lp.bind({.storage = graph.storage()}).cluster(clustering, graph);
  }
}

GlobalNodeID HEMLPClusterer::compute_size_after_matching_contraction(
    const StaticArray<GlobalNodeID> &clustering, const DistributedGraph &graph
) {
  tbb::enumerable_thread_specific<NodeID> num_matched_edges_ets;
  graph.reified([&](const auto &concrete_graph) {
    concrete_graph.pfor_nodes([&](const NodeID u) {
      if (clustering[u] != concrete_graph.local_to_global_node(u)) {
        ++num_matched_edges_ets.local();
      }
    });
  });

  const NodeID num_matched_edges = num_matched_edges_ets.combine(std::plus{});
  const GlobalNodeID num_matched_edges_globally =
      mpi::allreduce<GlobalNodeID>(num_matched_edges, MPI_SUM, graph.communicator());
  return graph.global_n() - num_matched_edges_globally;
}

constinit const ClusteringComponent global_hem_lp_clusterer_component{
    .id = ClusteringAlgorithm::GLOBAL_HEM_LP,
    .name = "global-hem-lp",
    .aliases = {"hem-lp"},
    .description = "Run heavy edge matching followed by label propagation.",
    .capabilities =
        {.storage = component::Storage::ANY,
         .minimum_weights = component::MinimumWeights::UNSUPPORTED,
         .restricted_communities = false},
    .make = [](const CoarseningContext &config,
               const ParallelContext &parallel) -> std::unique_ptr<Clusterer> {
      return std::make_unique<HEMLPClusterer>(
          selection::create_clusterer(config, parallel, ClusteringAlgorithm::GLOBAL_HEM),
          selection::create_clusterer(config, parallel, ClusteringAlgorithm::GLOBAL_LP)
      );
    },
};

} // namespace kaminpar::dist
