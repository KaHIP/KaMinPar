/*******************************************************************************
 * Provides common functionality for coarseners optimized for cluster
 * contraction.
 *
 * @file:   abstract_cluster_coarsener.h
 * @author: Daniel Seemaier
 * @date:   03.04.2025
 ******************************************************************************/
#pragma once

#include <span>
#include <vector>

#include "kaminpar-shm/coarsening/catalog.h"
#include "kaminpar-shm/coarsening/clusterer.h"
#include "kaminpar-shm/coarsening/coarsener.h"
#include "kaminpar-shm/coarsening/contraction/cluster_contraction.h"
#include "kaminpar-shm/component_selection.h"
#include "kaminpar-shm/graph/partitioned_graph.h"
#include "kaminpar-shm/kaminpar.h"

#include "kaminpar-common/datastructures/static_array.h"

namespace kaminpar::shm {

template <typename CoarsenerType>
inline constexpr CoarseningComponent::Factory cluster_coarsener_factory =
    [](const CoarseningContext &config,
       const PartitionContext &partition,
       const int threads) -> std::unique_ptr<Coarsener> {
  return std::make_unique<CoarsenerType>(
      config, partition, threads, selection::create_clusterer(config.clustering)
  );
};

class AbstractClusterCoarsener : public Coarsener {
public:
  AbstractClusterCoarsener(
      const CoarseningContext &config,
      const PartitionContext &p_ctx,
      int num_threads,
      SelectedClusterer clusterer
  );

  void initialize_impl(const Graph *graph) override;

  [[nodiscard]] const Graph &current() const override;

  [[nodiscard]] std::size_t level() const override;

  PartitionedGraph uncoarsen(PartitionedGraph &&p_graph) override;

  void use_communities_impl(std::span<const NodeID> communities) override;

  [[nodiscard]] std::span<const NodeID> current_communities() const override;

  void release_allocated_memory() override;

protected:
  void compute_clustering_for_current_graph(StaticArray<NodeID> &clustering);

  void contract_current_graph_and_push(StaticArray<NodeID> &clustering);

  void push_level(std::unique_ptr<CoarseGraph> graph);

  [[nodiscard]] bool has_not_converged(NodeID prev_n) const;

  std::unique_ptr<CoarseGraph> pop_hierarchy(PartitionedGraph &&p_graph);

  [[nodiscard]] bool keep_allocated_memory() const;

  int _num_threads;
  const CoarseningContext &_c_ctx;
  const PartitionContext &_p_ctx;

  const Graph *_input_graph;
  std::vector<std::unique_ptr<CoarseGraph>> _hierarchy;

  std::span<const NodeID> _input_communities;
  std::vector<StaticArray<NodeID>> _communities_hierarchy;

  SelectedClusterer _clustering_algorithm;

  contraction::MemoryContext _contraction_m_ctx{};
};

} // namespace kaminpar::shm
