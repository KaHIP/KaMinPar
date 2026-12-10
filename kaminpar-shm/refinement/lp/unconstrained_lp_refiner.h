/*******************************************************************************
 * Parallel unconstrained k-way label propagation refiner.
 *
 * @file:   unconstrained_lp_refiner.h
 * @author: Daniel Seemaier
 * @date:   20.05.2026
 ******************************************************************************/
#pragma once

#include <memory>

#include "kaminpar-shm/datastructures/partitioned_graph.h"
#include "kaminpar-shm/refinement/refiner.h"

namespace kaminpar::shm {

class UnconstrainedLabelPropagationRefiner final : public Refiner {
public:
  UnconstrainedLabelPropagationRefiner(
      const LabelPropagationRefinementContext &config, int num_threads
  );

  UnconstrainedLabelPropagationRefiner(const UnconstrainedLabelPropagationRefiner &) = delete;
  UnconstrainedLabelPropagationRefiner &
  operator=(const UnconstrainedLabelPropagationRefiner &) = delete;

  UnconstrainedLabelPropagationRefiner(UnconstrainedLabelPropagationRefiner &&) noexcept;
  UnconstrainedLabelPropagationRefiner &operator=(UnconstrainedLabelPropagationRefiner &&) noexcept;

  ~UnconstrainedLabelPropagationRefiner() override;

  [[nodiscard]] std::string name() const override;

  void initialize(const Graph &graph) override;

  bool refine(PartitionedGraph &p_graph, const PartitionContext &p_ctx) override;

  void set_communities(std::span<const NodeID> communities) override;

private:
  struct Workspace;
  std::unique_ptr<Workspace> _workspace;
  std::span<const NodeID> _communities;
};

} // namespace kaminpar::shm
