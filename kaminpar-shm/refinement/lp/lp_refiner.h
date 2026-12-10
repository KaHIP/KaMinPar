/*******************************************************************************
 * Parallel k-way label propagation refiner.
 *
 * @file:   lp_refiner.h
 * @author: Daniel Seemaier
 * @date:   30.09.2021
 ******************************************************************************/
#pragma once

#include <memory>

#include "kaminpar-shm/datastructures/partitioned_graph.h"
#include "kaminpar-shm/refinement/refiner.h"

namespace kaminpar::shm {

class LabelPropagationRefiner final : public Refiner {
public:
  explicit LabelPropagationRefiner(const LabelPropagationRefinementContext &config);

  LabelPropagationRefiner(const LabelPropagationRefiner &) = delete;
  LabelPropagationRefiner &operator=(const LabelPropagationRefiner &) = delete;

  LabelPropagationRefiner(LabelPropagationRefiner &&) noexcept;
  LabelPropagationRefiner &operator=(LabelPropagationRefiner &&) noexcept;

  ~LabelPropagationRefiner() override;

  [[nodiscard]] std::string name() const override;

  void initialize(const Graph &graph) override;

  bool refine(PartitionedGraph &p_graph, const PartitionContext &p_ctx) override;

  void set_communities(std::span<const NodeID> communities) override;

private:
  std::unique_ptr<class LPRefinementWorkspace> _workspace;
  std::span<const NodeID> _communities;
};

} // namespace kaminpar::shm
