/*******************************************************************************
 * Distributed label propagation refiner.
 *
 * @file:   lp_refiner.h
 * @author: Daniel Seemaier
 * @date:   30.09.2021
 ******************************************************************************/
#pragma once

#include <memory>
#include <variant>

#include "kaminpar-dist/datastructures/distributed_partitioned_graph.h"
#include "kaminpar-dist/dkaminpar.h"
#include "kaminpar-dist/refinement/refiner.h"

namespace kaminpar::dist {

class LPRefinerFactory final : public GlobalRefinerFactory {
public:
  LPRefinerFactory(
      const LabelPropagationRefinementContext &config, const ParallelContext &parallel
  );

  LPRefinerFactory(const LPRefinerFactory &) = delete;
  LPRefinerFactory &operator=(const LPRefinerFactory &) = delete;

  LPRefinerFactory(LPRefinerFactory &&) noexcept = default;
  LPRefinerFactory &operator=(LPRefinerFactory &&) = delete;

  std::unique_ptr<GlobalRefiner>
  create(DistributedPartitionedGraph &p_graph, const PartitionContext &p_ctx) final;

private:
  const LabelPropagationRefinementContext &_config;
  const ParallelContext &_parallel;
};

class LPRefiner final : public GlobalRefiner {
public:
  LPRefiner(
      const LabelPropagationRefinementContext &config,
      const ParallelContext &parallel,
      DistributedPartitionedGraph &p_graph,
      const PartitionContext &p_ctx
  );

  LPRefiner(const LPRefiner &) = delete;
  LPRefiner &operator=(const LPRefiner &) = delete;

  LPRefiner(LPRefiner &&) noexcept;
  LPRefiner &operator=(LPRefiner &&) = delete;

  ~LPRefiner() override;

  void initialize() final;
  bool refine() final;

private:
  template <typename Graph> class Kernel;
  using Kernels = std::variant<
      std::unique_ptr<Kernel<DistributedCSRGraph>>,
      std::unique_ptr<Kernel<DistributedCompressedGraph>>>;

  const LabelPropagationRefinementContext &_config;
  const ParallelContext &_parallel;
  DistributedPartitionedGraph &_p_graph;
  Kernels _kernel;
};

} // namespace kaminpar::dist
