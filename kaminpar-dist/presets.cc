/*******************************************************************************
 * Configuration presets.
 *
 * @file:   presets.cc
 * @author: Daniel Seemaier
 * @date:   15.10.2022
 ******************************************************************************/
#include "kaminpar-dist/presets.h"

#include <stdexcept>

#include "kaminpar-dist/dkaminpar.h"

#include "kaminpar-shm/presets.h"

namespace kaminpar::dist {

Context create_context_by_preset_name(const std::string &name) {
  if (name == "default" || name == "fast") {
    return create_default_context();
  } else if (name == "largek") {
    return create_largek_context();
  } else if (name == "strong") {
    return create_strong_context();
  } else if (name == "xterapart") {
    return create_xterapart_context();
  } else if (name == "europar23-fast") {
    return create_europar23_fast_context();
  } else if (name == "europar23-strong") {
    return create_europar23_strong_context();
  }

  throw std::runtime_error("invalid preset name");
}

std::unordered_set<std::string> get_preset_names() {
  return {
      "default",
      "largek",
      "strong",
      "xterapart",
      "europar23-fast",
      "europar23-strong",
  };
}

Context create_default_context() {
  return {
      .rearrange_by = GraphOrdering::DEGREE_BUCKETS,
      .partitioning = {},
      .partition = {},
      .parallel =
          {
              .num_threads = 1,
              .num_mpis = 1,
          },
      .compression =
          {
              .enabled = false,
          },
      .coarsening = {},
      .initial_partitioning = {},
      .refinement =
          {
              .algorithms =
                  {RefinementAlgorithm::HYBRID_NODE_BALANCER,
                   RefinementAlgorithm::BATCHED_LP_REFINER,
                   RefinementAlgorithm::HYBRID_NODE_BALANCER},
              .refine_coarsest_level = false,
          },
      .debug = {
          .graph_filename = "<NA>",
          .save_coarsest_graph = false,
          .save_coarsest_partition = false,
          .print_compression_details = false,
      }
  };
}

Context create_strong_context() {
  Context ctx = create_default_context();
  ctx.refinement.jet.dynamic_negative_gain_factor = true;
  ctx.refinement.jet.num_coarse_rounds = 4;
  ctx.refinement.jet.num_fine_rounds = 4;
  ctx.refinement.algorithms = {
      RefinementAlgorithm::HYBRID_NODE_BALANCER, RefinementAlgorithm::JET_REFINER
  };
  return ctx;
}

Context create_europar23_fast_context() {
  Context ctx = create_default_context();
  ctx.partitioning.initial_k = 128;
  ctx.partitioning.extension_k = 128;
  return ctx;
}

Context create_europar23_strong_context() {
  Context ctx = create_europar23_fast_context();
  ctx.coarsening.global_lp.num_iterations = 5;
  return ctx;
}

Context create_largek_context() {
  Context ctx = create_default_context();
  ctx.refinement.node_balancer.enable_parallel_balancing = false;
  return ctx;
}

Context create_xterapart_context() {
  Context ctx = create_default_context();
  ctx.compression.enabled = true;
  return ctx;
}

} // namespace kaminpar::dist
