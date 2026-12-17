/*******************************************************************************
 * Configuration presets.
 *
 * @file:   presets.cc
 * @author: Daniel Seemaier
 * @date:   15.10.2022
 ******************************************************************************/
#include "kaminpar-dist/presets.h"

#include <stdexcept>
#include <string_view>
#include <utility>

#include "kaminpar-dist/dkaminpar.h"

#include "kaminpar-shm/presets.h"

namespace kaminpar::dist {

namespace {

constexpr std::pair<std::string_view, Context (*)()> kPresets[] = {
    {"default", create_default_context},
    {"fast", create_default_context},
    {"largek", create_largek_context},
    {"strong", create_strong_context},
    {"xterapart", create_xterapart_context},
    {"europar23-fast", create_europar23_fast_context},
    {"europar23-strong", create_europar23_strong_context},
};

} // namespace

Context create_context_by_preset_name(const std::string &name) {
  for (const auto &[preset, create] : kPresets) {
    if (preset == name) {
      return create();
    }
  }
  throw std::runtime_error("invalid preset name");
}

std::unordered_set<std::string> get_preset_names() {
  std::unordered_set<std::string> names;
  for (const auto &preset : kPresets) {
    names.emplace(preset.first);
  }
  return names;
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
