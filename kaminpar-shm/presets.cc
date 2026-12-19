/*******************************************************************************
 * Configuration presets for KaMinPar.
 *
 * @file:   presets.cc
 * @author: Daniel Seemaier
 * @date:   13.03.2023
 ******************************************************************************/
#include "kaminpar-shm/presets.h"

#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>

#include "kaminpar-shm/kaminpar.h"

namespace kaminpar::shm {

namespace {

constexpr std::pair<std::string_view, Context (*)()> kPresets[] = {
    {"default", create_default_context},
    {"fast", create_fast_context},
    {"eco", create_eco_context},
    {"fm", create_eco_context},
    {"strong", create_strong_context},
    {"flow", create_strong_context},
    {"largek-fast", create_largek_fast_context},
    {"largek-eco", create_largek_eco_context},
    {"largek-fm", create_largek_eco_context},
    {"largek-strong", create_largek_strong_context},
    {"largek-flow", create_largek_strong_context},
    {"terapart", create_terapart_context},
    {"terapart-eco", create_terapart_eco_context},
    {"terapart-largek", create_terapart_largek_context},
    {"jet", [] { return create_jet_context(1); }},
    {"4xjet", [] { return create_jet_context(4); }},
    {"noref", create_noref_context},
    {"vcycle", [] { return create_vcycle_context(false); }},
    {"restricted-vcycle", [] { return create_vcycle_context(true); }},
    {"esa21", create_esa21_smallk_context},
    {"esa21-smallk", create_esa21_smallk_context},
    {"diss", create_esa21_smallk_context},
    {"diss-smallk", create_esa21_smallk_context},
    {"esa21-largek", create_esa21_largek_context},
    {"diss-largek", create_esa21_largek_context},
    {"esa21-largek-fast", create_esa21_largek_fast_context},
    {"diss-largek-fast", create_esa21_largek_fast_context},
    {"esa21-strong", create_esa21_strong_context},
    {"diss-strong", create_esa21_strong_context},
    {"mtkahypar-kway", create_mtkahypar_kway_context},
    {"linear-time-kway", create_linear_time_kway_context},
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
      .compression = {},
      .node_ordering = NodeOrdering::DEGREE_BUCKETS,
      .edge_ordering = EdgeOrdering::NATURAL,
      .partitioning = {},
      .partition = {},
      .coarsening = {},
      .initial_partitioning = {},
      .refinement =
          {
              // Context -> Refinement
              .algorithms =
                  {
                      RefinementAlgorithm::OVERLOAD_BALANCER,
                      RefinementAlgorithm::LABEL_PROPAGATION,
                      RefinementAlgorithm::UNDERLOAD_BALANCER,
                  },
              .lp = {},
              .kway_fm = {},
              .twoway_flow = {},
              .jet = {},
          },
      .parallel =
          {
              // Context -> Parallel
              .num_threads = 1,
          },
      .debug = {
          .graph_name = "",
          .dump_graph_filename = "n%n_m%m_k%k_seed%seed.metis",
          .dump_partition_filename = "n%n_m%m_k%k_seed%seed.part",

          .dump_toplevel_graph = false,
          .dump_toplevel_partition = false,
          .dump_coarsest_graph = false,
          .dump_coarsest_partition = false,
          .dump_graph_hierarchy = false,
          .dump_partition_hierarchy = false,
      },
  };
}

Context create_fast_context() {
  Context ctx = create_default_context();
  ctx.partitioning.deep_initial_partitioning_load = 0.5;
  ctx.coarsening.clustering.lp.num_iterations = 1;
  ctx.initial_partitioning.pool.min_num_repetitions = 1;
  ctx.initial_partitioning.pool.min_num_non_adaptive_repetitions = 1;
  ctx.initial_partitioning.pool.max_num_repetitions = 1;
  return ctx;
}

Context create_eco_context() {
  Context ctx = create_default_context();

  ctx.refinement.algorithms = {
      RefinementAlgorithm::OVERLOAD_BALANCER,
      RefinementAlgorithm::UNDERLOAD_BALANCER,
      RefinementAlgorithm::UNCONSTRAINED_LABEL_PROPAGATION,
      RefinementAlgorithm::UNCONSTRAINED_FM,
      RefinementAlgorithm::OVERLOAD_BALANCER,
      RefinementAlgorithm::UNDERLOAD_BALANCER,
  };

  ctx.refinement.lp.num_iterations = 5;
  ctx.refinement.lp.unconstrained_min_improvement_factor = 0.001;
  // Select each FM variant's seed default and a cache suited to the graph level.
  ctx.refinement.kway_fm.gain_cache_strategy = GainCacheStrategy::AUTO;
  ctx.refinement.kway_fm.num_seed_nodes = 0;
  ctx.refinement.kway_fm.num_iterations = 10;
  ctx.refinement.kway_fm.unconstrained_num_iterations = 8;
  ctx.refinement.kway_fm.unconstrained_min_improvement = 0.005;
  ctx.refinement.kway_fm.unconstrained_penalty_min = 0.2;
  ctx.refinement.kway_fm.unconstrained_penalty_max = 1.0;
  ctx.refinement.kway_fm.unconstrained_rebalancing_node_inclusion_threshold = 0.7;
  ctx.refinement.kway_fm.unconstrained_upper_bound = 1.05;
  ctx.refinement.kway_fm.minimal_parallelism = 4;

  return ctx;
}

Context create_strong_context() {
  Context ctx = create_default_context();
  // Two-way flow needs CSR on the finest level.
  ctx.compression.enabled = false;

  ctx.refinement.algorithms = {
      RefinementAlgorithm::OVERLOAD_BALANCER,
      RefinementAlgorithm::UNDERLOAD_BALANCER,
      RefinementAlgorithm::UNCONSTRAINED_LABEL_PROPAGATION,
      RefinementAlgorithm::UNCONSTRAINED_FM,
      RefinementAlgorithm::OVERLOAD_BALANCER,
      RefinementAlgorithm::UNDERLOAD_BALANCER,
      RefinementAlgorithm::TWOWAY_FLOW,
      RefinementAlgorithm::OVERLOAD_BALANCER,
      RefinementAlgorithm::UNDERLOAD_BALANCER,
  };
  ctx.coarsening.algorithm = CoarseningAlgorithm::OVERLAY_CLUSTERING;

  return ctx;
}

namespace {

void use_four_round_pool(Context &ctx) {
  ctx.initial_partitioning.pool.min_num_repetitions = 4;
  ctx.initial_partitioning.pool.min_num_non_adaptive_repetitions = 2;
  ctx.initial_partitioning.pool.max_num_repetitions = 4;
}

} // namespace

Context create_largek_fast_context() {
  Context ctx = create_default_context();

  ctx.initial_partitioning.pool.min_num_repetitions = 2;
  ctx.initial_partitioning.pool.min_num_non_adaptive_repetitions = 1;
  ctx.initial_partitioning.pool.max_num_repetitions = 2;
  ctx.initial_partitioning.pool.enable_bfs_bipartitioner = true;
  ctx.initial_partitioning.pool.enable_ggg_bipartitioner = false;
  ctx.initial_partitioning.pool.enable_random_bipartitioner = true;

  ctx.initial_partitioning.pool.refinement.algorithms = {InitialRefinementAlgorithm::NOOP};
  ctx.initial_partitioning.pool.refinement.fm.num_iterations = 1;

  ctx.initial_partitioning.refine_pool_partition = true;

  return ctx;
}

Context create_largek_eco_context() {
  Context ctx = create_default_context();
  use_four_round_pool(ctx);

  ctx.refinement.algorithms = {
      RefinementAlgorithm::OVERLOAD_BALANCER,
      RefinementAlgorithm::UNDERLOAD_BALANCER,
      RefinementAlgorithm::LABEL_PROPAGATION,
      RefinementAlgorithm::KWAY_FM,
      RefinementAlgorithm::OVERLOAD_BALANCER,
      RefinementAlgorithm::UNDERLOAD_BALANCER,
  };

  ctx.refinement.kway_fm.gain_cache_strategy = GainCacheStrategy::COMPACT_HASHING_LARGE_K;

  return ctx;
}

Context create_largek_strong_context() {
  Context ctx = create_default_context();
  // Two-way flow needs CSR on the finest level.
  ctx.compression.enabled = false;
  use_four_round_pool(ctx);

  ctx.refinement.algorithms = {
      RefinementAlgorithm::OVERLOAD_BALANCER,
      RefinementAlgorithm::UNDERLOAD_BALANCER,
      RefinementAlgorithm::LABEL_PROPAGATION,
      RefinementAlgorithm::KWAY_FM,
      RefinementAlgorithm::OVERLOAD_BALANCER,
      RefinementAlgorithm::UNDERLOAD_BALANCER,
      RefinementAlgorithm::TWOWAY_FLOW,
      RefinementAlgorithm::OVERLOAD_BALANCER,
      RefinementAlgorithm::UNDERLOAD_BALANCER,
  };

  ctx.refinement.kway_fm.gain_cache_strategy = GainCacheStrategy::COMPACT_HASHING_LARGE_K;

  return ctx;
}

Context create_jet_context(const int rounds) {
  Context ctx = create_default_context();
  ctx.refinement.algorithms = {
      RefinementAlgorithm::OVERLOAD_BALANCER,
      RefinementAlgorithm::UNDERLOAD_BALANCER,
      RefinementAlgorithm::JET,
  };

  if (rounds > 1) {
    ctx.refinement.jet.num_rounds_on_coarse_level = rounds;
    ctx.refinement.jet.num_rounds_on_fine_level = rounds;
    ctx.refinement.jet.initial_gain_temp_on_coarse_level = 0.75;
    ctx.refinement.jet.initial_gain_temp_on_fine_level = 0.75;
    ctx.refinement.jet.final_gain_temp_on_coarse_level = 0.25;
    ctx.refinement.jet.final_gain_temp_on_fine_level = 0.25;
  }

  return ctx;
}

Context create_noref_context() {
  Context ctx = create_default_context();
  ctx.refinement.algorithms = {};
  return ctx;
}

namespace {

inline Context terapartify_context(Context ctx) {
  ctx.partitioning.deep_initial_partitioning_mode = DeepInitialPartitioningMode::SEQUENTIAL;
  return ctx;
}

} // namespace

Context create_terapart_context() {
  return terapartify_context(create_default_context());
}

Context create_terapart_eco_context() {
  return terapartify_context(create_eco_context());
}

Context create_terapart_largek_context() {
  Context ctx = create_terapart_context();
  use_four_round_pool(ctx);
  ctx.coarsening.clustering.forced_kc_level = true;
  return ctx;
}

Context create_vcycle_context(const bool restrict_refinement) {
  Context ctx = create_default_context();
  ctx.partitioning.mode = PartitioningMode::VCYCLE;

  ctx.partitioning.restrict_vcycle_refinement = restrict_refinement;

  return ctx;
}

Context create_esa21_smallk_context() {
  Context ctx = create_default_context();

  ctx.initial_partitioning.pool.min_num_repetitions = 10;
  ctx.initial_partitioning.pool.min_num_non_adaptive_repetitions = 5;
  ctx.initial_partitioning.pool.max_num_repetitions = 50;

  ctx.coarsening.contraction.algorithm = ContractionAlgorithm::BUFFERED;
  ctx.coarsening.clustering.lp.rating_aggregation = LabelPropagationRatingAggregation::LOCAL;

  return ctx;
}

Context create_esa21_largek_context() {
  Context ctx = create_esa21_smallk_context();
  use_four_round_pool(ctx);
  return ctx;
}

Context create_esa21_largek_fast_context() {
  Context ctx = create_esa21_largek_context();

  ctx.initial_partitioning.pool.min_num_repetitions = 2;
  ctx.initial_partitioning.pool.min_num_non_adaptive_repetitions = 1;
  ctx.initial_partitioning.pool.max_num_repetitions = 2;
  ctx.initial_partitioning.pool.enable_bfs_bipartitioner = true;
  ctx.initial_partitioning.pool.enable_ggg_bipartitioner = false;
  ctx.initial_partitioning.pool.enable_random_bipartitioner = true;

  ctx.initial_partitioning.pool.refinement.algorithms = {InitialRefinementAlgorithm::NOOP};
  ctx.initial_partitioning.pool.refinement.fm.num_iterations = 1;

  ctx.initial_partitioning.refine_pool_partition = true;

  return ctx;
}

Context create_esa21_strong_context() {
  Context ctx = create_esa21_smallk_context();

  ctx.refinement.algorithms = {
      RefinementAlgorithm::OVERLOAD_BALANCER,
      RefinementAlgorithm::LABEL_PROPAGATION,
      RefinementAlgorithm::KWAY_FM,
      RefinementAlgorithm::OVERLOAD_BALANCER,
  };

  return ctx;
}

// Configures the coarsening phase similar to Mt-KaHyPar, plus configures direct k-way initial
// partitioning instead of deep MGP.
Context create_mtkahypar_kway_context() {
  Context ctx = create_default_context();
  ctx.coarsening.clustering.lp.num_iterations = 1;
  ctx.coarsening.clustering.cluster_weight_limit = ClusterWeightLimit::BLOCK_WEIGHT;
  ctx.coarsening.clustering.cluster_weight_multiplier = 1.0 / 160.0;
  ctx.coarsening.clustering.shrink_factor = 2.5;
  ctx.coarsening.contraction_limit = 160;
  ctx.coarsening.clustering.lp.two_hop_strategy = TwoHopStrategy::CLUSTER;
  ctx.partitioning.mode = PartitioningMode::KWAY;
  return ctx;
}

// Based on Mt-KaHyPar coarsening, uses edge sparsification for worst-case linear-time running time.
Context create_linear_time_kway_context() {
  Context ctx = create_mtkahypar_kway_context();
  ctx.coarsening.algorithm = CoarseningAlgorithm::SPARSIFICATION_CLUSTERING;
  return ctx;
}

} // namespace kaminpar::shm
