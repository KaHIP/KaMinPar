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
#include <unordered_set>

#include "kaminpar-shm/kaminpar.h"

namespace kaminpar::shm {

Context create_context_by_preset_name(const std::string &name) {
  if (name == "default") {
    return create_default_context();
  } else if (name == "fast") {
    return create_fast_context();
  } else if (name == "eco" || name == "fm") {
    return create_eco_context();
  } else if (name == "strong" || name == "flow") {
    return create_strong_context();
  } else if (name == "relay-plus") {
    return create_relay_plus_context();
  }

  if (name == "largek") {
    return create_largek_context();
  } else if (name == "largek-fast") {
    return create_largek_fast_context();
  } else if (name == "largek-eco" || name == "largek-fm") {
    return create_largek_eco_context();
  } else if (name == "largek-strong" || name == "largek-flow") {
    return create_largek_strong_context();
  }

  if (name == "terapart") {
    return create_terapart_context();
  } else if (name == "terapart-eco") {
    return create_terapart_eco_context();
  } else if (name == "terapart-largek") {
    return create_terapart_largek_context();
  }

  if (name == "jet") {
    return create_jet_context(1);
  } else if (name == "4xjet") {
    return create_jet_context(4);
  } else if (name == "noref") {
    return create_noref_context();
  }

  if (name == "vcycle") {
    return create_vcycle_context(false);
  } else if (name == "restricted-vcycle") {
    return create_vcycle_context(true);
  }

  if (name == "esa21" || name == "esa21-smallk" || name == "diss" || name == "diss-smallk") {
    return create_esa21_smallk_context();
  } else if (name == "esa21-largek" || name == "diss-largek") {
    return create_esa21_largek_context();
  } else if (name == "esa21-largek-fast" || name == "diss-largek-fast") {
    return create_esa21_largek_fast_context();
  } else if (name == "esa21-strong" || name == "diss-strong") {
    return create_esa21_strong_context();
  }

  if (name == "mtkahypar-kway") {
    return create_mtkahypar_kway_context();
  } else if (name == "linear-time-kway") {
    return create_linear_time_kway_context();
  }

  throw std::runtime_error("invalid preset name");
}

std::unordered_set<std::string> get_preset_names() {
  return {
      "default",
      "fast",
      "eco",
      "strong",
      "relay-plus",
      "largek",
      "terapart",
      "terapart-eco",
      "terapart-largek",
      "largek-fast",
      "largek-eco",
      "largek-strong",
      "jet",
      "4xjet",
      "noref",
      "fm",
      "vcycle",
      "restricted-vcycle",
      "esa21-smallk",
      "esa21-largek",
      "esa21-largek-fast",
      "esa21-strong",
      "mtkahypar-kway",
      "linear-time-kway",
  };
}

Context create_default_context() {
  return {
      .compression =
          {
              .enabled = false,
          },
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
              .relay = {},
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

Context create_relay_plus_context() {
  Context ctx = create_strong_context();
  auto &refinement = ctx.refinement;
  refinement.twoway_flow.construction.border_region_scaling_factor = 4;
  refinement.twoway_flow.max_num_rounds = 2;
  refinement.algorithms.push_back(RefinementAlgorithm::RELAY);
  refinement.relay.polish = true;
  return ctx;
}

Context create_largek_context() {
  Context ctx = create_default_context();

  ctx.initial_partitioning.pool.min_num_repetitions = 4;
  ctx.initial_partitioning.pool.min_num_non_adaptive_repetitions = 2;
  ctx.initial_partitioning.pool.max_num_repetitions = 4;

  return ctx;
}

Context create_largek_fast_context() {
  Context ctx = create_largek_context();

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
  Context ctx = create_largek_context();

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
  Context ctx = create_largek_context();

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
  ctx.compression.enabled = true;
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
  Context ctx = terapartify_context(create_largek_context());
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

  ctx.coarsening.contraction.algorithm = ContractionAlgorithm::BUFFERED;
  ctx.coarsening.clustering.lp.rating_aggregation = LabelPropagationRatingAggregation::LOCAL;

  return ctx;
}

Context create_esa21_largek_context() {
  Context ctx = create_esa21_smallk_context();

  ctx.initial_partitioning.pool.min_num_repetitions = 4;
  ctx.initial_partitioning.pool.min_num_non_adaptive_repetitions = 2;
  ctx.initial_partitioning.pool.max_num_repetitions = 4;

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
