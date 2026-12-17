/*******************************************************************************
 * Command line arguments for the shared-memory partitioner.
 *
 * @file:   kaminpar_arguments.cc
 * @author: Daniel Seemaier
 * @date:   14.10.2022
 ******************************************************************************/
#include "kaminpar-cli/kaminpar_arguments.h"

#include "kaminpar-cli/CLI11.h"
#include "kaminpar-cli/component_help.h"

#include "kaminpar-shm/coarsening/catalog.h"
#include "kaminpar-shm/context.h"
#include "kaminpar-shm/initial_partitioning/bipartitioning/catalog.h"
#include "kaminpar-shm/kaminpar.h"
#include "kaminpar-shm/refinement/catalog.h"

#include "kaminpar-common/strutils.h"

namespace kaminpar::shm {

std::string dump_config(Context &ctx) {
  CLI::App dump;
  create_all_options(&dump, ctx);
  // CLI11 omits empty optional lists from the TOML defaults. Record an explicit
  // empty pipeline so that loading the dump overrides the default refiners.
  if (ctx.refinement.algorithms.empty()) {
    return "r-algorithms=[]\n" + dump.config_to_str(true, true);
  }
  return dump.config_to_str(true, true);
}

void create_all_options(CLI::App *app, Context &ctx) {
  create_graph_compression_options(app, ctx);
  create_partitioning_options(app, ctx);
  create_debug_options(app, ctx);
  create_coarsening_options(app, ctx);
  create_initial_partitioning_options(app, ctx);
  create_refinement_options(app, ctx);
}

CLI::Option_group *create_graph_compression_options(CLI::App *app, Context &ctx) {
  auto *compression = app->add_option_group("Graph Compression");

  compression->add_flag("-c,--compress", ctx.compression.enabled, "Enable graph compression.")
      ->capture_default_str();

  return compression;
}

CLI::Option_group *create_partitioning_options(CLI::App *app, Context &ctx) {
  auto *partitioning = app->add_option_group("Partitioning");

  // Partitioning options
  partitioning->add_option("-m,--p-mode", ctx.partitioning.mode)
      ->transform(CLI::CheckedTransformer(get_partitioning_modes()))
      ->description("Multilevel partitioning scheme.")
      ->capture_default_str();

  partitioning
      ->add_option(
          "--p-deep-initial-partitioning-mode", ctx.partitioning.deep_initial_partitioning_mode
      )
      ->transform(CLI::CheckedTransformer(get_deep_initial_partitioning_modes()).description(""))
      ->description(
          R"(Chooses the initial partitioning mode:
  - sequential:     Do not diversify initial partitioning by replicating coarse graphs.
  - async-parallel: Replicate coarse graphs and partition the branches independently.
  - communities:    Initialize from the previous partition in a V-cycle.)"
      )
      ->capture_default_str();
  partitioning
      ->add_option(
          "--p-deep-initial-partitioning-load",
          ctx.partitioning.deep_initial_partitioning_load,
          "Controls the fraction of cores that should be assumed during the coarse graph "
          "replication "
          "phase of deep MGP: a value of '1' means that there will be <number of PEs> replications "
          "of "
          "the coarsest graph."
      )
      ->capture_default_str();
  partitioning
      ->add_flag(
          "--p-deep-refine-after-extending",
          ctx.partitioning.refine_after_extending_partition,
          "If set, additional k-way refinement will be performed between subdividing partition "
          "blocks and uncontracting the coarse graph. Might improve partition quality slightly but "
          "costs additional running time."
      )
      ->default_str(ctx.partitioning.refine_after_extending_partition ? "true" : "false");

  partitioning
      ->add_flag(
          "--p-rb-kway-toplevel-refinement",
          ctx.partitioning.rb_enable_kway_toplevel_refinement,
          "If set, performs additional k-way refinement on the toplevel (when using the recursive "
          "bipartitioning scheme)."
      )
      ->default_str(ctx.partitioning.rb_enable_kway_toplevel_refinement ? "true" : "false");

  partitioning
      ->add_option(
          "--p-kway-initial-partitioning-mode", ctx.partitioning.kway_initial_partitioning_mode
      )
      ->transform(CLI::CheckedTransformer(get_kway_initial_partitioning_modes()).description(""))
      ->description(R"(Chooses the initial partitioning mode when using k-way partitioning:
  - sequential
  - parallel
  - legacy)")
      ->capture_default_str();

  partitioning
      ->add_option(
          "--p-vcycles",
          ctx.partitioning.vcycles,
          "Configures v-cycles: this option expects a vector <k0 <= k1 <= ... <= k> of "
          "non-decresing integers smaller or equal to k. For each integer ki, one v-cycle will be "
          "performed with k set to ki. For instance, if the sequence is 2, 4, 16, 16, the graph "
          "will first be partitioned into 2 blocks, then 4, then 16, then 16 (standard v-cycle). "
          "See also --p-vcycle-* for further options."
      )
      ->expected(0, -1)
      ->capture_default_str();
  partitioning
      ->add_flag(
          "--p-vcycle-restrict-refinement",
          ctx.partitioning.restrict_vcycle_refinement,
          "If set, nodes may not be moved outside their current block in further v-cycles. For "
          "instance, when using this option in combination with `--p-vcycles=2 8`, the graph will "
          "first be partitioned into 2 blocks; afterwards (in the next v-cycle), each block will "
          "be further partitioned into 4 more blocks (for a total of 8 blocks). In this step, "
          "nodes may not be moved into the other block of the original bipartition. Refiners that "
          "do not support this restriction are skipped while it is active."
      )
      ->default_str(ctx.partitioning.restrict_vcycle_refinement ? "true" : "false");

  create_partitioning_rearrangement_options(app, ctx);

  return partitioning;
}

CLI::Option_group *create_partitioning_rearrangement_options(CLI::App *app, Context &ctx) {
  auto *rearrangement = app->add_option_group("Partitioning -> Rearrangement");

  rearrangement->add_option("--node-order", ctx.node_ordering)
      ->transform(CLI::CheckedTransformer(get_node_orderings()).description(""))
      ->description(R"(Criteria by which the nodes of the graph are sorted and rearranged:
  - natural:              Keep the node order of the graph (do not rearrange).
  - deg-buckets:          Sort the nodes by degree bucket and rearrange accordingly.
  - external-deg-buckets: Sort the nodes by degree bucket and rearrange accordingly during IO (slower IO, but reduces RAM usage).
  - implicit-deg-buckets: Nodes of the input graph are already stored in degree bucket order.)")
      ->capture_default_str();
  rearrangement->add_option("--edge-order", ctx.edge_ordering)
      ->transform(CLI::CheckedTransformer(get_edge_orderings()).description(""))
      ->description(
          R"(Criteria by which the edges of the graph are sorted and rearranged (for debugging purposes):
  - natural:     Keep the edge order of the graph (do not rearrange).
  - compression: Sort the edges of each neighbourhood with the ordering of the corresponding compressed graph.)"
      )
      ->capture_default_str();

  return rearrangement;
}

CLI::Option_group *create_coarsening_options(CLI::App *app, Context &ctx) {
  auto *coarsening = app->add_option_group("Coarsening");

  // Coarsening options:
  coarsening->add_option("--c-algorithm", ctx.coarsening.algorithm)
      ->transform(CLI::CheckedTransformer(get_coarsening_algorithms()).description(""))
      ->description(
          R"(Chooses the coarsening algorithm:
  - noop:                      Disable coarsening (for debugging purposes).
  - clustering:                Perform coarsening via cluster contraction.
  - overlay-clustering:        Perform coarsening via contracting an ensemble of clusterings (also see --c-overlay-* options).
  - sparsification-clustering: Perform coarsening via cluster contraction with additional edge sparsification (also see --c-sparsification-* options).
For all *-clustering algorithms, also see the --c-clustering-* options.)"
      )
      ->capture_default_str();

  coarsening
      ->add_option(
          "--c-contraction-limit",
          ctx.coarsening.contraction_limit,
          "Upper limit for the number of nodes per block in the coarsest graph."
      )
      ->capture_default_str();

  coarsening
      ->add_option(
          "--c-convergence-threshold",
          ctx.coarsening.convergence_threshold,
          "Coarsening converges once the size of the graph shrinks by less than this factor."
      )
      ->capture_default_str();

  // Clustering options:
  coarsening
      ->add_option(
          "--c-shrink-factor",
          ctx.coarsening.clustering.shrink_factor,
          "Upper limit on how fast the graph can shrink."
      )
      ->capture_default_str();

  coarsening->add_option("--c-clustering-algorithm", ctx.coarsening.clustering.algorithm)
      ->transform(CLI::CheckedTransformer(get_clustering_algorithms()).description(""))
      ->description(R"(Chooses the clustering algorithm:
  - noop: Disable coarsening (for debugging purposes).
  - lp:   Size-constrained label propagation (also see --c-lp-* options).
  - hem:  Heavy edge matching with two-hop matching.)")
      ->capture_default_str();

  coarsening->add_option("--c-cluster-weight-limit", ctx.coarsening.clustering.cluster_weight_limit)
      ->transform(CLI::CheckedTransformer(get_cluster_weight_limits()).description(""))
      ->description(
          R"(Chooses the formula used to compute the maximum cluster weight:
  - epsilon-block-weight: Cmax = eps * c(V) * min{n' / C, k}, where n' is the number of nodes in the current (coarse) graph.
  - static-block-weight:  Cmax = c(V) / k.
  - one:                  Cmax = 1.
  - zero:                 Cmax = 0 (disable coarsening).
Also see --c-cluster-weight-multiplier.)"
      )
      ->capture_default_str();
  coarsening
      ->add_option(
          "--c-cluster-weight-multiplier",
          ctx.coarsening.clustering.cluster_weight_multiplier,
          "Multiplicator of the maximum cluster weight base value."
      )
      ->capture_default_str();

  coarsening
      ->add_option(
          "--c-max-memory-free-coarsening-level",
          ctx.coarsening.clustering.max_mem_free_coarsening_level,
          "Maximum coarsening level for which the corresponding memory should be released "
          "afterwards."
      )
      ->capture_default_str();

  coarsening
      ->add_flag(
          "--c-forced-kc-level",
          ctx.coarsening.clustering.forced_kc_level,
          "Forces a coarsening level with roughly kC nodes."
      )
      ->capture_default_str();
  coarsening
      ->add_flag(
          "--c-forced-pc-level",
          ctx.coarsening.clustering.forced_pc_level,
          "Forces a coarsening level with roughly pC nodes."
      )
      ->capture_default_str();

  coarsening
      ->add_option(
          "--c-overlay-levels",
          ctx.coarsening.overlay_clustering.num_levels,
          "Use 2^<arg> clusterings in the ensemble."
      )
      ->capture_default_str();
  coarsening
      ->add_option(
          "--c-overlay-max-level",
          ctx.coarsening.overlay_clustering.max_level,
          "Only use cluster ensembles on the first <arg> coarsening levels."
      )
      ->capture_default_str();
  coarsening->add_option("--c-sparsification", ctx.coarsening.sparsification_clustering.algorithm)
      ->transform(CLI::CheckedTransformer(get_sparsification_algorithms()).description(""))
      ->description(
          "Edge sampling for sparsification-clustering. Choose weight-threshold or "
          "weighted-uniform-random (wur)."
      )
      ->capture_default_str();
  coarsening
      ->add_option(
          "--c-sparsification-density-factor",
          ctx.coarsening.sparsification_clustering.density_target_factor
      )
      ->description(
          "By which factor the density should at least be reduced from one level to the next: new "
          "density <= factor * old density. The default is infinity."
      )
      ->capture_default_str();
  coarsening
      ->add_option(
          "--c-sparsification-edge-factor",
          ctx.coarsening.sparsification_clustering.edge_target_factor
      )
      ->description(
          "By which factor the number of edges should at least be reduced from one level to the "
          "next: new number of edges <= factor * old number of edges The default is infinity."
      )
      ->capture_default_str();
  coarsening
      ->add_option(
          "--c-sparsification-laziness-factor",
          ctx.coarsening.sparsification_clustering.laziness_factor
      )
      ->description(
          "Only sparsify if the number of edges times the laziness factor are less than the "
          "target. Thus greater laziness leads to less sparsification. The default is 1."
      )
      ->capture_default_str();
  create_lp_coarsening_options(app, ctx);
  create_contraction_coarsening_options(app, ctx);

  return coarsening;
}

CLI::Option_group *create_lp_coarsening_options(CLI::App *app, Context &ctx) {
  auto *lp = app->add_option_group("Coarsening -> Label Propagation");

  lp->add_option(
        "--c-lp-num-iterations",
        ctx.coarsening.clustering.lp.num_iterations,
        "Number of label propagation iterations."
  )
      ->capture_default_str();

  lp->add_option("--c-lp-iteration-order", ctx.coarsening.clustering.lp.iteration_order)
      ->transform(CLI::CheckedTransformer(get_lp_iteration_orders()).description(""))
      ->description(
          R"(Chooses the label propagation iteration order:
  - chunk-shuffled: Visit nodes in randomized chunk order.
  - in-order:       Visit nodes in natural order.
  )"
      )
      ->capture_default_str();
  lp->add_option("--c-lp-rating-aggregation", ctx.coarsening.clustering.lp.rating_aggregation)
      ->transform(CLI::CheckedTransformer(get_lp_rating_aggregations()).description(""))
      ->description(
          R"(Chooses how label propagation aggregates neighborhood ratings:
  - local:             Aggregate the complete neighborhood in worker-local storage.
  - deferred-parallel: Defer neighborhoods that exceed local capacity and aggregate them in parallel.
  )"
      )
      ->capture_default_str();

  lp->add_option("--c-lp-two-hop-strategy", ctx.coarsening.clustering.lp.two_hop_strategy)
      ->transform(CLI::CheckedTransformer(get_two_hop_strategies()).description(""))
      ->description(R"(Chooses the strategy for handling singleton clusters during coarsening:
  - match:              Join two-hop singleton clusters pairwise across all workers.
  - match-threadwise:   Join two-hop singleton clusters pairwise within each worker.
  - cluster:            Cluster two-hop singleton clusters across all workers.
  - cluster-threadwise: Cluster two-hop singleton clusters within each worker.
  )")
      ->capture_default_str();
  lp->add_option(
        "--c-lp-two-hop-threshold",
        ctx.coarsening.clustering.lp.two_hop_threshold,
        "Enable two-hop clustering if plain label propagation shrunk "
        "the graph by less than this factor."
  )
      ->capture_default_str();

  return lp;
}

CLI::Option_group *create_contraction_coarsening_options(CLI::App *app, Context &ctx) {
  auto *con = app->add_option_group("Coarsening -> Contraction");

  con->add_option("--c-contraction-algorithm", ctx.coarsening.contraction.algorithm)
      ->transform(CLI::CheckedTransformer(get_contraction_algorithms()).description(""))
      ->description(
          kaminpar::cli::choice_help("Graph contraction algorithm", contraction_components())
      )
      ->capture_default_str();
  con->add_option(
         "--c-contraction-unbuffered-impl", ctx.coarsening.contraction.unbuffered_implementation
  )
      ->transform(CLI::CheckedTransformer(get_contraction_implementations()).description(""))
      ->description(
          R"(Chooses implementation used for the unbuffered contraction:
  - single-phase:        Use single-phase unbuffered contraction.
  - two-phase:           Use two-phase unbuffered contraction.
  - growing-hash-tables: Use single-phase unbuffered contraction with growing hash tables.
  )"
      )
      ->capture_default_str();

  con->add_option(
         "--c-con-edge-buffer-fill-fraction",
         ctx.coarsening.contraction.edge_buffer_fill_fraction,
         "The fraction of the total edges with which to fill the edge buffer."
  )
      ->capture_default_str();

  return con;
}

CLI::Option_group *create_initial_partitioning_options(CLI::App *app, Context &ctx) {
  auto *ip = app->add_option_group("Initial Partitioning");

  ip->add_flag("--i-adaptive-epsilon", ctx.initial_partitioning.use_adaptive_epsilon)
      ->default_str(ctx.initial_partitioning.use_adaptive_epsilon ? "true" : "false");

  // Pool
  ip->add_option(
        "--i-p-algorithms",
        ctx.initial_partitioning.pool.algorithms,
        "Ordered portfolio of initial bipartitioners."
  )
      ->expected(0, -1)
      ->transform(
          CLI::CheckedTransformer(component::names(initial_bipartitioner_components())) |
          CLI::IsMember({"{}"})
      )
      ->default_str(
          "[" + str::implode(selected_initial_bipartitioners(ctx.initial_partitioning.pool), ",") +
          "]"
      );

  ip->add_option("--i-p-r-algorithms", ctx.initial_partitioning.pool.refinement.algorithms)
      ->transform(CLI::CheckedTransformer(get_initial_refinement_algorithms()))
      ->description(
          R"(This option can be used multiple times to define a sequence of refinement algorithms used for the initial bipartitioner pool.
The following algorithms can be used:
- noop:            disable initial refinement
- simple-fm:       2-way FM with a simple stopping rule
- adaptive-fm:     2-way FM with an adaptive stopping rule
- twoway-flow:     2-way flow)"
      )
      ->capture_default_str();

  ip->add_option("--i-p-min-num-repetitions", ctx.initial_partitioning.pool.min_num_repetitions)
      ->capture_default_str();
  ip->add_option("--i-p-max-num-repetitions", ctx.initial_partitioning.pool.max_num_repetitions)
      ->capture_default_str();
  ip->add_option(
        "--i-p-num-seed-iterations",
        ctx.initial_partitioning.pool.num_seed_iterations,
        "Number of BFS iterations to select pseudo-peripheral seeds."
  )
      ->check(CLI::PositiveNumber)
      ->capture_default_str();

  // Refinement
  ip->add_option("--i-r-algorithms", ctx.initial_partitioning.refinement.algorithms)
      ->transform(CLI::CheckedTransformer(get_initial_refinement_algorithms()))
      ->description(
          R"(This option can be used multiple times to define a sequence of refinement algorithms used for the initial multilevel bipartitioner.
The following algorithms can be used:
- noop:            disable initial refinement
- simple-fm:       2-way FM with a simple stopping rule
- adaptive-fm:     2-way FM with an adaptive stopping rule
- twoway-flow:     2-way flow)"
      )
      ->capture_default_str();

  ip->add_option("--i-r-fm-num-iterations", ctx.initial_partitioning.refinement.fm.num_iterations)
      ->capture_default_str();
  return ip;
}

CLI::Option_group *create_refinement_options(CLI::App *app, Context &ctx) {
  auto *refinement = app->add_option_group("Refinement");

  refinement->add_option("--r-algorithms", ctx.refinement.algorithms)
      ->expected(0, -1)
      // CLI11 represents an empty vector by "{}" while capturing defaults and reading TOML.
      ->transform((CLI::IsMember({"{}"}) | CLI::CheckedTransformer(get_refinement_algorithms()))
                      .description(""))
      ->description(
          "K-way refiners in execution order. Entries may repeat. Choices: " +
          [&] {
            std::string names;
            for (const auto &component : refiner_components()) {
              if (!names.empty()) {
                names += ", ";
              }
              names += component.name;
            }
            return names;
          }()
      )
      ->default_str(CLI::detail::to_string(ctx.refinement.algorithms));

  create_lp_refinement_options(app, ctx);
  create_kway_fm_refinement_options(app, ctx);
  create_twoway_flow_refinement_options(app, ctx);
  create_jet_refinement_options(app, ctx);
  create_relay_refinement_options(app, ctx);

  return refinement;
}

CLI::Option_group *create_lp_refinement_options(CLI::App *app, Context &ctx) {
  auto *lp = app->add_option_group("Refinement -> Label Propagation");

  lp->add_option(
        "--r-lp-num-iterations",
        ctx.refinement.lp.num_iterations,
        "Number of label propagation iterations to perform."
  )
      ->capture_default_str();

  lp->add_option("--r-lp-iteration-order", ctx.refinement.lp.iteration_order)
      ->transform(CLI::CheckedTransformer(get_lp_iteration_orders()).description(""))
      ->description(
          R"(Chooses the constrained label propagation iteration order:
  - chunk-shuffled: Visit nodes in randomized chunk order.
  - in-order:       Visit nodes in natural order.

Unconstrained label propagation retains its transactional parallel traversal.
  )"
      )
      ->capture_default_str();

  lp->add_flag(
      "--r-lp-unconstrained-weak-strong-balancing",
      ctx.refinement.lp.unconstrained_weak_strong_balancing,
      "Rebalance unconstrained LP rounds with weak and strong passes ordered by gain per unit "
      "vertex weight."
  );

  lp->add_option(
        "--r-lp-unconstrained-min-improvement-factor",
        ctx.refinement.lp.unconstrained_min_improvement_factor,
        "Stop unconstrained label propagation if a round improves the cut by less than this "
        "relative factor."
  )
      ->capture_default_str();

  return lp;
}

CLI::Option_group *create_kway_fm_refinement_options(CLI::App *app, Context &ctx) {
  auto *fm = app->add_option_group("Refinement -> k-way FM");

  fm->add_option(
        "--r-fm-num-iterations",
        ctx.refinement.kway_fm.num_iterations,
        "Number of FM iterations to perform (higher = stronger, but slower)."
  )
      ->capture_default_str();
  fm->add_option(
        "--r-fm-num-seed-nodes",
        ctx.refinement.kway_fm.num_seed_nodes,
        "Number of seed nodes used to initialize a single localized search; 0 chooses "
        "algorithm-specific defaults (lower positive values = stronger, but slower)."
  )
      ->capture_default_str();
  fm->add_option(
        "--r-fm-abortion-threshold",
        ctx.refinement.kway_fm.abortion_threshold,
        "Stop FM iterations if the edge cut reduction of the previous "
        "iteration falls below this threshold (lower = weaker, but faster)."
  )
      ->capture_default_str();

  fm->add_option(
        "--r-fm-unconstrained-num-iterations",
        ctx.refinement.kway_fm.unconstrained_num_iterations,
        "Number of unconstrained FM iterations before switching to constrained FM."
  )
      ->capture_default_str();
  fm->add_option(
        "--r-fm-unconstrained-min-improvement",
        ctx.refinement.kway_fm.unconstrained_min_improvement,
        "Switch to constrained FM if an unconstrained iteration improves the cut by less than "
        "this relative factor."
  )
      ->capture_default_str();
  fm->add_option(
        "--r-fm-unconstrained-penalty-min",
        ctx.refinement.kway_fm.unconstrained_penalty_min,
        "Initial penalty factor for balance-violating unconstrained FM moves."
  )
      ->capture_default_str();
  fm->add_option(
        "--r-fm-unconstrained-penalty-max",
        ctx.refinement.kway_fm.unconstrained_penalty_max,
        "Final penalty factor for balance-violating unconstrained FM moves."
  )
      ->capture_default_str();
  fm->add_option(
        "--r-fm-unconstrained-rebalancing-node-inclusion-threshold",
        ctx.refinement.kway_fm.unconstrained_rebalancing_node_inclusion_threshold,
        "Internal incident edge-weight fraction required for nodes used in unconstrained FM "
        "rebalancing penalty estimation."
  )
      ->capture_default_str();
  fm->add_option(
        "--r-fm-unconstrained-upper-bound",
        ctx.refinement.kway_fm.unconstrained_upper_bound,
        "Optional upper bound for unconstrained FM block weights as a factor of max block weight "
        "(0 disables the bound)."
  )
      ->capture_default_str();

  fm->add_flag(
      "--r-fm-lock-locally-moved-nodes{false},--r-fm-unlock-locally-moved-nodes",
      ctx.refinement.kway_fm.unlock_locally_moved_nodes,
      "If set, unlock all nodes after a batch that were only moved thread-locally, but not "
      "globally."
  );
  fm->add_flag(
      "--r-fm-lock-seed-nodes{false},--r-fm-unlock-seed-nodes",
      ctx.refinement.kway_fm.unlock_seed_nodes,
      "If set, keep seed nodes locked even if they were never moved. If this flag is not set, they "
      "are treated the same way as touched nodes."
  );

  // Flags for gain caches
  fm->add_option(
        "--r-fm-gc",
        ctx.refinement.kway_fm.gain_cache_strategy,
        "Gain cache policy. Auto uses on-the-fly gains for FM levels of average degree at most "
        "eight, and compact hashing for denser FM levels and UFM."
  )
      ->transform(CLI::CheckedTransformer(get_gain_cache_strategies()).description(""))
      ->capture_default_str();
  fm->add_option(
        "--r-fm-gc-const-hd-threshold",
        ctx.refinement.kway_fm.constant_high_degree_threshold,
        "If the selected gain cache strategy distinguishes between low- and high-degree nodes: use "
        "this as a constant threshold for high-degree nodes."
  )
      ->capture_default_str();
  fm->add_option(
        "--r-fm-gc-k-based-hd-threshold",
        ctx.refinement.kway_fm.k_based_high_degree_threshold,
        "If the selected gain cache strategy distinguishes between low- and high-degree nodes: use "
        "this multiplier times -k as a threshold for high-degree nodes."
  )
      ->capture_default_str();

  fm->add_option(
        "--r-fm-minimal-parallelism-pm",
        ctx.refinement.kway_fm.minimal_parallelism,
        "Fraction of cores that may not be idling before aborting the search."
  )
      ->capture_default_str();

  return fm;
}

CLI::Option_group *create_twoway_flow_refinement_options(CLI::App *app, Context &ctx) {
  auto *twoway_flow = app->add_option_group("Refinement -> Two-Way Flow");

  twoway_flow
      ->add_option(
          "--r-twoway-flow-min-round-improvement",
          ctx.refinement.twoway_flow.min_round_improvement_factor,
          "Minimum improvement factor required to continue with another active-block scheduling "
          "round."
      )
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-max-num-rounds",
          ctx.refinement.twoway_flow.max_num_rounds,
          "Maximum number of active-block scheduling rounds to perform."
      )
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-time-limit",
          ctx.refinement.twoway_flow.time_limit,
          "Time limit (in minutes) for the two-way flow refiner."
      )
      ->capture_default_str();

  twoway_flow
      ->add_option(
          "--r-twoway-flow-run-sequentially",
          ctx.refinement.twoway_flow.run_sequentially,
          "If set, force each refiner for a scheduled block pair to be run sequentially."
      )
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-free-memory",
          ctx.refinement.twoway_flow.free_memory_after_round,
          "If set, free the allocated memory after each active-block scheduling round."
      )
      ->capture_default_str();

  twoway_flow
      ->add_option(
          "--r-twoway-flow-parallel-scheduling",
          ctx.refinement.twoway_flow.scheduler.parallel,
          "If set, the block pairs considered during an active-block scheduling round are "
          "scheduled in parallel."

      )
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-deterministic-scheduling",
          ctx.refinement.twoway_flow.scheduler.deterministic,
          "If set, the block pairs considered during an active-block scheduling round are "
          "scheduled deterministically if they are scheduled in parallel."
      )
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-skip-unprimising-cuts",
          ctx.refinement.twoway_flow.scheduler.skip_unpromising_cuts,
          "If set, skip block pairs where no improvement was found during the first active-block "
          "scheduling round."

      )
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-skip-small-cuts",
          ctx.refinement.twoway_flow.scheduler.skip_small_cuts,
          "If set, skip block pairs whose cut size is below the small cut threshold."

      )
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-small-cut-threshold",
          ctx.refinement.twoway_flow.scheduler.small_cut_threshold,
          "Block pairs with a cut size below this value are considered small cuts."
      )
      ->capture_default_str();

  twoway_flow
      ->add_option(
          "--r-twoway-flow-deterministic-construction",
          ctx.refinement.twoway_flow.construction.deterministic,
          "If set, the flow networks are constructed deterministically."
      )
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-small-graph-threshold",
          ctx.refinement.twoway_flow.construction.small_graph_threshold,
          "If the size of graph is below this threshold, always use the sequential flow network "
          "construction algorithm."
      )
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-border-region-scaling-factor",
          ctx.refinement.twoway_flow.construction.border_region_scaling_factor,
          "Scaling factor for the border region size, i.e. the alpha in (1 + alpha * epsilon) * "
          "c(V) / k - c(V')."
      )
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-max-border-distance",
          ctx.refinement.twoway_flow.construction.max_border_distance,
          "Maximum distance from the cut for nodes to be included in the border region."
      )
      ->capture_default_str();

  twoway_flow
      ->add_option(
          "--r-twoway-flow-whfc",
          ctx.refinement.twoway_flow.flow_cutter.use_whfc,
          "If set, the Weighted Hyper FlowCutter (WHFC) algorithm is used as the flow cutter "
          "instead of the built-in one."
      )
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-small-flow-network-threshold",
          ctx.refinement.twoway_flow.flow_cutter.small_flow_network_threshold,
          "If the size of flow network is below this threshold, always use the sequential max-flow "
          "algorithm."
      )
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-global-relabel-frequency",
          ctx.refinement.twoway_flow.flow_cutter.flow.global_relabeling_frequency,
          "Specifies how often the global relabeling heuristic is triggered."
      )
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-parallel-blocking-resolution",
          ctx.refinement.twoway_flow.flow_cutter.flow.parallel_blocking_resolution,
          "If set, the atomic blocking mechanism is used during the parallel preflow-push "
          "algorithm."
      )
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-sequential-discharge-threshold",
          ctx.refinement.twoway_flow.flow_cutter.flow.sequential_discharge_threshold,
          "If the number of active nodes falls below this threshold, switch from parallel to "
          "sequential discharge in the preflow-push algorithm."
      )
      ->capture_default_str();

  twoway_flow
      ->add_option(
          "--r-twoway-flow-deterministic-piercing",
          ctx.refinement.twoway_flow.flow_cutter.piercing.deterministic,
          "If set, the nodes are pierced deterministically."
      )
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-determine-distance-from-cut",
          ctx.refinement.twoway_flow.flow_cutter.piercing.determine_distance_from_cut,
          "If set, the distances from the cut are used during piercing."
      )
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-fallback-piercing-heuristic",
          ctx.refinement.twoway_flow.flow_cutter.piercing.fallback_heuristic,
          "If set, the fallback heuristic for piercing can be used."
      )
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-bulk-piercing",
          ctx.refinement.twoway_flow.flow_cutter.piercing.bulk_piercing,
          "If set, multiple nodes can be pierced at once to accelerate the flow cutter."

      )
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-bulk-piercing-shrinking-factor",
          ctx.refinement.twoway_flow.flow_cutter.piercing.bulk_piercing_shrinking_factor,
          "Controls how aggressively the number of bulk-pierced nodes is reduced in each round."
      )
      ->check(CLI::Range(0.0, 1.0))
      ->capture_default_str();
  twoway_flow
      ->add_option(
          "--r-twoway-flow-bulk-piercing-round-threshold",
          ctx.refinement.twoway_flow.flow_cutter.piercing.bulk_piercing_round_threshold,
          "For the first few rounds, only a single node is pierced per round to improve accuracy. "
          "After this threshold, multiple nodes can be pierced in each round."
      )
      ->capture_default_str();

  return twoway_flow;
}

CLI::Option_group *create_jet_refinement_options(CLI::App *app, Context &ctx) {
  auto *jet = app->add_option_group("Refinement -> Jet");

  jet->add_option("--r-jet-gain-cache", ctx.refinement.jet.gain_cache_strategy)
      ->transform(CLI::CheckedTransformer(get_jet_gain_cache_strategies()).description(""))
      ->description(
          "Gain cache: sparse uses degree-based tables; on-the-fly recomputes connectivity. "
          "Sparse falls back to on-the-fly for unsorted graphs or unsupported edge weights."
      )
      ->capture_default_str();
  jet->add_option("--r-jet-balancer", ctx.refinement.jet.balancing_algorithm)
      ->transform(CLI::CheckedTransformer(get_jet_balancing_algorithms()).description(""))
      ->description(
          "Balancer: jet uses weak/strong bucket rebalancing; overload uses the legacy balancer."
      )
      ->capture_default_str();

  jet->add_option("--r-jet-num-iterations", ctx.refinement.jet.num_iterations)
      ->capture_default_str();
  jet->add_option("--r-jet-num-fruitless-iterations", ctx.refinement.jet.num_fruitless_iterations)
      ->capture_default_str();
  jet->add_option("--r-jet-fruitless-threshold", ctx.refinement.jet.fruitless_threshold)
      ->capture_default_str();
  jet->add_option("--r-jet-num-rounds-on-fine-level", ctx.refinement.jet.num_rounds_on_fine_level)
      ->capture_default_str();
  jet->add_option(
         "--r-jet-num-rounds-on-coarse-level", ctx.refinement.jet.num_rounds_on_coarse_level
  )
      ->capture_default_str();
  jet->add_option(
         "--r-jet-initial-gain-temp-on-fine-level",
         ctx.refinement.jet.initial_gain_temp_on_fine_level
  )
      ->capture_default_str();
  jet->add_option(
         "--r-jet-final-gain-temp-on-fine-level", ctx.refinement.jet.final_gain_temp_on_fine_level
  )
      ->capture_default_str();
  jet->add_option(
         "--r-jet-initial-gain-temp-on-coarse-level",
         ctx.refinement.jet.initial_gain_temp_on_coarse_level
  )
      ->capture_default_str();
  jet->add_option(
         "--r-jet-final-gain-temp-on-coarse-level",
         ctx.refinement.jet.final_gain_temp_on_coarse_level
  )
      ->capture_default_str();

  return jet;
}

CLI::Option_group *create_relay_refinement_options(CLI::App *app, Context &ctx) {
  auto *relay = app->add_option_group("Refinement -> Relay");
  relay
      ->add_option(
          "--r-relay-rounds",
          ctx.refinement.relay.num_rounds,
          "Maximum number of Relay rounds per level."
      )
      ->capture_default_str();
  relay
      ->add_option(
          "--r-relay-seeds",
          ctx.refinement.relay.num_seed_nodes,
          "Maximum number of boundary seeds per block and round."
      )
      ->capture_default_str();
  relay
      ->add_option(
          "--r-relay-length",
          ctx.refinement.relay.max_prefix_length,
          "Maximum number of vertices in one transfer."
      )
      ->capture_default_str();
  relay
      ->add_option(
          "--r-relay-scatter",
          ctx.refinement.relay.max_scattered_candidates,
          "Scattered candidates per block. Use 0 for connected transfers only."
      )
      ->capture_default_str();
  relay
      ->add_option(
          "--r-relay-hops",
          ctx.refinement.relay.max_hops,
          "Maximum number of transfers in a path or cycle. Use 1 for direct moves and 2 for pairs."
      )
      ->check(CLI::Range(std::size_t{1}, RelayRefinementContext::kMaxHops))
      ->capture_default_str();
  relay
      ->add_flag(
          "--r-relay-final-only",
          ctx.refinement.relay.final_only,
          "Run Relay only on the finest graph with the requested number of blocks."
      )
      ->default_str(ctx.refinement.relay.final_only ? "true" : "false");
  relay
      ->add_flag(
          "--r-relay-polish",
          ctx.refinement.relay.polish,
          "After Relay, search regions or balanced batches on the finest full partition."
      )
      ->default_str(ctx.refinement.relay.polish ? "true" : "false");

  return relay;
}

CLI::Option_group *create_debug_options(CLI::App *app, Context &ctx) {
  auto *debug = app->add_option_group("Debug");

  debug->add_option("--d-dump-graph-filename", ctx.debug.dump_graph_filename)
      ->capture_default_str();
  debug->add_option("--d-dump-partition-filename", ctx.debug.dump_partition_filename)
      ->capture_default_str();

  debug
      ->add_flag(
          "--d-dump-toplevel-graph",
          ctx.debug.dump_toplevel_graph,
          "Write the toplevel graph to disk. Note that this graph might be different from the "
          "input graph, as isolated nodes might have been removed and nodes might have been "
          "reordered."
      )
      ->capture_default_str();

  debug
      ->add_flag(
          "--d-dump-toplevel-partition",
          ctx.debug.dump_toplevel_partition,
          "Write the partition of the toplevel graph before- and after running refinement to disk. "
          "This partition should only be used together with the toplevel graph obtained via "
          "--d-dump-toplevel-graph."
      )
      ->capture_default_str();
  debug
      ->add_flag(
          "--d-dump-coarsest-graph",
          ctx.debug.dump_coarsest_graph,
          "Write the coarsest graph to disk. Note that the definition of "
          "'coarsest' depends on the partitioning scheme."
      )
      ->capture_default_str();

  debug
      ->add_flag(
          "--d-dump-coarsest-partition",
          ctx.debug.dump_coarsest_partition,
          "Write partition of the coarsest graph to disk. Note that the "
          "definition of 'coarsest' depends on the partitioning scheme."
      )
      ->capture_default_str();

  debug
      ->add_flag(
          "--d-dump-graph-hierarchy",
          ctx.debug.dump_graph_hierarchy,
          "Write the entire graph hierarchy to disk."
      )
      ->capture_default_str();

  debug
      ->add_flag(
          "--d-dump-partition-hierarchy",
          ctx.debug.dump_partition_hierarchy,
          "Write the entire partition hierarchy to disk."
      )
      ->capture_default_str();

  debug->add_flag(
      "--d-dump-everything",
      [&](auto) {
        ctx.debug.dump_toplevel_graph = true;
        ctx.debug.dump_toplevel_partition = true;
        ctx.debug.dump_coarsest_graph = true;
        ctx.debug.dump_coarsest_partition = true;
        ctx.debug.dump_graph_hierarchy = true;
        ctx.debug.dump_partition_hierarchy = true;
      },
      "Active all --d-dump-* options."
  );

  return debug;
}

} // namespace kaminpar::shm
