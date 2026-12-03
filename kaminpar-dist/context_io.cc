/*******************************************************************************
 * Utility functions to read/write parts of the partitioner context from/to
 * strings.
 *
 * @file:   context_io.cc
 * @author: Daniel Seemaier
 * @date:   27.10.2022
 ******************************************************************************/
#include "kaminpar-dist/context_io.h"

#include <iomanip>
#include <ostream>
#include <unordered_map>

#include "kaminpar-mpi/wrapper.h"

#include "kaminpar-dist/catalog.h"
#include "kaminpar-dist/datastructures/distributed_compressed_graph.h"
#include "kaminpar-dist/dkaminpar.h"

#include "kaminpar-common/console_io.h"
#include "kaminpar-common/random.h"

namespace kaminpar::dist {

namespace {

template <typename T> std::ostream &operator<<(std::ostream &out, const std::vector<T> &vec) {
  out << "[";
  bool first = true;
  for (const T &e : vec) {
    if (first) {
      first = false;
    } else {
      out << " -> ";
    }
    out << e;
  }
  return out << "]";
}

} // namespace

std::unordered_map<std::string, PartitioningMode> get_partitioning_modes() {
  return component::names(partitioner_components());
}

std::ostream &operator<<(std::ostream &out, const PartitioningMode mode) {
  return out << component::name(partitioner_components(), mode);
}

std::unordered_map<std::string, ClusteringAlgorithm> get_clustering_algorithms() {
  return component::names(clustering_components());
}

std::ostream &operator<<(std::ostream &out, const ClusteringAlgorithm algorithm) {
  return out << component::name(clustering_components(), algorithm);
}

std::unordered_map<std::string, InitialPartitioningAlgorithm>
get_initial_partitioning_algorithms() {
  return component::names(initial_partitioner_components());
}

std::ostream &operator<<(std::ostream &out, const InitialPartitioningAlgorithm algorithm) {
  return out << component::name(initial_partitioner_components(), algorithm);
}

std::unordered_map<std::string, RefinementAlgorithm> get_kway_refinement_algorithms() {
  return component::names(refiner_components());
}

std::unordered_map<std::string, RefinementAlgorithm> get_balancing_algorithms() {
  std::unordered_map<std::string, RefinementAlgorithm> result;
  for (const auto &entry : refiner_components()) {
    if (entry.accepts_external_gain_cache) {
      result.emplace(entry.name, entry.id);
    }
  }
  return result;
}

std::ostream &operator<<(std::ostream &out, const RefinementAlgorithm algorithm) {
  return out << component::name(refiner_components(), algorithm);
}

namespace {

std::string describe_refiners(const bool external_cache_only) {
  std::string descriptions;
  for (const auto &entry : refiner_components()) {
    if (external_cache_only && !entry.accepts_external_gain_cache) {
      continue;
    }
    if (!descriptions.empty()) {
      descriptions += '\n';
    }
    descriptions += "- ";
    descriptions += entry.name;
    descriptions += ": ";
    descriptions += entry.description;
  }
  return descriptions;
}

} // namespace

std::string get_refinement_algorithms_description() {
  return describe_refiners(false);
}

std::string get_balancing_algorithms_description() {
  return describe_refiners(true);
}

std::unordered_map<std::string, LabelPropagationMoveExecutionStrategy>
get_label_propagation_move_execution_strategies() {
  return {
      {"probabilistic", LabelPropagationMoveExecutionStrategy::PROBABILISTIC},
      {"best", LabelPropagationMoveExecutionStrategy::BEST_MOVES},
      {"local", LabelPropagationMoveExecutionStrategy::LOCAL_MOVES},
  };
}

std::ostream &operator<<(std::ostream &out, const LabelPropagationMoveExecutionStrategy strategy) {
  switch (strategy) {
  case LabelPropagationMoveExecutionStrategy::PROBABILISTIC:
    return out << "probabilistic";
  case LabelPropagationMoveExecutionStrategy::BEST_MOVES:
    return out << "best";
  case LabelPropagationMoveExecutionStrategy::LOCAL_MOVES:
    return out << "local";
  }

  return out << "<invalid>";
}

std::unordered_map<std::string, GraphOrdering> get_graph_orderings() {
  return {
      {"natural", GraphOrdering::NATURAL},
      {"deg-buckets", GraphOrdering::DEGREE_BUCKETS},
      {"degree-buckets", GraphOrdering::DEGREE_BUCKETS},
      {"coloring", GraphOrdering::COLORING},
  };
}

std::unordered_map<std::string, GraphDistribution> get_graph_distributions() {
  return {
      {"balanced-nodes", GraphDistribution::BALANCED_NODES},
      {"balanced-edges", GraphDistribution::BALANCED_EDGES},
      {"balanced-memory-space", GraphDistribution::BALANCED_MEMORY_SPACE},
  };
}

std::ostream &operator<<(std::ostream &out, const GraphOrdering ordering) {
  switch (ordering) {
  case GraphOrdering::NATURAL:
    return out << "natural";
  case GraphOrdering::DEGREE_BUCKETS:
    return out << "deg-buckets";
  case GraphOrdering::COLORING:
    return out << "coloring";
  }

  return out << "<invalid>";
}

std::ostream &operator<<(std::ostream &out, const ClusterSizeStrategy strategy) {
  switch (strategy) {
  case ClusterSizeStrategy::ZERO:
    return out << "zero";
  case ClusterSizeStrategy::ONE:
    return out << "one";
  case ClusterSizeStrategy::MAX_OVERLOAD:
    return out << "max-overload";
  case ClusterSizeStrategy::AVG_OVERLOAD:
    return out << "avg-overload";
  case ClusterSizeStrategy::MIN_OVERLOAD:
    return out << "min-overload";
  }

  return out << "<invalid>";
}

std::unordered_map<std::string, ClusterSizeStrategy> get_move_set_size_strategies() {
  return {
      {"zero", ClusterSizeStrategy::ZERO},
      {"one", ClusterSizeStrategy::ONE},
      {"max-overload", ClusterSizeStrategy::MAX_OVERLOAD},
      {"avg-overload", ClusterSizeStrategy::AVG_OVERLOAD},
      {"min-overload", ClusterSizeStrategy::MIN_OVERLOAD},
  };
}

std::ostream &operator<<(std::ostream &out, const ClusterStrategy strategy) {
  switch (strategy) {
  case ClusterStrategy::SINGLETONS:
    return out << "singletons";
  case ClusterStrategy::LP:
    return out << "lp";
  case ClusterStrategy::GREEDY_BATCH_PREFIX:
    return out << "greedy-batch-prefix";
  }

  return out << "<invalid>";
}

std::unordered_map<std::string, ClusterStrategy> get_move_set_strategies() {
  return {
      {"singletons", ClusterStrategy::SINGLETONS},
      {"lp", ClusterStrategy::LP},
      {"greedy-batch-prefix", ClusterStrategy::GREEDY_BATCH_PREFIX},
  };
}

std::ostream &operator<<(std::ostream &out, GainCacheStrategy strategy) {
  switch (strategy) {
  case GainCacheStrategy::ON_THE_FLY:
    return out << "on-the-fly";
  case GainCacheStrategy::COMPACT_HASHING:
    return out << "compact-hashing";
  case GainCacheStrategy::LAZY_COMPACT_HASHING:
    return out << "lazy-compact-hashing";
  }

  return out << "<invalid>";
}

std::unordered_map<std::string, GainCacheStrategy> get_gain_cache_strategies() {
  return {
      {"on-the-fly", GainCacheStrategy::ON_THE_FLY},
      {"compact-hashing", GainCacheStrategy::COMPACT_HASHING},
      {"lazy-compact-hashing", GainCacheStrategy::LAZY_COMPACT_HASHING},
  };
}

std::ostream &operator<<(std::ostream &out, ActiveSetStrategy strategy) {
  switch (strategy) {
  case ActiveSetStrategy::NONE:
    return out << "none";
  case ActiveSetStrategy::LOCAL:
    return out << "local";
  case ActiveSetStrategy::GLOBAL:
    return out << "global";
  }

  return out << "<invalid>";
}

std::unordered_map<std::string, ActiveSetStrategy> get_active_set_strategies() {
  return {
      {"none", ActiveSetStrategy::NONE},
      {"local", ActiveSetStrategy::LOCAL},
      {"global", ActiveSetStrategy::GLOBAL},
  };
}

void print(const Context &ctx, const bool root, std::ostream &out, MPI_Comm comm) {
  if (root) {
    out << "Seed:                         " << Random::get_seed() << "\n";
    out << "Graph:                        " << ctx.debug.graph_filename << "\n";
    out << "  Rearrange graph by:         " << ctx.rearrange_by << "\n";
  }
  print(ctx.partition, root, out, comm);
  if (root) {
    cio::print_delimiter("Partitioning Scheme", '-');

    out << "Partitioning mode:            " << ctx.partitioning.mode << "\n";
    if (ctx.partitioning.mode == PartitioningMode::DEEP) {
      out << "  Enable PE-splitting:        "
          << (ctx.partitioning.enable_pe_splitting ? "yes" : "no") << "\n";
      out << "  Initial K:                  "
          << (ctx.partitioning.initial_k > 0 ? ctx.partitioning.initial_k : 2) << "\n";
      out << "  Extension K:                "
          << (ctx.partitioning.extension_k > 0 ? std::to_string(ctx.partitioning.extension_k)
                                               : "inf")
          << "\n";
      out << "  Simulate seq. hybrid exe.:  "
          << (ctx.partitioning.simulate_singlethread ? "yes" : "no") << "\n";
      out << "  Avoid toplevel:             "
          << (ctx.partitioning.avoid_toplevel_bipartitioning ? "yes" : "no") << "\n";
    }
    cio::print_delimiter("Graph Compression", '-');
    print(ctx.compression, ctx.parallel, ctx.debug.print_compression_details, out);
    cio::print_delimiter("Coarsening", '-');
    print(ctx.coarsening, ctx.parallel, out);
    cio::print_delimiter("Initial Partitioning", '-');
    print(ctx.initial_partitioning, out);
    cio::print_delimiter("Refinement", '-');
    print(ctx.refinement, ctx.parallel, out);
  }
}

void print(const PartitionContext &ctx, const bool root, std::ostream &out, MPI_Comm comm) {
  const auto size = std::max<std::uint64_t>({
      static_cast<std::uint64_t>(ctx.global_n),
      static_cast<std::uint64_t>(ctx.global_m),
      static_cast<std::uint64_t>(ctx.max_block_weight(0)),
  });
  const auto width = std::ceil(std::log10(size)) + 1;

  const auto num_global_total_nodes = mpi::allreduce<GlobalNodeID>(ctx.total_n, MPI_SUM, comm);

  if (root) {
    out << "  Number of global nodes:    " << std::setw(width) << ctx.global_n;
    if (static_cast<GlobalNodeWeight>(ctx.global_n) == ctx.global_total_node_weight) {
      out << " (unweighted)\n";
    } else {
      out << " (total weight: " << ctx.global_total_node_weight << ")\n";
    }
    out << "    + ghost nodes:           " << std::setw(width)
        << num_global_total_nodes - ctx.global_n << "\n";
    out << "  Number of global edges:    " << std::setw(width) << ctx.global_m;
    if (static_cast<GlobalEdgeWeight>(ctx.global_m) == ctx.global_total_edge_weight) {
      out << " (unweighted)\n";
    } else {
      out << " (total weight: " << ctx.global_total_edge_weight << ")\n";
    }
    out << "Number of blocks:             " << ctx.k << "\n";
    out << "Maximum block weight:         " << ctx.max_block_weight(0) << " ("
        << ctx.perfectly_balanced_block_weight(0) << " + " << 100 * ctx.inferred_epsilon()
        << "%)\n";
  }
}

void print(const ChunksContext &ctx, const ParallelContext &parallel, std::ostream &out) {
  if (ctx.fixed_num_chunks == 0) {
    out << "  Number of chunks:           " << ctx.compute(parallel) << "[= max("
        << ctx.min_num_chunks << ", " << ctx.total_num_chunks << " / " << parallel.num_mpis
        << (ctx.scale_chunks_with_threads
                ? std::string(" / ") + std::to_string(parallel.num_threads)
                : "")
        << ")]\n";
  } else {
    out << "  Number of chunks:           " << ctx.fixed_num_chunks << "\n";
  }
}

void print(
    const GraphCompressionContext &ctx,
    const ParallelContext & /* parallel */,
    const bool print_compression_details,
    std::ostream &out
) {
  using Compression = DistributedCompressedGraph::CompressedNeighborhoods;

  const auto round = [](const auto value) {
    return std::ceil(value * 1000.0) / 1000.0;
  };
  const auto to_gib = [&round](const std::size_t num_bytes) {
    return round(num_bytes / static_cast<double>(1024 * 1024 * 1024));
  };
  const auto yeyornay = [](const bool value) {
    return value ? "yes" : "no";
  };

  out << "Enabled:                      " << (ctx.enabled ? "yes" : "no") << "\n";
  if (ctx.enabled) {
    out << "Compression Scheme:           Gap Encoding + ";
    if constexpr (Compression::kStreamVByteEncoding) {
      out << "StreamVByte Encoding\n";
    } else {
      out << "VarInt Encoding\n";
    }

    out << "  High Degree Encoding:       " << yeyornay(Compression::kHighDegreeEncoding) << "\n";
    if constexpr (Compression::kHighDegreeEncoding) {
      out << "    Threshold:                " << Compression::kHighDegreeThreshold << "\n";
      out << "    Part Length:              " << Compression::kHighDegreePartLength << "\n";
    }

    out << "  Interval Encoding:          " << yeyornay(Compression::kIntervalEncoding) << "\n";
    if constexpr (Compression::kIntervalLengthTreshold) {
      out << "    Length Threshold:         " << Compression::kIntervalLengthTreshold << "\n";
    }

    out << "Compression ratio:            [Min=" << round(ctx.min_compression_ratio)
        << " | Mean=" << round(ctx.avg_compression_ratio)
        << " | Max=" << round(ctx.max_compression_ratio) << "]" << "\n";

    out << "Largest compressed graph:     " << to_gib(ctx.largest_compressed_graph_prev_size)
        << " GiB -> " << to_gib(ctx.largest_compressed_graph) << " GiB\n";

    out << "Largest uncompressed graph:   " << to_gib(ctx.largest_uncompressed_graph) << " GiB -> "
        << to_gib(ctx.largest_uncompressed_graph_after_size) << " GiB\n";

    if (print_compression_details) {
      out << "Local graph size reductions:\n";
      const std::size_t num_processes = ctx.compressed_graph_sizes.size();
      for (std::size_t num_process = 0; num_process < num_processes; ++num_process) {
        out << "  PE" << num_process << ": " << to_gib(ctx.uncompressed_graph_sizes[num_process])
            << " GiB -> " << to_gib(ctx.compressed_graph_sizes[num_process])
            << " GiB [n=" << ctx.num_nodes[num_process] << ", m=" << ctx.num_edges[num_process]
            << "]\n";
      }
    }
  }
}

void print(const CoarseningContext &ctx, const ParallelContext &parallel, std::ostream &out) {
  out << "Contraction limit:            " << ctx.contraction_limit << "\n";
  out << "Coarsener:                    " << global_coarsener_component.name << "\n";
  out << "Contraction:                  " << global_contraction_component.name << "\n";
  out << "Global clustering algorithm:  " << ctx.global_clustering_algorithm;
  if (ctx.max_cnode_imbalance < std::numeric_limits<double>::max()) {
    out << " [rebalance if >" << std::setprecision(2) << 100.0 * (ctx.max_cnode_imbalance - 1.0)
        << "%";
    if (ctx.migrate_cnode_prefix) {
      out << ", prefix";
    } else {
      out << ", suffix";
    }
    if (ctx.force_perfect_cnode_balance) {
      out << ", strict";
    } else {
      out << ", relaxed";
    }
    out << "]";
  } else {
    out << " [natural assignment]";
  }
  out << "\n";

  if (ctx.global_clustering_algorithm == ClusteringAlgorithm::GLOBAL_LP ||
      ctx.global_clustering_algorithm == ClusteringAlgorithm::GLOBAL_HEM_LP) {
    out << "  Number of iterations:       " << ctx.global_lp.num_iterations << "\n";
    out << "  High degree threshold:      " << ctx.global_lp.passive_high_degree_threshold
        << " (passive), " << ctx.global_lp.active_high_degree_threshold << " (active)\n";
    out << "  Max degree:                 " << ctx.global_lp.max_num_neighbors << "\n";
    print(ctx.global_lp.chunks, parallel, out);
    out << "  Active set:                 " << ctx.global_lp.active_set_strategy << "\n";
    out << "  Cluster weights:            "
        << (ctx.global_lp.sync_cluster_weights ? "sync" : "no-sync") << "+"
        << (ctx.global_lp.enforce_cluster_weights ? "enforce" : "no-enforce") << "\n";
  }

  if (ctx.global_clustering_algorithm == ClusteringAlgorithm::GLOBAL_HEM ||
      ctx.global_clustering_algorithm == ClusteringAlgorithm::GLOBAL_HEM_LP) {
    print(ctx.hem.chunks, parallel, out);
  }
}

void print(const InitialPartitioningContext &ctx, std::ostream &out) {
  out << "IP algorithm:                 " << ctx.algorithm << "\n";
  if (ctx.algorithm == InitialPartitioningAlgorithm::KAMINPAR) {
    out << "  Configuration preset:       default\n";
  }
}

void print(const RefinementContext &ctx, const ParallelContext &parallel, std::ostream &out) {
  out << "Refinement algorithms:        " << ctx.algorithms << "\n";
  out << "Refine initial partition:     " << (ctx.refine_coarsest_level ? "yes" : "no") << "\n";
  for (const auto &component : refiner_components()) {
    if (component.print_config) {
      component.print_config(ctx, parallel, out);
    }
  }
}

} // namespace kaminpar::dist
