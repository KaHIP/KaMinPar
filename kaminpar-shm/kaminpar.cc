/*******************************************************************************
 * Public library interface of KaMinPar.
 *
 * @file:   kaminpar.cc
 * @author: Daniel Seemaier
 * @date:   13.03.2023
 ******************************************************************************/
#include "kaminpar-shm/kaminpar.h"

#include <algorithm>
#include <cmath>
#include <optional>

#include "kaminpar-shm/component_selection.h"
#include "kaminpar-shm/context.h"
#include "kaminpar-shm/graph/compressed_graph_builder.h" // IWYU pragma: export
#include "kaminpar-shm/graph/graph.h"
#include "kaminpar-shm/graph/partitioned_graph.h"
#include "kaminpar-shm/graph/permutator.h"
#include "kaminpar-shm/metrics.h"
#include "kaminpar-shm/partitioning/partitioner.h"

#include "kaminpar-common/console_io.h"
#include "kaminpar-common/heap_profiler.h"
#include "kaminpar-common/logger.h"
#include "kaminpar-common/random.h"
#include "kaminpar-common/timer.h"

namespace kaminpar {

using namespace shm;

namespace {

// A partitioner temporarily sees only the nonisolated prefix. Restore the caller's
// graph and the full-graph bounds on both normal return and stack unwinding.
class IsolatedNodes {
public:
  IsolatedNodes(Graph &graph, PartitionContext &partition) : _graph(graph), _partition(partition) {}

  void remove(const NodeID count) {
    if (count == 0) {
      return;
    }
    if (_partition.has_min_block_weights()) {
      _original_partition = _partition;
    }
    _graph.underlying_graph()->remove_isolated_nodes(count);
    _removed = true;
    _partition.n = _graph.n();
    _partition.total_node_weight = _graph.total_node_weight();
    if (_original_partition) {
      const auto isolated_weight =
          _original_partition->total_node_weight - _partition.total_node_weight;
      _partition.setup_min_block_weights(
          graph::compute_nonisolated_min_block_weights(*_original_partition, isolated_weight)
      );
    }
  }

  NodeID restore() {
    if (!_removed) {
      return 0;
    }
    const NodeID count = _graph.underlying_graph()->integrate_isolated_nodes();
    if (_original_partition) {
      _partition = std::move(*_original_partition);
    } else {
      _partition.n = _graph.n();
      _partition.total_node_weight = _graph.total_node_weight();
    }
    _removed = false;
    return count;
  }

  ~IsolatedNodes() {
    restore();
  }

private:
  Graph &_graph;
  PartitionContext &_partition;
  std::optional<PartitionContext> _original_partition;
  bool _removed = false;
};

void print_statistics(
    const Context &ctx,
    const PartitionedGraph &p_graph,
    const EdgeWeight cut,
    const int max_timer_depth,
    const bool parseable
) {
  const double imbalance = metrics::imbalance(p_graph);
  const double min_imbalance = metrics::min_imbalance(p_graph);
  const bool feasible = metrics::is_feasible(p_graph, ctx.partition);

  cio::print_delimiter("Result Summary");

  // Statistics output that is easy to parse
  if (parseable) {
    LOG << "RESULT cut=" << cut << " imbalance=" << imbalance << " feasible=" << feasible
        << " k=" << p_graph.k();
#ifdef KAMINPAR_ENABLE_TIMERS
    LLOG << "TIME ";
    Timer::global().print_machine_readable(std::cout);
#else  // KAMINPAR_ENABLE_TIMERS
    LOG << "TIME disabled";
#endif // KAMINPAR_ENABLE_TIMERS
#ifdef KAMINPAR_ENABLE_HEAP_PROFILING
    LOG << "MEMORY " << heap_profiler::HeapProfiler::global().peak_memory();
#else
    LOG << "MEMORY disabled";
#endif
    LOG;
  }

#ifdef KAMINPAR_ENABLE_TIMERS
  Timer::global().print_human_readable(std::cout, false, max_timer_depth);
#else  // KAMINPAR_ENABLE_TIMERS
  LOG << "Global Timers: disabled";
#endif // KAMINPAR_ENABLE_TIMERS
  LOG;
  PRINT_HEAP_PROFILE(std::cout);
  LOG << "Partition summary:";
  if (p_graph.k() != ctx.partition.k) {
    LOG << logger::RED << "  Number of blocks: " << p_graph.k();
  } else {
    LOG << "  Number of blocks: " << p_graph.k();
  }
  LOG << "  Edge cut:         " << cut;
  LOG << "  Imbalance:        " << imbalance;
  LOG << "  Imbalance (min):  " << min_imbalance;
  if (feasible) {
    LOG << "  Feasible:         yes";
  } else {
    LOG << logger::RED << "  Feasible:         no";
  }

  LOG;
  LOG << "Block weights:";

  constexpr BlockID max_displayed_weights = 128;

  const int block_id_width = std::log10(std::min(max_displayed_weights, p_graph.k())) + 1;
  const int block_weight_width = std::log10(ctx.partition.original_total_node_weight) + 1;

  for (BlockID b = 0; b < std::min<BlockID>(p_graph.k(), max_displayed_weights); ++b) {
    std::stringstream ss;
    ss << "  w(" << std::left << std::setw(block_id_width) << b
       << ") = " << std::setw(block_weight_width) << p_graph.block_weight(b);
    if (p_graph.block_weight(b) > ctx.partition.max_block_weight(b)) {
      LLOG << logger::RED << ss.str() << " ";
    } else if (p_graph.block_weight(b) < ctx.partition.min_block_weight(b)) {
      LLOG << logger::ORANGE << ss.str() << " ";
    } else {
      LLOG << ss.str() << " ";
    }
    if ((b % 4) == 3) {
      LOG;
    }
  }
  if (p_graph.k() > max_displayed_weights) {
    LOG << "(only showing the first " << max_displayed_weights << " of " << p_graph.k()
        << " blocks)";
  }
}

} // namespace

KaMinPar::KaMinPar()
    : KaMinPar(tbb::this_task_arena::max_concurrency(), create_default_context()) {}

KaMinPar::KaMinPar(const int num_threads, Context ctx)
    : _num_threads(num_threads),
      _gc(tbb::global_control::max_allowed_parallelism, num_threads),
      _ctx(std::move(ctx)) {
#ifdef KAMINPAR_ENABLE_TIMERS
  GLOBAL_TIMER.reset();
#endif // KAMINPAR_ENABLE_TIMERS
}

KaMinPar::~KaMinPar() = default;

void KaMinPar::reseed(int seed) {
  Random::reseed(seed);
}

int KaMinPar::get_seed() {
  return Random::get_seed();
}

void KaMinPar::set_output_level(const OutputLevel output_level) {
  _output_level = output_level;
}

void KaMinPar::set_max_timer_depth(const int max_timer_depth) {
  _max_timer_depth = max_timer_depth;
}

Context &KaMinPar::context() {
  return _ctx;
}

void KaMinPar::borrow_and_mutate_graph(
    std::span<EdgeID> xadj,
    std::span<NodeID> adjncy,
    std::span<NodeWeight> vwgt,
    std::span<EdgeWeight> adjwgt
) {
  SCOPED_HEAP_PROFILER("Borrow and mutate graph");
  SCOPED_TIMER("IO");

  const NodeID n = xadj.size() - 1;
  const EdgeID m = xadj[n];

  StaticArray<EdgeID> nodes(n + 1, xadj.data());
  StaticArray<NodeID> edges(m, adjncy.data());

  StaticArray<NodeWeight> node_weights =
      vwgt.empty() ? StaticArray<NodeWeight>(0) : StaticArray<NodeWeight>(n, vwgt.data());
  StaticArray<EdgeWeight> edge_weights =
      adjwgt.empty() ? StaticArray<EdgeWeight>(0) : StaticArray<EdgeWeight>(m, adjwgt.data());

  auto csr_graph = std::make_unique<CSRGraph>(
      std::move(nodes), std::move(edges), std::move(node_weights), std::move(edge_weights), false
  );
  KASSERT(shm::debug::validate_graph(*csr_graph), "invalid input graph", assert::heavy);

  set_graph(Graph(std::move(csr_graph)));
}

void KaMinPar::copy_graph(
    std::span<const EdgeID> xadj,
    std::span<const NodeID> adjncy,
    std::span<const NodeWeight> vwgt,
    std::span<const EdgeWeight> adjwgt
) {
  SCOPED_HEAP_PROFILER("Copy graph");
  SCOPED_TIMER("IO");

  const NodeID n = xadj.size() - 1;
  const EdgeID m = xadj[n];
  const bool has_node_weights = !vwgt.empty();
  const bool has_edge_weights = !adjwgt.empty();

  KASSERT(
      shm::debug::validate_graph(n, xadj, adjncy, vwgt, adjwgt),
      "invalid input graph",
      assert::heavy
  );
  if (_ctx.compression.enabled) {
    try {
      set_graph(parallel_compress(
          xadj,
          adjncy.first(m),
          vwgt.first(has_node_weights ? n : 0),
          adjwgt.first(has_edge_weights ? m : 0)
      ));
      return;
    } catch (const CompressedOffsetOverflow &error) {
      LOG_WARNING << error.what() << " Copying the input in CSR.";
    }
  }

  StaticArray<EdgeID> nodes(n + 1);
  StaticArray<NodeID> edges(m);
  StaticArray<NodeWeight> node_weights(has_node_weights ? n : 0);
  StaticArray<EdgeWeight> edge_weights(has_edge_weights ? m : 0);

  nodes[n] = xadj[n];
  tbb::parallel_for<NodeID>(0, n, [&](const NodeID u) {
    nodes[u] = xadj[u];
    if (has_node_weights) {
      node_weights[u] = vwgt[u];
    }
  });
  tbb::parallel_for<EdgeID>(0, m, [&](const EdgeID e) {
    edges[e] = adjncy[e];
    if (has_edge_weights) {
      edge_weights[e] = adjwgt[e];
    }
  });

  auto csr_graph = std::make_unique<CSRGraph>(
      std::move(nodes), std::move(edges), std::move(node_weights), std::move(edge_weights), false
  );
  set_graph(Graph(std::move(csr_graph)));
}

void KaMinPar::set_graph(Graph graph) {
  _was_rearranged = false;
  _graph_ptr = std::make_unique<Graph>(std::move(graph));
}

const shm::Graph *KaMinPar::graph() {
  return _graph_ptr.get();
}

Graph KaMinPar::take_graph() {
  return std::move(*_graph_ptr);
}

void KaMinPar::set_k(shm::BlockID k) {
  _k = k;
}

void KaMinPar::set_uniform_max_block_weights(const double epsilon) {
  clear_max_block_weights();
  _epsilon = epsilon;
}

void KaMinPar::set_absolute_max_block_weights(
    const std::span<const shm::BlockWeight> absolute_max_block_weights
) {
  clear_max_block_weights();
  _absolute_max_block_weights.assign(
      absolute_max_block_weights.begin(), absolute_max_block_weights.end()
  );
}

void KaMinPar::set_relative_max_block_weights(
    const std::span<const double> relative_max_block_weights
) {
  clear_max_block_weights();
  _relative_max_block_weights.assign(
      relative_max_block_weights.begin(), relative_max_block_weights.end()
  );
}

void KaMinPar::clear_max_block_weights() {
  _epsilon = 0.0;
  _absolute_max_block_weights.clear();
  _relative_max_block_weights.clear();
}

void KaMinPar::set_uniform_min_block_weights(const double min_epsilon) {
  clear_min_block_weights();
  _min_epsilon = min_epsilon;
}

void KaMinPar::set_absolute_min_block_weights(
    const std::span<const shm::BlockWeight> absolute_min_block_weights
) {
  clear_min_block_weights();
  _absolute_min_block_weights.assign(
      absolute_min_block_weights.begin(), absolute_min_block_weights.end()
  );
}

void KaMinPar::set_relative_min_block_weights(
    const std::span<const double> relative_min_block_weights
) {
  clear_min_block_weights();
  _relative_min_block_weights.assign(
      relative_min_block_weights.begin(), relative_min_block_weights.end()
  );
}

void KaMinPar::clear_min_block_weights() {
  _ctx.partition.clear_min_block_weights();
  _min_epsilon = 0.0;
  _absolute_min_block_weights.clear();
  _relative_min_block_weights.clear();
}

EdgeWeight KaMinPar::compute_partition(std::span<BlockID> partition) try {
  validate_partition_parameters();

  if (_output_level == OutputLevel::QUIET) {
    Logger::set_quiet_mode(true);
  }

  cio::print_kaminpar_banner();
  cio::print_build_identifier();
  cio::print_build_datatypes<NodeID, EdgeID, NodeWeight, EdgeWeight>();
  cio::print_delimiter("Input Summary", '#');

  KASSERT(
      (_epsilon > 0.0) + (!_absolute_max_block_weights.empty()) +
              (!_relative_max_block_weights.empty()) ==
          1,
      "unexpected state: max block weights must be configured either via epsilon, absolute or "
      "relative weights"
  );

  if (_epsilon > 0.0) {
    _ctx.partition.setup(*_graph_ptr, _k, _epsilon);
  } else if (!_absolute_max_block_weights.empty()) {
    _ctx.partition.setup(*_graph_ptr, _absolute_max_block_weights);
  } else {
    KASSERT(!_relative_max_block_weights.empty());

    std::vector<BlockWeight> absolute_max_block_weights(_relative_max_block_weights.size());
    const NodeWeight total_node_weight = _graph_ptr->total_node_weight();
    std::transform(
        _relative_max_block_weights.begin(),
        _relative_max_block_weights.end(),
        absolute_max_block_weights.begin(),
        [total_node_weight](const double factor) { return std::ceil(factor * total_node_weight); }
    );
    _ctx.partition.setup(*_graph_ptr, std::move(absolute_max_block_weights));
  }

  KASSERT(
      (_min_epsilon > 0.0) + (!_absolute_min_block_weights.empty()) +
              (!_relative_min_block_weights.empty()) <=
          1,
      "unexpected state: min block weights must be cleared, or either configured via epsilon, "
      "absolute or relative weights"
  );

  if (_min_epsilon > 0.0) {
    _ctx.partition.setup_min_block_weights(_min_epsilon);
  } else if (!_absolute_min_block_weights.empty()) {
    _ctx.partition.setup_min_block_weights(_absolute_min_block_weights);
  } else if (!_relative_min_block_weights.empty()) {
    std::vector<BlockWeight> absolute_min_block_weights(_relative_min_block_weights.size());
    const NodeWeight total_node_weight = _graph_ptr->total_node_weight();
    std::transform(
        _relative_min_block_weights.begin(),
        _relative_min_block_weights.end(),
        absolute_min_block_weights.begin(),
        [total_node_weight](const double factor) { return std::ceil(factor * total_node_weight); }
    );
    _ctx.partition.setup_min_block_weights(std::move(absolute_min_block_weights));
  }

  _ctx.compression.setup(*_graph_ptr);
  _ctx.parallel.num_threads = _num_threads;

  // Initialize console output
  if (_output_level >= OutputLevel::APPLICATION) {
    std::cout << _ctx;
  }

  START_HEAP_PROFILER("Partitioning");
  START_TIMER("Partitioning");

  if (_graph_ptr->is_compressed()) {
    _graph_ptr->compressed_graph().set_degree_bucket_iteration(
        _ctx.node_ordering == NodeOrdering::DEGREE_BUCKETS
    );
  } else if (!_was_rearranged && _graph_ptr->is_csr()) {
    if (_ctx.node_ordering == NodeOrdering::DEGREE_BUCKETS && !_graph_ptr->sorted()) {
      CSRGraph &csr_graph = _graph_ptr->csr_graph();
      _graph_ptr = std::make_unique<Graph>(graph::rearrange_by_degree_buckets(csr_graph));
    }

    if (_ctx.edge_ordering == EdgeOrdering::COMPRESSION) {
      CSRGraph &csr_graph = _graph_ptr->csr_graph();
      graph::reorder_edges_by_compression(csr_graph);
    }

    _was_rearranged = true;
  }

  IsolatedNodes isolated_nodes(*_graph_ptr, _ctx.partition);

  // Cut off isolated nodes if the graph has been rearranged such that the isolated nodes are placed
  // at the end.
  if (_graph_ptr->sorted()) {
    const NodeID num_isolated_nodes = graph::count_isolated_nodes(*_graph_ptr);
    isolated_nodes.remove(num_isolated_nodes);

    cio::print_delimiter("Preprocessing");
    LOG << "Removed " << num_isolated_nodes << " isolated nodes";
    LOG << "  Remaining nodes:             " << _graph_ptr->n();
    LOG << "  Remaining total node weight: " << _graph_ptr->total_node_weight();
  }

  // Perform actual partitioning
  PartitionedGraph p_graph = [&] {
    auto partitioner = selection::create_partitioner(*_graph_ptr, _ctx);
    if (_output_level >= OutputLevel::DEBUG) {
      partitioner->enable_metrics_output();
    }
    PartitionedGraph p_graph = partitioner->partition();

    START_TIMER("Deallocation");
    partitioner.reset();
    STOP_TIMER();

    return p_graph;
  }();

  // Re-integrate isolated nodes that were cut off during preprocessing
  if (_graph_ptr->sorted()) {
    SCOPED_HEAP_PROFILER("Re-integrate isolated nodes");
    SCOPED_TIMER("Re-integrate isolated nodes");

    const NodeID count = isolated_nodes.restore();
    p_graph = graph::assign_isolated_nodes(std::move(p_graph), count, _ctx.partition);
  }

  STOP_TIMER();
  STOP_HEAP_PROFILER();

  START_TIMER("IO");
  reified(*_graph_ptr, [&](const auto &graph) {
    if (graph.permuted()) {
      tbb::parallel_for<NodeID>(0, graph.n(), [&](const NodeID u) {
        partition[u] = p_graph.block(graph.map_original_node(u));
      });
    } else {
      tbb::parallel_for<NodeID>(0, graph.n(), [&](const NodeID u) {
        partition[u] = p_graph.block(u);
      });
    }
  });
  STOP_TIMER();

  STOP_TIMER(); // stop root timer

  // All moves have finished. Read the labels directly in internal node order.
  const EdgeWeight final_cut = metrics::edge_cut(p_graph.graph(), p_graph.raw_partition());
  if (_output_level >= OutputLevel::APPLICATION) {
    print_statistics(
        _ctx, p_graph, final_cut, _max_timer_depth, _output_level >= OutputLevel::EXPERIMENT
    );
  }

#ifdef KAMINPAR_ENABLE_TIMERS
  GLOBAL_TIMER.reset();
#endif // KAMINPAR_ENABLE_TIMERS

  return final_cut;
} catch (...) {
#ifdef KAMINPAR_ENABLE_TIMERS
  // A failing stage can unwind past manually started timers.
  GLOBAL_TIMER.reset();
#endif
  throw;
}

void KaMinPar::validate_partition_parameters() {
  if (_graph_ptr == nullptr) {
    throw std::invalid_argument(
        "Call KaMinPar::borrow_and_mutate_graph() or KaMinPar::copy_graph() before calling "
        "KaMinPar::compute_partition()."
    );
  }

  if (_k == 0) {
    throw std::invalid_argument(
        "Call KaMinPar::set_k() before calling KaMinPar::compute_partition()."
    );
  }

  if (_epsilon == 0.0 && _absolute_max_block_weights.empty() &&
      _relative_max_block_weights.empty()) {
    throw std::invalid_argument(
        "Call KaMinPar::set_uniform_max_block_weights(), "
        "KaMinPar::set_absolute_max_block_weights() or KaMinPar::set_relative_max_block_weights() "
        "before calling KaMinPar::compute_partition()."
    );
  }
  if (!_absolute_max_block_weights.empty() &&
      _absolute_max_block_weights.size() != static_cast<std::size_t>(_k)) {
    throw std::invalid_argument(
        "Length of the span passed to KaMinPar::set_absolute_max_block_weights() does not match "
        "the number of blocks passed to KaMinPar::set_k()."
    );
  }
  if (!_relative_max_block_weights.empty() &&
      _relative_max_block_weights.size() != static_cast<std::size_t>(_k)) {
    throw std::invalid_argument(
        "Length of the span passed to KaMinPar::set_relative_max_block_weights() does not match "
        "the number of blocks passed to KaMinPar::set_k()."
    );
  }

  if (!_absolute_min_block_weights.empty() &&
      _absolute_min_block_weights.size() != static_cast<std::size_t>(_k)) {
    throw std::invalid_argument(
        "Length of the span passed to KaMinPar::set_absolute_min_block_weights() does not match "
        "the number of blocks passed to KaMinPar::set_k()."
    );
  }
  if (!_relative_min_block_weights.empty() &&
      _relative_min_block_weights.size() != static_cast<std::size_t>(_k)) {
    throw std::invalid_argument(
        "Length of the span passed to KaMinPar::set_relative_min_block_weights() does not match "
        "the number of blocks passed to KaMinPar::set_k()."
    );
  }
}

EdgeWeight KaMinPar::compute_partition(const BlockID k, std::span<BlockID> partition) {
  set_k(k);
  set_uniform_max_block_weights(kDefaultEpsilon);
  return compute_partition(partition);
}

EdgeWeight
KaMinPar::compute_partition(const BlockID k, const double epsilon, std::span<BlockID> partition) {
  set_k(k);
  set_uniform_max_block_weights(epsilon);
  return compute_partition(partition);
}

EdgeWeight KaMinPar::compute_partition(
    std::vector<BlockWeight> max_block_weights, std::span<BlockID> partition
) {
  set_k(static_cast<BlockID>(max_block_weights.size()));
  set_absolute_max_block_weights(max_block_weights);
  return compute_partition(partition);
}

EdgeWeight KaMinPar::compute_partition(
    std::vector<double> max_block_weight_factors, std::span<shm::BlockID> partition
) {
  set_k(static_cast<BlockID>(max_block_weight_factors.size()));
  set_relative_max_block_weights(max_block_weight_factors);
  return compute_partition(partition);
}

} // namespace kaminpar
