/*******************************************************************************
 * Deep multilevel graph partitioning scheme.
 *
 * @file:   deep_multilevel.cc
 * @author: Daniel Seemaier
 * @date:   21.09.2021
 ******************************************************************************/
#include "kaminpar-shm/partitioning/deep/deep_multilevel.h"

#include <algorithm>
#include <bit>
#include <utility>

#include <tbb/parallel_for.h>
#include <tbb/partitioner.h>
#include <tbb/task_arena.h>

#include "kaminpar-shm/coarsening/max_cluster_weights.h"
#include "kaminpar-shm/component_selection.h"
#include "kaminpar-shm/partitioning/catalog.h"
#include "kaminpar-shm/partitioning/debug.h"
#include "kaminpar-shm/partitioning/helper.h"
#include "kaminpar-shm/partitioning/partition_utils.h"

#include "kaminpar-common/console_io.h"
#include "kaminpar-common/heap_profiler.h"
#include "kaminpar-common/logger.h"
#include "kaminpar-common/math.h"
#include "kaminpar-common/timer.h"

namespace kaminpar::shm {

namespace {

SET_DEBUG(false);
constexpr static bool kDebugBlockWeights = false;

// Keep a power-of-two worker group on each graph until it is small enough to bipartition.
int num_replicas(
    const NodeID n, const NodeID contraction_limit, const bool converged, const int budget
) {
  const NodeID min_threads_per_copy = math::div_ceil(n, contraction_limit);
  if (converged || min_threads_per_copy <= 2) {
    return budget;
  }
  if (min_threads_per_copy > static_cast<NodeID>(budget)) {
    return 1;
  }
  return budget / std::bit_ceil(min_threads_per_copy);
}

} // namespace

using namespace partitioning;

DeepMultilevelPartitioner::DeepMultilevelPartitioner(
    const Graph &input_graph, const Context &input_ctx, const PreviousPartition *previous
)
    : _input_graph(input_graph),
      _input_ctx(input_ctx),
      _initial_strategy(selection::select_deep_initial_strategy(input_ctx, previous)),
      _current_p_ctx(input_ctx.partition),
      _coarsener(selection::create_coarsener(input_ctx)),
      _refiner(selection::create_refiner(input_ctx)),
      _bipartitioner_pool(
          _input_ctx.partition, _input_ctx.initial_partitioning, _input_ctx.parallel.num_threads > 1
      ) {
  _coarsener->initialize(&_input_graph);
  _refiner->set_output_level(Refiner::OutputLevel::INFO);
  _refiner->set_output_prefix("   ");
  if (previous != nullptr) {
    _coarsener->use_communities(previous->communities);
    _community_p_ctx = previous->context;
  }
}

PartitionedGraph DeepMultilevelPartitioner::partition() {
  cio::print_delimiter("Partitioning");

  if (_print_metrics) {
    _refiner->set_output_level(Refiner::OutputLevel::DEBUG);
    _refiner->set_output_prefix("    ");
  }

  DBGC(kDebugBlockWeights) << "Initial partition context:";
  DBGC(kDebugBlockWeights) << debug::describe_partition_context(_input_ctx.partition);

  return uncoarsen(initial_partition(coarsen()));
}

const Graph *DeepMultilevelPartitioner::coarsen() {
  SCOPED_HEAP_PROFILER("Coarsening");
  SCOPED_TIMER("Coarsening");

  const Graph *c_graph = &_input_graph;
  NodeID prev_c_graph_n = c_graph->n();
  EdgeID prev_c_graph_m = c_graph->m();
  NodeWeight prev_c_graph_total_node_weight = c_graph->total_node_weight();

  bool shrunk = true;
  bool search_subgraph_memory_size = true;

  LOG << "Input graph:";
  LOG << " Number of nodes: " << c_graph->n() << " | Number of edges: " << c_graph->m();
  LOG << " Maximum node weight: " << c_graph->max_node_weight();
  LOG;

  while (shrunk && c_graph->n() > initial_partitioning_threshold()) {
    SCOPED_HEAP_PROFILER("Level", std::to_string(_coarsener->level()));
    SCOPED_TIMER(_coarsener->empty() ? "Top level" : "Coarse levels");

    // If requested, dump graph before each coarsening step + after coarsening
    // converged. This way, we also have a dump of the (reordered) input graph,
    // which makes it easier to use the final partition (before reordering it).
    // We dump the coarsest graph in ::initial_partitioning().
    debug::dump_graph_hierarchy(*c_graph, _coarsener->level(), _input_ctx);

    // Store the size of the previous coarse graph, so that we can pre-allocate _subgraph_memory
    // if we need it for this graph (see below)
    prev_c_graph_n = c_graph->n();
    prev_c_graph_m = c_graph->m();
    prev_c_graph_total_node_weight = c_graph->total_node_weight();

    // Build next coarse graph
    shrunk = _coarsener->coarsen();
    c_graph = &_coarsener->current();

    // _subgraph_memory stores the block-induced subgraphs of the partitioned graph during recursive
    // bipartitioning
    // To avoid repeated allocation, we pre-allocate the memory during coarsening for the largest
    // coarse graph for which we still need recursive bipartitioning
    if (search_subgraph_memory_size &&
        partitioning::compute_k_for_n(c_graph->n(), _input_ctx) < _input_ctx.partition.k) {
      search_subgraph_memory_size = false;

      _subgraph_memory_n = prev_c_graph_n;
      _subgraph_memory_m = prev_c_graph_m;

      const bool toplevel = _coarsener->level() == 1;
      if (toplevel && !_input_graph.is_node_weighted()) {
        _subgraph_memory_n_weights = c_graph->n();
      } else {
        _subgraph_memory_n_weights = prev_c_graph_n;
      }

      if (toplevel && !_input_graph.is_edge_weighted()) {
        _subgraph_memory_m_weights = c_graph->m();
      } else {
        _subgraph_memory_m_weights = prev_c_graph_m;
      }
    }

    // Print some metrics for the coarse graphs
    DBG << "Using inferred epsilon: "
        << _current_p_ctx.infer_epsilon(prev_c_graph_total_node_weight);

    const NodeWeight max_cluster_weight = compute_max_cluster_weight<NodeWeight>(
        _input_ctx.coarsening, _input_ctx.partition, prev_c_graph_n, prev_c_graph_total_node_weight
    );
    LOG << "Coarsening -> Level " << _coarsener->level()
        << " [max cluster weight: " << max_cluster_weight << "]:";
    if (const std::string explanation = _coarsener->explain(); !explanation.empty()) {
      LOG << " " << explanation;
    }
    LOG << " Total edge weight:   " << static_cast<std::uint64_t>(c_graph->total_edge_weight());
    LOG << " Number of nodes:     " << c_graph->n() << " | Number of edges: " << c_graph->m();
    LOG << " Maximum node weight: " << c_graph->max_node_weight();
    LOG;
  }

  if (search_subgraph_memory_size) {
    _subgraph_memory_n = _subgraph_memory_n_weights = prev_c_graph_n;
    _subgraph_memory_m = _subgraph_memory_m_weights = prev_c_graph_m;
  }

  _coarsener->release_allocated_memory();

  if (shrunk) {
    LOG << "==> Coarsening terminated with less than " << initial_partitioning_threshold()
        << " nodes";
    LOG;
  } else {
    LOG << "==> Coarsening converged";
    LOG;
  }

  return c_graph;
}

NodeID DeepMultilevelPartitioner::initial_partitioning_threshold() {
  const auto mode = _input_ctx.partitioning.deep_initial_partitioning_mode;
  if (mode == DeepInitialPartitioningMode::ASYNCHRONOUS_PARALLEL) {
    return _input_ctx.parallel.num_threads * _input_ctx.coarsening.contraction_limit;
  } else if (mode == DeepInitialPartitioningMode::COMMUNITIES) {
    return _input_ctx.coarsening.contraction_limit * _community_p_ctx.k;
  } else { // Sequential: coarsen until n <= 2 * C
    return 2 * _input_ctx.coarsening.contraction_limit;
  }
}

PartitionedGraph DeepMultilevelPartitioner::initial_partition(const Graph *graph) {
  component::require_storage(_initial_strategy, graph->storage());
  SCOPED_HEAP_PROFILER("Initial partitioning");
  SCOPED_TIMER("Initial partitioning scheme");
  LOG << "Initial partitioning:";

  if (!_input_ctx.partitioning.use_lazy_subgraph_memory) {
    SCOPED_HEAP_PROFILER("SubgraphMemory resize");
    SCOPED_TIMER("Allocation");

    _subgraph_memory.weighted_resize(
        _subgraph_memory_n,
        _input_ctx.partition.k,
        _subgraph_memory_m,
        _subgraph_memory_n_weights,
        _subgraph_memory_m_weights
    );
  }

  // If requested, dump the coarsest graph to disk. Note that in the context of
  // deep multilevel, this is not actually the coarsest graph, but rather the
  // coarsest graph before splitting PEs and duplicating the graph.
  // Disable worker splitting with --p-deep-initial-partitioning-mode=sequential to obtain coarser
  // graphs.
  debug::dump_coarsest_graph(*graph, _input_ctx);
  debug::dump_graph_hierarchy(*graph, _coarsener->level(), _input_ctx);

  // Since timers are not multi-threaded, we disable them during (parallel)
  // initial partitioning.
  DISABLE_TIMERS();
  PartitionedGraph p_graph = (this->*_initial_strategy.partition)(graph);
  ENABLE_TIMERS();

  if (_input_ctx.partitioning.deep_initial_partitioning_mode ==
      DeepInitialPartitioningMode::COMMUNITIES) {
    _current_p_ctx = _community_p_ctx;
  } else {
    _current_p_ctx = create_kway_context(_input_ctx, p_graph);
  }

  DBGC(kDebugBlockWeights) << "Initial partition context:";
  DBGC(kDebugBlockWeights) << debug::describe_partition_state(p_graph, _current_p_ctx);

  // Print some metrics for the initial partition.
  LOG << " Number of blocks: " << p_graph.k();
  if (_print_metrics) {
    SCOPED_TIMER("Partition metrics");
    LOG << " Cut:              " << metrics::edge_cut(p_graph);
    LOG << " Imbalance:        " << metrics::imbalance(p_graph);
    LOG << " Feasible:         " << (metrics::is_feasible(p_graph, _current_p_ctx) ? "yes" : "no");
  }

  // If requested, dump the coarsest partition -- as noted above, this is not
  // actually the coarsest partition when using deep multilevel.
  debug::dump_coarsest_partition(p_graph, _input_ctx);
  debug::dump_partition_hierarchy(p_graph, _coarsener->level(), "post-refinement", _input_ctx);

  return p_graph;
}

PartitionedGraph DeepMultilevelPartitioner::sequential_initial_partition(const Graph *graph) {
  return _bipartitioner_pool.bipartition(graph, 0, 1, true);
}

PartitionedGraph DeepMultilevelPartitioner::replicated_initial_partition(const Graph *graph) {
  const int budget = math::floor2(
      static_cast<unsigned int>(
          _input_ctx.parallel.num_threads * _input_ctx.partitioning.deep_initial_partitioning_load
      )
  );
  auto p_graph = split_and_join(*graph, budget, false);
  _extraction_mem_pool_ets.clear();
  return p_graph;
}

PartitionedGraph DeepMultilevelPartitioner::split_and_join(
    const Graph &graph, const int budget, const bool converged
) {
  const int copies =
      num_replicas(graph.n(), _input_ctx.coarsening.contraction_limit, converged, budget);
  if (copies == 1) {
    return partition_replica(graph, budget);
  }

  const int threads_per_copy = budget / copies;
  struct Candidate {
    PartitionedGraph partition;
    std::pair<bool, EdgeWeight> score; // Prefer feasible partitions, then smaller cuts.
  };
  ScalableVector<Candidate> candidates(copies);
  // Give each ready replica its own stealable task, including when a branch forks into all leaves.
  tbb::parallel_for(
      0,
      copies,
      [&](const int i) {
        auto &candidate = candidates[i];
        candidate.partition = partition_replica(graph, threads_per_copy);
        const auto &p_graph = candidate.partition;
        const auto p_ctx = create_kway_context(_input_ctx, p_graph);
        const bool feasible =
            metrics::is_feasible(p_graph, p_ctx) &&
            (!p_ctx.has_min_block_weights() || metrics::is_min_balanced(p_graph, p_ctx));
        const EdgeWeight cut =
            threads_per_copy == 1 ? metrics::edge_cut_seq(p_graph) : metrics::edge_cut(p_graph);
        candidate.score = {!feasible, cut};
      },
      tbb::simple_partitioner{}
  );

  return std::move(std::ranges::min_element(candidates, {}, &Candidate::score)->partition);
}

PartitionedGraph
DeepMultilevelPartitioner::partition_replica(const Graph &graph, const int budget) {
  if (budget == 1) {
    return sequential_initial_partition(&graph);
  }

  // Size the coarsener and refiner for this branch, keeping the original balance constraints.
  Context ctx = _input_ctx;
  ctx.partition.n = graph.n();
  ctx.partition.m = graph.m();
  ctx.parallel.num_threads = budget;

  auto coarsener = selection::create_coarsener(ctx, _input_ctx.partition);
  coarsener->initialize(&graph);
  // A branch budget does not limit nested parallel loops in the shared arena.
  // Bound coarsening while siblings compete. Return to the parent arena before
  // descending so the next split and leaf trials can use idle workers.
  const int threads = _input_ctx.parallel.num_threads;
  const bool split = budget <= threads / 2 && threads <= tbb::this_task_arena::max_concurrency();
  const bool shrunk = split ? tbb::task_arena(budget).execute([&] { return coarsener->coarsen(); })
                            : coarsener->coarsen();
  auto p_graph = split_and_join(coarsener->current(), budget, !shrunk);
  p_graph = coarsener->uncoarsen(std::move(p_graph));

  const auto p_ctx = create_kway_context(_input_ctx, p_graph);
  auto refiner = selection::create_refiner(ctx);
  refiner->initialize(graph);
  refiner->refine(p_graph, p_ctx);

  const BlockID k_prime = std::min(
      _input_ctx.partition.k, std::max<BlockID>(compute_k_for_n(graph.n(), _input_ctx), budget)
  );
  if (p_graph.k() < k_prime) {
    if (_input_ctx.partitioning.use_lazy_subgraph_memory) {
      extend_partition_lazy_extraction(
          p_graph,
          k_prime,
          _input_ctx,
          _extraction_mem_pool_ets,
          _tmp_extraction_mem_pool_ets,
          _bipartitioner_pool,
          budget
      );
    } else {
      partitioning::extend_partition(
          p_graph, k_prime, _input_ctx, _tmp_extraction_mem_pool_ets, _bipartitioner_pool, budget
      );
    }
  }
  return p_graph;
}

StaticArray<BlockID> DeepMultilevelPartitioner::copy_coarsest_communities() {
  std::span<const NodeID> communities = _coarsener->current_communities();
  return {communities.begin(), communities.end()};
}

PartitionedGraph DeepMultilevelPartitioner::initial_partition_by_communities(const Graph *graph) {
  StaticArray<BlockID> partition = copy_coarsest_communities();
  KASSERT(partition.size() == graph->n());

  PartitionedGraph p_graph(*graph, static_cast<BlockID>(_community_p_ctx.k), std::move(partition));
  return p_graph;
}

PartitionedGraph DeepMultilevelPartitioner::uncoarsen(PartitionedGraph p_graph) {
  SCOPED_HEAP_PROFILER("Uncoarsening");
  SCOPED_TIMER("Uncoarsening");

  bool refined = false;
  while (!_coarsener->empty()) {
    SCOPED_HEAP_PROFILER("Level", std::to_string(_coarsener->level() - 1));
    SCOPED_TIMER(_coarsener->level() - 1 == 0 ? "Fine level" : "Coarse levels");

    LOG;
    LOG << "Uncoarsening -> Level " << (_coarsener->level() - 1);

    p_graph = _coarsener->uncoarsen(std::move(p_graph));
    _current_p_ctx = create_kway_context(_input_ctx, p_graph);

    LOG << " Number of nodes: " << p_graph.graph().n()
        << " | Number of edges: " << p_graph.graph().m();

    refine(p_graph);
    refined = true;

    const BlockID desired_k = partitioning::compute_k_for_n(p_graph.graph().n(), _input_ctx);
    if (p_graph.k() < desired_k) {
      extend_partition(p_graph, desired_k);
      refined = false;

      if (_input_ctx.partitioning.refine_after_extending_partition) {
        refine(p_graph);
        refined = true;
      }
    }
  }

  _current_p_ctx = create_kway_context(_input_ctx, p_graph);

  if (!refined || p_graph.k() < _input_ctx.partition.k) {
    SCOPED_HEAP_PROFILER("Toplevel");

    LOG;
    LOG << "Toplevel:";
    LOG << " Number of nodes: " << p_graph.graph().n()
        << " | Number of edges: " << p_graph.graph().m();

    if (!refined) {
      refine(p_graph);
    }
    if (p_graph.k() < _input_ctx.partition.k) {
      extend_partition(p_graph, _input_ctx.partition.k);
      refine(p_graph);
    }
  }

  return p_graph;
}

void DeepMultilevelPartitioner::refine(PartitionedGraph &p_graph) {
  SCOPED_HEAP_PROFILER("Refinement");
  SCOPED_TIMER("Refinement");

  if (_input_ctx.partitioning.restrict_vcycle_refinement && _community_p_ctx.k > 0) {
    // If we are not allowed to move nodes between communities, and we only have one block per
    // community, refinement is pointless
    if (p_graph.k() == _community_p_ctx.k) {
      return;
    }

    _refiner->set_communities(_coarsener->current_communities());
  }

  DBGC(kDebugBlockWeights) << "Partition context for refinement:";
  DBGC(kDebugBlockWeights) << debug::describe_partition_state(p_graph, _current_p_ctx);

  // If requested, dump the current partition to disk before refinement ...
  debug::dump_partition_hierarchy(p_graph, _coarsener->level(), "pre-refinement", _input_ctx);

  LOG << "  Running refinement on " << p_graph.k() << " blocks";
  _refiner->initialize(p_graph.graph());
  _refiner->refine(p_graph, _current_p_ctx);

  if (_print_metrics) {
    SCOPED_TIMER("Partition metrics");
    LOG << "   Cut:       " << metrics::edge_cut(p_graph);
    LOG << "   Imbalance: " << metrics::imbalance(p_graph);
    LOG << "   Feasible:  " << metrics::is_feasible(p_graph, _current_p_ctx);
  }

  // ... and dump it after refinement.
  debug::dump_partition_hierarchy(p_graph, _coarsener->level(), "post-refinement", _input_ctx);
}

void DeepMultilevelPartitioner::extend_partition(PartitionedGraph &p_graph, const BlockID k_prime) {
  SCOPED_HEAP_PROFILER("Extending partition");
  LOG << "  Extending partition from " << p_graph.k() << " blocks to " << k_prime << " blocks";

  DBG << "Partition state before extending partition from " << p_graph.k() << " to " << k_prime
      << " blocks:";
  DBG << debug::describe_partition_state(p_graph, _current_p_ctx);

  // If we are in a v-cycle, we might have a partition whose number of blocks is not a power of two
  // -- something on which the other extend_* functions rely. In this case, first "complete" the
  // current level of the recursion tree to obtain a power-of-two block count.
  if (_input_ctx.partitioning.deep_initial_partitioning_mode ==
      DeepInitialPartitioningMode::COMMUNITIES) {
    [[maybe_unused]] const BlockID extended_from = p_graph.k();
    partitioning::complete_partial_extend_partition(
        p_graph,
        _input_ctx,
        _extraction_mem_pool_ets,
        _tmp_extraction_mem_pool_ets,
        _bipartitioner_pool
    );
    _current_p_ctx = create_kway_context(_input_ctx, p_graph);
    DBG << "Partition state after completing partial partition extend from " << extended_from
        << " to " << p_graph.k() << " blocks:";
    DBG << debug::describe_partition_state(p_graph, _current_p_ctx);
  }

  if (_input_ctx.partitioning.use_lazy_subgraph_memory) {
    partitioning::extend_partition_lazy_extraction(
        p_graph,
        k_prime,
        _input_ctx,
        _extraction_mem_pool_ets,
        _tmp_extraction_mem_pool_ets,
        _bipartitioner_pool,
        _input_ctx.parallel.num_threads
    );
  } else {
    partitioning::extend_partition(
        p_graph,
        k_prime,
        _input_ctx,
        _subgraph_memory,
        _tmp_extraction_mem_pool_ets,
        _bipartitioner_pool,
        _input_ctx.parallel.num_threads
    );
  }

  // The finest level can still require a second extension to the requested block count.
  if (p_graph.k() == _input_ctx.partition.k) {
    SCOPED_TIMER("Deallocation");
    _subgraph_memory.free();
    _extraction_mem_pool_ets.clear();
    _tmp_extraction_mem_pool_ets.clear();
    _bipartitioner_pool.free();
  }

  if (_print_metrics) {
    SCOPED_TIMER("Partition metrics");
    LOG << "   Cut:       " << metrics::edge_cut(p_graph);
    LOG << "   Imbalance: " << metrics::imbalance(p_graph);
  }

  _current_p_ctx = create_kway_context(_input_ctx, p_graph);
  DBG << "Partition state after extending partition to " << k_prime << " blocks:";
  DBG << debug::describe_partition_state(p_graph, _current_p_ctx);
}

std::span<const DeepInitialStrategy> deep_initial_strategies() {
  using Mode = DeepInitialPartitioningMode;
  using Scheme = DeepMultilevelPartitioner;
  static constexpr DeepInitialStrategy strategies[] = {
      {.id = Mode::SEQUENTIAL,
       .name = "sequential",
       .capabilities =
           {.storage = component::Storage::ANY,
            .minimum_weights = component::MinimumWeights::SUPPORTED,
            .restricted_communities = false},
       .partition = &Scheme::sequential_initial_partition},
      {.id = Mode::ASYNCHRONOUS_PARALLEL,
       .name = "async-parallel",
       .capabilities =
           {.storage = component::Storage::ANY,
            .minimum_weights = component::MinimumWeights::SUPPORTED,
            .restricted_communities = false},
       .partition = &Scheme::replicated_initial_partition},
      {.id = Mode::COMMUNITIES,
       .name = "communities",
       .capabilities =
           {.storage = component::Storage::ANY,
            .minimum_weights = component::MinimumWeights::SUPPORTED,
            .restricted_communities = true},
       .partition = &Scheme::initial_partition_by_communities,
       .power_of_two_blocks_only = false,
       .requires_previous_partition = true},
  };
  return strategies;
}

constinit const PartitionerComponent deep_scheme{
    .id = PartitioningMode::DEEP,
    .name = "deep",
    .capabilities =
        {.storage = component::Storage::ANY,
         .minimum_weights = component::MinimumWeights::SUPPORTED,
         .restricted_communities = true},
    .power_of_two_blocks_only = false,
    .create = [](const Graph &graph,
                 const Context &ctx,
                 const PreviousPartition *previous) -> std::unique_ptr<Partitioner> {
      return std::make_unique<DeepMultilevelPartitioner>(graph, ctx, previous);
    },
};

} // namespace kaminpar::shm
