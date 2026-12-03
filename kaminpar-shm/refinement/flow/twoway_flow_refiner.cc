/*******************************************************************************
 * Two-way flow refiner.
 *
 * @file:   twoway_flow_refiner.cc
 * @author: Daniel Salwasser
 * @date:   10.04.2025
 ******************************************************************************/
#include "kaminpar-shm/refinement/flow/twoway_flow_refiner.h"

#include "kaminpar-shm/context.h"
#include "kaminpar-shm/refinement/catalog.h"

#include "kaminpar-common/heap_profiler.h"
#include "kaminpar-common/timer.h"

namespace kaminpar::shm {

TwowayFlowRefiner::TwowayFlowRefiner(
    const ParallelContext &par_ctx, const TwowayFlowRefinementContext &f_ctx
)
    : _par_ctx(par_ctx),
      _f_ctx(f_ctx),
      _sequential_scheduler(std::make_unique<SequentialActiveBlockScheduler>(par_ctx, f_ctx)),
      _parallel_scheduler(std::make_unique<ParallelActiveBlockScheduler>(f_ctx)) {}

std::string TwowayFlowRefiner::name() const {
  return "Two-Way Flow Refinement";
}

bool TwowayFlowRefiner::refine(PartitionedGraph &p_graph, const PartitionContext &p_ctx) {
  if (!flow_refiner_component.capabilities.supports_storage(p_graph.graph().storage())) {
    LOG_WARNING << "Two-way flow refinement requires CSR graph storage.";
    return false;
  }

  // The flow refiner works with PartitionedCSRGraph instead of PartitionedGraph.
  // Intead of copying the partition, use a view on it to access the partition.
  PartitionedCSRGraph p_csr_graph = p_graph.csr_view();
  return refine(p_csr_graph, as_concrete_graph<CSRGraph>(p_graph.graph()), p_ctx);
}

bool TwowayFlowRefiner::refine(
    PartitionedCSRGraph &p_graph, const CSRGraph &graph, const PartitionContext &p_ctx
) {
  SCOPED_TIMER("Two-Way Flow Refinement");
  SCOPED_HEAP_PROFILER("Two-Way Flow Refinement");

  if (_f_ctx.scheduler.parallel && _par_ctx.num_threads > 1 && p_ctx.k > 2) {
    return _parallel_scheduler->refine(p_graph, graph, p_ctx);
  } else {
    return _sequential_scheduler->refine(p_graph, graph, p_ctx);
  }
}

namespace {

template <typename Int>
std::string unlimited(Int value, const char *unlimited_str = "<unlimited>") {
  return value == std::numeric_limits<Int>::max() ? unlimited_str : std::to_string(value);
}

const char *yes_no(const bool value, const char *yes = "yes", const char *no = "no") {
  return value ? yes : no;
}

void print_config(const RefinementContext &r_ctx, std::ostream &out) {
  if (r_ctx.includes_algorithm(RefinementAlgorithm::TWOWAY_FLOW)) {
    out << "Two-way flow:\n";
    out << "  Min round improvement:      " << r_ctx.twoway_flow.min_round_improvement_factor
        << "\n";
    out << "  Max num rounds:             " << unlimited(r_ctx.twoway_flow.max_num_rounds) << "\n";
    out << "  Time limit:                 " << unlimited(r_ctx.twoway_flow.time_limit)
        << " minute(s)" << "\n";
    out << "  Sequential mode:            " << yes_no(r_ctx.twoway_flow.run_sequentially) << "\n";
    out << "  Free memory after round:    " << yes_no(r_ctx.twoway_flow.free_memory_after_round)
        << "\n";

    out << "  Scheduling:                 "
        << yes_no(r_ctx.twoway_flow.scheduler.parallel, "Parallel", "Sequential") << "\n";
    if (r_ctx.twoway_flow.scheduler.parallel) {
      out << "    Deterministic:            " << yes_no(r_ctx.twoway_flow.scheduler.deterministic)
          << "\n";
      out << "    Search multiplier:        "
          << r_ctx.twoway_flow.scheduler.parallel_search_multiplier << "\n";
    }

    out << "  Flow network construction:  " << "\n";
    out << "    Deterministic:            " << yes_no(r_ctx.twoway_flow.construction.deterministic)
        << "\n";
    out << "    Border region scaling:    "
        << r_ctx.twoway_flow.construction.border_region_scaling_factor << "\n";
    out << "    Max border distance:      " << r_ctx.twoway_flow.construction.max_border_distance
        << "\n";

    out << "  Flow cutter:                "
        << yes_no(r_ctx.twoway_flow.flow_cutter.use_whfc, "WHFC", "Built-in") << "\n";
    out << "    Deterministic piercing:   "
        << yes_no(r_ctx.twoway_flow.flow_cutter.piercing.deterministic) << "\n";
    out << "    Determine cut-distance:   "
        << yes_no(r_ctx.twoway_flow.flow_cutter.piercing.determine_distance_from_cut) << "\n";
    out << "    Fallback heuristic:       "
        << yes_no(r_ctx.twoway_flow.flow_cutter.piercing.fallback_heuristic) << "\n";
    out << "    Bulk piercing:            "
        << yes_no(r_ctx.twoway_flow.flow_cutter.piercing.bulk_piercing) << "\n";
    if (!r_ctx.twoway_flow.flow_cutter.use_whfc) {
      if (r_ctx.twoway_flow.flow_cutter.piercing.bulk_piercing) {
        out << "      Round threshold:        "
            << r_ctx.twoway_flow.flow_cutter.piercing.bulk_piercing_round_threshold << "\n";
        out << "      Shrinking factor:       "
            << r_ctx.twoway_flow.flow_cutter.piercing.bulk_piercing_shrinking_factor << "\n";
      }
      out << "    Global relabeling freq.:  "
          << r_ctx.twoway_flow.flow_cutter.flow.global_relabeling_frequency << "\n";
      out << "    Blocking relabel/push:    "
          << yes_no(r_ctx.twoway_flow.flow_cutter.flow.parallel_blocking_resolution) << "\n";
      out << "    Seq. discharge thresh.:   "
          << r_ctx.twoway_flow.flow_cutter.flow.sequential_discharge_threshold << "\n";
    }
  }
}

} // namespace

constinit const RefinerComponent flow_refiner_component{
    .id = RefinementAlgorithm::TWOWAY_FLOW,
    .name = "twoway-flow",
    .aliases = {},
    .capabilities = {component::Storage::CSR, component::MinimumWeights::SUPPORTED, false},
    .make = [](RefinerInputs inputs) -> std::unique_ptr<Refiner> {
      return std::make_unique<TwowayFlowRefiner>(inputs.parallel, inputs.config.twoway_flow);
    },
    .skip_unsupported_storage = true,
    .print_config = print_config,
};

} // namespace kaminpar::shm
