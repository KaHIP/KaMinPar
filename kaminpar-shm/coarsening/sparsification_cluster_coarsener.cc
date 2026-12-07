/*******************************************************************************
 * Coarsens the graph by contracting clusters and sparsifying the coarse edges.
 *
 * @file:   sparsification_cluster_coarsener.cc
 * @author: Dominik Rosch, Daniel Seemaier
 * @date:   28.03.2025
 ******************************************************************************/
#include "kaminpar-shm/coarsening/sparsification_cluster_coarsener.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

#include "kaminpar-shm/coarsening/components.h"
#include "kaminpar-shm/coarsening/contraction/cluster_contraction.h"
#include "kaminpar-shm/coarsening/contraction/cluster_contraction_preprocessing.h"
#include "kaminpar-shm/coarsening/contraction/sparsification_cluster_contraction.h"
#include "kaminpar-shm/datastructures/graph.h"
#include "kaminpar-shm/factories.h"
#include "kaminpar-shm/kaminpar.h"

#include "kaminpar-common/assert.h"
#include "kaminpar-common/heap_profiler.h"
#include "kaminpar-common/logger.h"
#include "kaminpar-common/parallel/quickselect.h"
#include "kaminpar-common/random.h"
#include "kaminpar-common/timer.h"

namespace kaminpar::shm {

namespace {

SET_DEBUG(false);

double edge_sample(const NodeID u, const NodeID v, const std::uint64_t seed) {
  std::uint64_t hash = ((static_cast<std::uint64_t>(std::max(u, v)) << 32) | std::min(u, v)) + seed;
  hash ^= hash >> 33;
  hash *= 0xff51afd7ed558ccdULL;
  hash ^= hash >> 33;
  hash *= 0xc4ceb9fe1a85ec53ULL;
  hash ^= hash >> 33;

  constexpr auto max_sample = std::numeric_limits<std::uint32_t>::max();
  return static_cast<double>(hash & max_sample) / max_sample;
}

} // namespace

SparsificationClusterCoarsener::SparsificationClusterCoarsener(
    const CoarseningContext &config,
    const PartitionContext &p_ctx,
    int num_threads,
    std::unique_ptr<Clusterer> clusterer
)
    : AbstractClusterCoarsener(config, p_ctx, num_threads, std::move(clusterer)),
      _s_ctx(config.sparsification_clustering) {}

EdgeID SparsificationClusterCoarsener::sparsification_target(
    const EdgeID old_m, const NodeID old_n, const EdgeID new_n
) const {
  const double target = std::min(
      _s_ctx.edge_target_factor * old_m, _s_ctx.density_target_factor * old_m / old_n * new_n
  );
  return target < old_m ? static_cast<EdgeID>(target) : old_m;
}

bool SparsificationClusterCoarsener::coarsen() {
  SCOPED_HEAP_PROFILER("Level", std::to_string(_hierarchy.size()));
  SCOPED_TIMER("Level", std::to_string(_hierarchy.size()));

  START_HEAP_PROFILER("Allocation");
  StaticArray<NodeID> clustering(current().n(), static_array::noinit);
  STOP_HEAP_PROFILER();

  const bool free_allocated_memory = !keep_allocated_memory();
  const NodeID prev_n = current().n();

  compute_clustering_for_current_graph(clustering);

  START_HEAP_PROFILER("Contract graph");
  auto coarsened = TIMED_SCOPE("Contract graph") {
    return contract_clustering(
        current(), std::move(clustering), _c_ctx.contraction, _contraction_m_ctx
    );
  };
  KASSERT(coarsened->get().m() % 2 == 0u, "graph should be undirected", assert::always);

  const EdgeID target_sparsified_m = [&] {
    if (_hierarchy.empty()) {
      return sparsification_target(_input_graph->m(), _input_graph->n(), coarsened->get().n());
    } else {
      return sparsification_target(
          _hierarchy.back()->get().m(), _hierarchy.back()->get().n(), coarsened->get().n()
      );
    }
  }();
  const EdgeID unsparsified_m = coarsened->get().m();

  DBG << "Sparsify from " << unsparsified_m << " to " << target_sparsified_m
      << " edges, but only if the factor is >=" << _s_ctx.laziness_factor;

  if (unsparsified_m > _s_ctx.laziness_factor * target_sparsified_m) {
    using namespace contraction;

    auto &csr = as_concrete_graph<CSRGraph>(coarsened->get());
    const NodeID c_n = csr.n();
    const EdgeWeight total_edge_weight = csr.total_edge_weight();
    const bool use_weighted_uniform =
        _s_ctx.algorithm == SparsificationAlgorithm::WEIGHTED_UNIFORM_RANDOM_SAMPLING;
    StaticArray<EdgeWeight> c_edge_weights;
    if (!use_weighted_uniform) {
      c_edge_weights = csr.take_raw_edge_weights();
    }

    auto *coarsened_impl = dynamic_cast<CoarseGraphImpl *>(coarsened.get());
    StaticArray<NodeID> mapping = std::move(coarsened_impl->get_mapping());
    // Keep only the data that the sampler needs from the unsparsified graph.
    coarsened.reset();

    // The first contraction may have remapped clusters.
    fill_cluster_buckets(
        c_n, current(), mapping, _contraction_m_ctx.buckets_index, _contraction_m_ctx.buckets
    );

    auto sparsified = [&] {
      SCOPED_TIMER("Sparsification");
      if (use_weighted_uniform) {
        return recontract_with_weighted_uniform_sampling(
            c_n, total_edge_weight, std::move(mapping), target_sparsified_m
        );
      }
      return recontract_with_threshold_sparsification(
          c_n, unsparsified_m, std::move(c_edge_weights), std::move(mapping), target_sparsified_m
      );
    }();

    _prev_sparsification_target_m = target_sparsified_m;
    _prev_sparsified_m = sparsified->get().m();
    _prev_unsparsified_m = unsparsified_m;

    DBG << "Sparsified from " << unsparsified_m << " to " << _prev_sparsified_m
        << " edges (target: " << target_sparsified_m << ")";

    _hierarchy.push_back(std::move(sparsified));
  } else {
    DBG << "Coarse graph does not require sparsification";
    _hierarchy.push_back(std::move(coarsened));
  }
  STOP_HEAP_PROFILER();

  const NodeID next_n = current().n();
  const bool converged = (1.0 - 1.0 * next_n / prev_n) <= _c_ctx.convergence_threshold;

  if (free_allocated_memory) {
    _contraction_m_ctx.buckets.free();
    _contraction_m_ctx.buckets_index.free();
    _contraction_m_ctx.all_buffered_nodes.free();
  }

  return !converged;
}

std::unique_ptr<CoarseGraph>
SparsificationClusterCoarsener::recontract_with_threshold_sparsification(
    const NodeID c_n,
    const EdgeID c_m,
    StaticArray<EdgeWeight> c_edge_weights,
    StaticArray<NodeID> mapping,
    const EdgeID target_m
) {
  if (target_m < 2) {
    return contract_and_sparsify_clustering(
        as_concrete_graph<CSRGraph>(current()),
        std::move(mapping),
        c_n,
        [](NodeID, EdgeWeight, NodeID) -> std::optional<EdgeWeight> { return std::nullopt; },
        _c_ctx.contraction,
        _contraction_m_ctx
    );
  }

  const QuickselectResult<EdgeWeight> threshold = TIMED_SCOPE("Threshold selection") {
    return quickselect_k_smallest<EdgeWeight>(
        c_m - target_m + 1, c_edge_weights.begin(), c_edge_weights.end()
    );
  };

  // We do not need them any longer, so free them now to reduce peak memory
  c_edge_weights.free();

  const EdgeWeight threshold_weight = threshold.value;
  const EdgeID number_of_elements_larger =
      c_m - threshold.number_of_elements_equal - threshold.number_of_elements_smaller;
  KASSERT(number_of_elements_larger <= target_m, "quickselect failed", assert::always);

  const EdgeID number_of_equal_elements_to_include = target_m - number_of_elements_larger;
  const double threshold_probability =
      1.0 * number_of_equal_elements_to_include / threshold.number_of_elements_equal;

  DBG << "Threshold weight: " << threshold_weight;
  DBG << "Threshold probability: " << threshold_probability;

  const std::size_t seed =
      Random::instance().random_index(0, std::numeric_limits<std::size_t>::max());

  auto sample_edge =
      [&](const NodeID u, const EdgeWeight w, const NodeID v) -> std::optional<EdgeWeight> {
    if (w > threshold_weight ||
        (w == threshold_weight && edge_sample(u, v, seed) < threshold_probability)) {
      return w;
    }
    return std::nullopt;
  };

  return contract_and_sparsify_clustering(
      as_concrete_graph<CSRGraph>(current()),
      std::move(mapping),
      c_n,
      sample_edge,
      _c_ctx.contraction,
      _contraction_m_ctx
  );
}

std::unique_ptr<CoarseGraph>
SparsificationClusterCoarsener::recontract_with_weighted_uniform_sampling(
    const NodeID c_n,
    const EdgeWeight total_edge_weight,
    StaticArray<NodeID> mapping,
    const EdgeID target_m
) {
  // Both the target and total weight count both orientations of each undirected edge.
  const double probability_factor =
      total_edge_weight > 0 ? static_cast<double>(target_m) / total_edge_weight : 0.0;
  const std::size_t seed =
      Random::instance().random_index(0, std::numeric_limits<std::size_t>::max());

  auto sample_edge =
      [&](const NodeID u, const EdgeWeight w, const NodeID v) -> std::optional<EdgeWeight> {
    const double expected_weight = probability_factor * w;
    if (expected_weight >= 1.0) {
      const double rounded_weight = std::round(expected_weight);
      constexpr EdgeWeight max_weight = std::numeric_limits<EdgeWeight>::max();
      return rounded_weight < static_cast<double>(max_weight)
                 ? static_cast<EdgeWeight>(rounded_weight)
                 : max_weight;
    }
    if (edge_sample(u, v, seed) < expected_weight) {
      return 1;
    }
    return std::nullopt;
  };

  return contract_and_sparsify_clustering(
      as_concrete_graph<CSRGraph>(current()),
      std::move(mapping),
      c_n,
      sample_edge,
      _c_ctx.contraction,
      _contraction_m_ctx
  );
}

std::string SparsificationClusterCoarsener::explain() {
  std::stringstream ss;
  ss << "Sparsified from " << _prev_unsparsified_m << " to " << _prev_sparsified_m
     << " edges (target: " << _prev_sparsification_target_m << ")";
  return ss.str();
}

constinit const CoarseningComponent sparsification_cluster_coarsener_component{
    .id = CoarseningAlgorithm::SPARSIFICATION_CLUSTERING,
    .name = "sparsification-clustering",
    .aliases = {},
    .capabilities =
        {
            .storage = component::Storage::CSR,
            .minimum_weights = component::MinimumWeights::SUPPORTED,
            .restricted_communities = false,
        },
    .make = factory::make_cluster_coarsener<SparsificationClusterCoarsener>,
};

} // namespace kaminpar::shm
