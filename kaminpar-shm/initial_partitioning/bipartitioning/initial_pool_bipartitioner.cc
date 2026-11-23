/*******************************************************************************
 * Initial partitioner that uses a portfolio of initial partitioning algorithms.
 * Each graphutils is repeated multiple times. Algorithms that are unlikely to
 * beat the best partition found so far are executed less often than promising
 * candidates.
 *
 * @file:   initial_pool_bipartitioner.cc
 * @author: Daniel Seemaier
 * @date:   21.09.2021
 ******************************************************************************/
#include "kaminpar-shm/initial_partitioning/bipartitioning/initial_pool_bipartitioner.h"

#include "kaminpar-shm/initial_partitioning/bipartitioning/catalog.h"
#include "kaminpar-shm/metrics.h"

#include "kaminpar-common/assert.h"
#include "kaminpar-common/logger.h"

namespace kaminpar::shm {

namespace {

SET_DEBUG(false);

}

std::pair<double, double> InitialPoolBipartitioner::RunningVariance::get() const {
  if (_count == 0) {
    return {std::numeric_limits<double>::max(), 0.0};
  } else if (_count < 2) {
    return {_mean, 0.0};
  } else {
    return {_mean, _M2 / _count};
  }
}

void InitialPoolBipartitioner::RunningVariance::reset() {
  _mean = 0.0;
  _count = 0;
  _M2 = 0.0;
}

void InitialPoolBipartitioner::RunningVariance::update(const double value) {
  ++_count;
  double delta = value - _mean;
  _mean += delta / _count;
  double delta2 = value - _mean;
  _M2 += delta * delta2;
}

void InitialPoolBipartitioner::BipartitionerStatistics::reset() {
  cuts.clear();
  cut_mean = 0;
  cut_variance = 0;
  num_feasible_partitions = 0;
  num_infeasible_partitions = 0;
}

InitialPoolBipartitioner::InitialPoolBipartitioner(const InitialPoolPartitionerContext &pool_ctx)
    : _pool_ctx(pool_ctx),
      _refiner(create_initial_refiner(pool_ctx.refinement)) {
  const auto entries = initial_bipartitioner_components();
  for (const auto algorithm : selected_initial_bipartitioners(pool_ctx)) {
    const auto &entry = component::lookup(entries, algorithm);
    if (std::find(_bipartitioner_names.begin(), _bipartitioner_names.end(), entry.name) !=
        _bipartitioner_names.end()) {
      throw std::invalid_argument("Duplicate initial bipartitioner: " + std::string(entry.name));
    }
    _bipartitioners.push_back(entry.create(pool_ctx));
    _bipartitioner_names.push_back(entry.name);
  }
  if (_bipartitioners.empty()) {
    throw std::invalid_argument("The initial bipartitioner pool needs at least one algorithm");
  }

  _running_statistics.resize(_bipartitioners.size());
  _statistics.per_bipartitioner.resize(_bipartitioners.size());
}

void InitialPoolBipartitioner::set_num_repetitions(const int num_repetitions) {
  _num_repetitions = num_repetitions;
}

void InitialPoolBipartitioner::init(const Graph &graph, const PartitionContext &p_ctx) {
  _graph = &graph;
  _p_ctx = &p_ctx;

  const CSRGraph &csr = graph.csr_graph();
  _refiner->init(csr);
  for (auto &bipartitioner : _bipartitioners) {
    bipartitioner->init(csr, *_p_ctx);
  }

  if (_current_partition.size() < _graph->n()) {
    _current_partition.resize(_graph->n(), static_array::seq);
  }
  if (_best_partition.size() < _graph->n()) {
    _best_partition.resize(_graph->n(), static_array::seq);
  }

  reset();
}

void InitialPoolBipartitioner::reset() {
  const std::size_t n = _bipartitioners.size();
  for (std::size_t i = 0; i < n; ++i) {
    _running_statistics[i].reset();
    _statistics.per_bipartitioner[i].reset();
  }

  _best_feasible = false;
  _best_cut = std::numeric_limits<EdgeWeight>::max();
  _best_imbalance = 0.0;
}

PartitionedGraph InitialPoolBipartitioner::bipartition() {
  KASSERT(_current_partition.size() >= _graph->n());
  KASSERT(_best_partition.size() >= _graph->n());

  // Only perform more repetitions with bipartitioners that are somewhat
  // likely to find a better partition than the current one ...

  const int num_repetitions =
      std::clamp(_num_repetitions, _pool_ctx.min_num_repetitions, _pool_ctx.max_num_repetitions);

  for (int repetition = 0; repetition < num_repetitions; ++repetition) {
    for (std::size_t i = 0; i < _bipartitioners.size(); ++i) {
      if (repetition < _pool_ctx.min_num_non_adaptive_repetitions ||
          !_pool_ctx.use_adaptive_bipartitioner_selection || likely_to_improve(i)) {
        run_bipartitioner(i);
      }
    }
  }

  finalize_statistics();
  if constexpr (kDebug) {
    print_statistics();
  }

  // To avoid copying the partition / block weights, we create non-owning views of
  // our cached data structures; this assumes a lot about the calling code and is
  // a bit dangerous, but yolo.
  //
  // (a) the lifespan of this object must be exceed the lifespan of the partitioned
  // graph
  // (b) this partitioner may not be used until the partitioned graph is destroyed
  //
  // @todo un-yolo-fy this
  StaticArray<BlockID> best_partition_view(_graph->n(), _best_partition.data());
  StaticArray<BlockWeight> best_block_weights_view(2, _best_block_weights.data());
  return {
      *_graph,
      2,
      std::move(best_partition_view),
      std::move(best_block_weights_view),
      partitioned_graph::seq
  };
}

bool InitialPoolBipartitioner::likely_to_improve(const std::size_t i) const {
  const auto [mean, variance] = _running_statistics[i].get();
  const double rhs = (mean - static_cast<double>(_best_cut)) / 2;
  return variance > rhs * rhs;
}

void InitialPoolBipartitioner::finalize_statistics() {
  for (std::size_t i = 0; i < _bipartitioners.size(); ++i) {
    const auto [mean, variance] = _running_statistics[i].get();
    _statistics.per_bipartitioner[i].cut_mean = mean;
    _statistics.per_bipartitioner[i].cut_variance = variance;
  }
  _statistics.best_cut = _best_cut;
  _statistics.best_feasible = _best_feasible;
  _statistics.best_imbalance = _best_imbalance;
  _statistics.best_bipartitioner = _best_bipartitioner;
}

void InitialPoolBipartitioner::print_statistics() {
  std::size_t num_runs_total = 0;

  for (std::size_t i = 0; i < _bipartitioners.size(); ++i) {
    const auto &stats = _statistics.per_bipartitioner[i];
    const std::size_t num_runs = stats.num_feasible_partitions + stats.num_infeasible_partitions;
    num_runs_total += num_runs;

    LOG << logger::CYAN << "- " << _bipartitioner_names[i];
    LOG << logger::CYAN << "  * num=" << num_runs                            //
        << " num_feasible_partitions=" << stats.num_feasible_partitions      //
        << " num_infeasible_partitions=" << stats.num_infeasible_partitions; //
    LOG << logger::CYAN << "  * cut_mean=" << stats.cut_mean
        << " cut_variance=" << stats.cut_variance
        << " cut_std_dev=" << std::sqrt(stats.cut_variance);
  }

  LOG << logger::CYAN << "Winner: " << _bipartitioner_names[_best_bipartitioner];
  LOG << logger::CYAN << " * cut=" << _best_cut << " imbalance=" << _best_imbalance
      << " feasible=" << _best_feasible;
  LOG << logger::CYAN << "# of runs: " << num_runs_total << " of "
      << _bipartitioners.size() *
             std::clamp(
                 _num_repetitions, _pool_ctx.min_num_repetitions, _pool_ctx.max_num_repetitions
             );
}

void InitialPoolBipartitioner::run_bipartitioner(const std::size_t i) {
  DBG << "Running " << _bipartitioner_names[i] << " on a graph with n=" << _graph->n()
      << " and m=" << _graph->m();

  const auto weights = _bipartitioners[i]->bipartition(_current_partition.view());
  std::copy(weights.begin(), weights.end(), _current_block_weights.begin());
  PartitionedGraph p_graph(
      *_graph,
      2,
      std::move(_current_partition),
      std::move(_current_block_weights),
      partitioned_graph::seq
  );
  _refiner->refine(p_graph, *_p_ctx);

  const auto cached_cut = _refiner->last_edge_cut();
  const EdgeWeight current_cut = cached_cut ? *cached_cut : metrics::edge_cut_seq(p_graph);
  const double current_imbalance = metrics::imbalance(p_graph);
  const bool current_feasible = metrics::is_feasible(p_graph, *_p_ctx);

  _current_partition = p_graph.take_raw_partition();
  _current_block_weights = p_graph.take_raw_block_weights();

  // If the bipartition is feasible, track its stats
  if (current_feasible) {
    _statistics.per_bipartitioner[i].cuts.push_back(current_cut);
    ++_statistics.per_bipartitioner[i].num_feasible_partitions;
    _running_statistics[i].update(static_cast<double>(current_cut));
  } else {
    ++_statistics.per_bipartitioner[i].num_infeasible_partitions;
  };

  // Consider best if it is feasible or the best partition is infeasible
  if (_best_feasible <= current_feasible &&
      (_best_feasible < current_feasible || current_cut < _best_cut ||
       (current_cut == _best_cut && current_imbalance < _best_imbalance))) {
    _best_cut = current_cut;
    _best_imbalance = current_imbalance;
    _best_feasible = current_feasible;

    // ... the other _statistics.best_* are set during finalization
    _best_bipartitioner = i;

    std::swap(_current_partition, _best_partition);
    std::swap(_current_block_weights, _best_block_weights);
  }
}

} // namespace kaminpar::shm
