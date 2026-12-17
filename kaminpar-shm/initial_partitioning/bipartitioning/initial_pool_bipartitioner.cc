/*******************************************************************************
 * Initial partitioner that uses a portfolio of initial partitioning algorithms.
 * Each algorithm runs multiple times. Algorithms that are unlikely to
 * beat the best partition found so far are executed less often than promising
 * candidates.
 *
 * @file:   initial_pool_bipartitioner.cc
 * @author: Daniel Seemaier
 * @date:   21.09.2021
 ******************************************************************************/
#include "kaminpar-shm/initial_partitioning/bipartitioning/initial_pool_bipartitioner.h"

#include <tbb/parallel_for.h>
#include <tbb/partitioner.h>
#include <tbb/task_arena.h>

#include "kaminpar-shm/component_selection.h"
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
      _bipartitioners(selection::create_initial_bipartitioners(pool_ctx)),
      _refiner(selection::create_initial_refiner(pool_ctx.refinement)) {
  _running_statistics.resize(_bipartitioners.size());
  _statistics.per_bipartitioner.resize(_bipartitioners.size());
}

void InitialPoolBipartitioner::set_num_repetitions(const int num_repetitions) {
  _num_repetitions = num_repetitions;
}

void InitialPoolBipartitioner::init(const Graph &graph, const PartitionContext &p_ctx) {
  if (!graph.is_csr()) {
    throw std::invalid_argument("The initial bipartitioner pool requires a CSR graph");
  }
  for (const auto &candidate : _bipartitioners) {
    component::require_capabilities(candidate.component, graph, p_ctx);
  }

  _graph = &graph;
  _p_ctx = &p_ctx;
  const CSRGraph &csr = graph.csr_graph();
  _refiner->init(csr);
  for (auto &candidate : _bipartitioners) {
    candidate.worker->init(csr, p_ctx);
  }

  if (_best.partition.size() < graph.n()) {
    _best.partition.resize(graph.n(), static_array::seq);
  }

  reset();
}

void InitialPoolBipartitioner::reset() {
  const std::size_t n = _bipartitioners.size();
  for (std::size_t i = 0; i < n; ++i) {
    _running_statistics[i].reset();
    _statistics.per_bipartitioner[i].reset();
  }

  _best.reset();
}

PartitionedGraph InitialPoolBipartitioner::bipartition(Workers *workers) {
  KASSERT(_best.partition.size() >= _graph->n());
  const int num_repetitions =
      std::clamp(_num_repetitions, _pool_ctx.min_num_repetitions, _pool_ctx.max_num_repetitions);

  const int independent =
      _pool_ctx.use_adaptive_bipartitioner_selection
          ? std::min(num_repetitions, _pool_ctx.min_num_non_adaptive_repetitions)
          : num_repetitions;
  // Only split expensive pools. A tiny contracted graph is cheaper to solve locally.
  constexpr EdgeID kMinArcsForParallelTrials = 1024;
  const auto &refiners = _pool_ctx.refinement.algorithms;
  const bool parallel = workers && independent > 1 && _bipartitioners.size() > 1 &&
                        _graph->m() >= kMinArcsForParallelTrials && refiners.size() == 1 &&
                        refiners.front() == InitialRefinementAlgorithm::TWOWAY_SIMPLE_FM &&
                        tbb::this_task_arena::max_concurrency() > 1;
  if (parallel) {
    // The parent can hold views into thread-local subgraph storage. While waiting it
    // must not steal an unrelated extraction that would reuse those buffers.
    tbb::this_task_arena::isolate([&] {
      run_parallel_trials(*workers, independent, num_repetitions);
    });
  } else {
    for (int round = 0; round < num_repetitions; ++round) {
      for (std::size_t i = 0; i < _bipartitioners.size(); ++i) {
        if (round < independent || likely_to_improve(i)) {
          evaluate(i, round, _current);
          record(_current, _best);
        }
      }
    }
  }

  finalize_statistics();
  if constexpr (kDebug) {
    print_statistics();
  }

  // The result borrows the winning buffers. Keep this pool alive and do not
  // reuse it until the caller has finished with the partition.
  StaticArray<BlockID> best_partition_view(_graph->n(), _best.partition.data());
  StaticArray<BlockWeight> best_block_weights_view(2, _best.weights.data());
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
  const double rhs = (mean - static_cast<double>(_best.cut)) / 2;
  return variance > rhs * rhs;
}

void InitialPoolBipartitioner::finalize_statistics() {
  for (std::size_t i = 0; i < _bipartitioners.size(); ++i) {
    const auto [mean, variance] = _running_statistics[i].get();
    _statistics.per_bipartitioner[i].cut_mean = mean;
    _statistics.per_bipartitioner[i].cut_variance = variance;
  }
  _statistics.best_cut = _best.cut;
  _statistics.best_feasible = _best.feasible;
  _statistics.best_imbalance = _best.imbalance;
  _statistics.best_bipartitioner = _best.algorithm;
}

void InitialPoolBipartitioner::print_statistics() {
  std::size_t num_runs_total = 0;

  for (std::size_t i = 0; i < _bipartitioners.size(); ++i) {
    const auto &stats = _statistics.per_bipartitioner[i];
    const std::size_t num_runs = stats.num_feasible_partitions + stats.num_infeasible_partitions;
    num_runs_total += num_runs;

    LOG << logger::CYAN << "- " << _bipartitioners[i].component.name;
    LOG << logger::CYAN << "  * num=" << num_runs                            //
        << " num_feasible_partitions=" << stats.num_feasible_partitions      //
        << " num_infeasible_partitions=" << stats.num_infeasible_partitions; //
    LOG << logger::CYAN << "  * cut_mean=" << stats.cut_mean
        << " cut_variance=" << stats.cut_variance
        << " cut_std_dev=" << std::sqrt(stats.cut_variance);
  }

  LOG << logger::CYAN << "Winner: " << _bipartitioners[_best.algorithm].component.name;
  LOG << logger::CYAN << " * cut=" << _best.cut << " imbalance=" << _best.imbalance
      << " feasible=" << _best.feasible;
  LOG << logger::CYAN << "# of runs: " << num_runs_total << " of "
      << _bipartitioners.size() *
             std::clamp(
                 _num_repetitions, _pool_ctx.min_num_repetitions, _pool_ctx.max_num_repetitions
             );
}

InitialPoolBipartitioner &
InitialPoolBipartitioner::prepare_worker(Workers &workers, const std::size_t i) const {
  // Keep the refiner, bipartitioner and their random streams on the executing thread.
  auto &worker = workers.local();
  worker._graph = _graph;
  worker._p_ctx = _p_ctx;
  worker._refiner->init(_graph->csr_graph());
  worker._bipartitioners[i].worker->init(_graph->csr_graph(), *_p_ctx);
  return worker;
}

void InitialPoolBipartitioner::run_parallel_trials(
    Workers &workers, const int independent, const int repetitions
) {
  _pending.resize(_bipartitioners.size());
  tbb::parallel_for(
      std::size_t{0},
      _pending.size(),
      [&](const std::size_t i) {
        auto &worker = prepare_worker(workers, i);
        // Each task is the sole writer of the statistics and best trial for its algorithm.
        _pending[i].reset();
        for (int round = 0; round < independent; ++round) {
          worker.evaluate(i, round, worker._current);
          record(worker._current, _pending[i]);
        }
      },
      tbb::simple_partitioner{}
  );
  for (auto &trial : _pending) {
    if (trial.score() < _best.score()) {
      std::swap(_best, trial);
    }
  }

  std::vector<std::size_t> active;
  if (independent < repetitions) {
    active.reserve(_pending.size());
  }
  for (int round = independent; round < repetitions; ++round) {
    active.clear();
    for (std::size_t i = 0; i < _pending.size(); ++i) {
      if (likely_to_improve(i)) {
        active.push_back(i);
      }
    }
    if (active.empty()) {
      break;
    }
    if (active.size() == 1) {
      evaluate(active.front(), round, _current);
      record(_current, _best);
      continue;
    }

    // Only feasible trials contribute to variance. Their mean is at least the best
    // feasible cut, so an improved incumbent can only shrink this round's active set.
    tbb::parallel_for(
        std::size_t{0},
        active.size(),
        [&](const std::size_t j) {
          const std::size_t i = active[j];
          prepare_worker(workers, i).evaluate(i, round, _pending[i]);
        },
        tbb::simple_partitioner{}
    );
    // Recheck in portfolio order. A pruned result must affect neither the winner
    // nor the statistics used to decide the next round.
    for (const std::size_t i : active) {
      if (likely_to_improve(i)) {
        record(_pending[i], _best);
      }
    }
  }
}

void InitialPoolBipartitioner::evaluate(const std::size_t i, const int round, Trial &trial) {
  DBG << "Running " << _bipartitioners[i].component.name << " on a graph with n=" << _graph->n()
      << " and m=" << _graph->m();

  if (trial.partition.size() < _graph->n()) {
    trial.partition.resize(_graph->n(), static_array::seq);
  }
  const auto weights = _bipartitioners[i].worker->bipartition(trial.partition.view());
  std::copy(weights.begin(), weights.end(), trial.weights.begin());
  PartitionedGraph p_graph(
      *_graph, 2, std::move(trial.partition), std::move(trial.weights), partitioned_graph::seq
  );
  _refiner->refine(p_graph, *_p_ctx);

  const auto cached_cut = _refiner->last_edge_cut();
  trial.cut = cached_cut ? *cached_cut : metrics::edge_cut_seq(p_graph);
  trial.imbalance = metrics::imbalance(p_graph);
  trial.feasible = metrics::is_feasible(p_graph, *_p_ctx);
  trial.round = round;
  trial.algorithm = i;
  trial.partition = p_graph.take_raw_partition();
  trial.weights = p_graph.take_raw_block_weights();
}

void InitialPoolBipartitioner::record(Trial &trial, Trial &best) {
  const std::size_t i = trial.algorithm;
  auto &stats = _statistics.per_bipartitioner[i];
  if (trial.feasible) {
    stats.cuts.push_back(trial.cut);
    ++stats.num_feasible_partitions;
    _running_statistics[i].update(static_cast<double>(trial.cut));
  } else {
    ++stats.num_infeasible_partitions;
  }

  if (trial.score() < best.score()) {
    std::swap(best, trial);
  }
}

} // namespace kaminpar::shm
