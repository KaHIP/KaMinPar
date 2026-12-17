/*******************************************************************************
 * Initial partitioner that uses a portfolio of initial partitioning algorithms.
 * Each algorithm runs multiple times. Algorithms that are unlikely to
 * beat the best partition found so far are executed less often than promising
 * candidates.
 *
 * @file:   initial_pool_bipartitioner.h
 * @author: Daniel Seemaier
 * @date:   21.09.2021
 ******************************************************************************/
#pragma once

#include <algorithm>
#include <limits>
#include <memory>
#include <tuple>
#include <vector>

#include <tbb/enumerable_thread_specific.h>

#include "kaminpar-shm/component_selection.h"
#include "kaminpar-shm/context.h"
#include "kaminpar-shm/graph/csr_graph.h"
#include "kaminpar-shm/initial_partitioning/bipartitioning/initial_flat_bipartitioner.h"
#include "kaminpar-shm/initial_partitioning/refinement/initial_refiner.h"

#include "kaminpar-common/assert.h"

namespace kaminpar::shm {

class InitialPoolBipartitioner {
public:
  using Workers = tbb::enumerable_thread_specific<InitialPoolBipartitioner>;

  struct RunningVariance {
    [[nodiscard]] std::pair<double, double> get() const;
    void reset();
    void update(double value);

    std::size_t _count = 0;
    double _mean = 0.0;
    double _M2 = 0.0;
  };

  struct BipartitionerStatistics {
    void reset();

    std::vector<EdgeWeight> cuts;
    double cut_mean;
    double cut_variance;
    std::size_t num_feasible_partitions;
    std::size_t num_infeasible_partitions;
  };

  struct Statistics {
    std::vector<BipartitionerStatistics> per_bipartitioner;
    EdgeWeight best_cut;
    std::size_t best_bipartitioner;
    bool best_feasible;
    double best_imbalance;
    std::size_t num_balanced_partitions;
    std::size_t num_imbalanced_partitions;
  };

  InitialPoolBipartitioner(const InitialPoolPartitionerContext &pool_ctx, BlockID final_k = 2);

  void set_num_repetitions(int num_repetitions);

  void init(const Graph &graph, const PartitionContext &p_ctx);

  void reset();

  // Optional per-thread workers must use the same portfolio and refinement
  // configuration as this pool. The result always borrows this pool's buffers.
  PartitionedGraph bipartition(Workers *workers = nullptr);

  [[nodiscard]] const Statistics &statistics() const {
    return _statistics;
  }

private:
  struct Trial {
    StaticArray<BlockID> partition{0, static_array::small, static_array::seq};
    StaticArray<BlockWeight> weights{2, static_array::small, static_array::seq};
    EdgeWeight cut = std::numeric_limits<EdgeWeight>::max();
    double imbalance = std::numeric_limits<double>::max();
    bool feasible = false;
    int round = 0;
    std::size_t algorithm = 0;

    // Break ties by the order in which the sequential pool would have seen the trials.
    [[nodiscard]] auto score() const {
      return std::tuple{!feasible, cut, imbalance, round, algorithm};
    }

    void reset() {
      feasible = false;
      cut = std::numeric_limits<EdgeWeight>::max();
      imbalance = std::numeric_limits<double>::max();
    }
  };

  void run_parallel_trials(Workers &workers, int independent, int repetitions);

  InitialPoolBipartitioner &prepare_worker(Workers &workers, std::size_t i) const;

  void evaluate(std::size_t i, int round, Trial &trial);

  void record(Trial &trial, Trial &best);

  [[nodiscard]] bool likely_to_improve(std::size_t i) const;

  void finalize_statistics();

  void print_statistics();

  const Graph *_graph;
  const PartitionContext *_p_ctx;

  const InitialPoolPartitionerContext &_pool_ctx;
  const InitialPoolRepetitionLimits _limits;
  int _num_repetitions;

  Trial _best;
  Trial _current;
  std::vector<Trial> _pending;

  std::vector<InitialBipartitionerCandidate> _bipartitioners;

  std::unique_ptr<InitialRefiner> _refiner;

  std::vector<RunningVariance> _running_statistics{};
  Statistics _statistics{};
};

} // namespace kaminpar::shm
