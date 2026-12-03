/**
 * @file kaminpar-shm/refinement/fm/parameters.h
 * @brief Groups the FM settings, partition bounds and thread count passed to k-way FM.
 */
#pragma once

#include "kaminpar-shm/kaminpar.h"

namespace kaminpar::shm {

struct FMParameters {
  const KwayFMRefinementContext &config;
  const PartitionContext &input_partition;
  int num_threads;
};

} // namespace kaminpar::shm
