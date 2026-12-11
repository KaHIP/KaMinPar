/*******************************************************************************
 * Utility functions for common operations used by partitioning schemes.
 *
 * @file:   helper.h
 * @author: Daniel Seemaier
 * @date:   21.09.2021
 ******************************************************************************/
#pragma once

#include <tbb/enumerable_thread_specific.h>

#include "kaminpar-shm/graph/subgraph_extractor.h"
#include "kaminpar-shm/initial_partitioning/initial_bipartitioner_worker_pool.h"
#include "kaminpar-shm/kaminpar.h"
#include "kaminpar-shm/metrics.h"

#include "kaminpar-common/assert.h"

namespace kaminpar::shm::partitioning {

PartitionContext create_kway_context(const Context &input_ctx, const PartitionedGraph &p_graph);

PartitionContext create_twoway_context(
    const PartitionContext &input_partition,
    bool use_adaptive_epsilon,
    BlockID current_block,
    BlockID current_k,
    const Graph &graph
);

using SubgraphMemoryEts = tbb::enumerable_thread_specific<graph::SubgraphMemory>;
using TemporarySubgraphMemoryEts = tbb::enumerable_thread_specific<graph::TemporarySubgraphMemory>;

/**
 * Peforms recursive bipartitioning on the blocks of `p_graph` to obtain a partition with
 * `desired_k` blocks.
 *
 * In contrast to the non-lazy version, this function does not extract all block-induced subgraphs
 * of `p_graph` in advance. Instead, it extracts the blocks one-by-one and immediately partitions
 * them.
 *
 * @param p_graph The partitioned graph of which the blocks will be recursively bipartitioned.
 * @param desired_k The number of blocks in the final partition.
 * @param input_ctx The input context, used to compute max block weights.
 * @param extraction_mem_pool_ets ...
 * @param tmp_extraction_mem_pool_ets ...
 * @param bipartitioner_pool The worker pool used to compute the bipartitions.
 * @param num_active_threads The number of currently active threads (in this replication branch of
 * deep multilevel).
 */
void extend_partition_lazy_extraction(
    PartitionedGraph &p_graph,
    BlockID desired_k,
    const Context &input_ctx,
    SubgraphMemoryEts &extraction_mem_pool_ets,
    TemporarySubgraphMemoryEts &tmp_extraction_mem_pool_ets,
    InitialBipartitionerWorkerPool &bipartitioner_pool,
    int num_active_threads
);

/**
 * @deprecated Use `extend_partition_lazy_extraction` instead.
 */
void extend_partition(
    PartitionedGraph &p_graph,
    BlockID desired_k,
    const Context &input_ctx,
    graph::SubgraphMemory &subgraph_memory,
    TemporarySubgraphMemoryEts &tmp_extraction_mem_pool_ets,
    InitialBipartitionerWorkerPool &bipartitioner_pool,
    int num_active_threads
);

/**
 * @deprecated Use `extend_partition_lazy_extraction` instead.
 */
void extend_partition(
    PartitionedGraph &p_graph,
    BlockID desired_k,
    const Context &input_ctx,
    TemporarySubgraphMemoryEts &tmp_extraction_mem_pool_ets,
    InitialBipartitionerWorkerPool &bipartitioner_pool,
    int num_active_threads
);

void extend_partition_recursive(
    const Graph &graph,
    StaticArray<BlockID> &partition,
    const BlockID current_rel_block,
    const BlockID current_abs_block,
    const BlockID num_subblocks,
    const BlockID current_k,
    const Context &input_ctx,
    const graph::SubgraphMemoryStartPosition position,
    graph::SubgraphMemory &subgraph_memory,
    graph::TemporarySubgraphMemory &tmp_extraction_mem_pool,
    InitialBipartitionerWorkerPool &bipartitioner_pool,
    BipartitionTimingInfo *timings = nullptr
);

void complete_partial_extend_partition(
    PartitionedGraph &p_graph,
    const Context &input_ctx,
    SubgraphMemoryEts &extraction_mem_pool_ets,
    TemporarySubgraphMemoryEts &tmp_extraction_mem_pool_ets,
    InitialBipartitionerWorkerPool &bipartitioner_pool
);

} // namespace kaminpar::shm::partitioning
