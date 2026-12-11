/*******************************************************************************
 * Utility functions for partitioning.
 *
 * @file:   partition_utils.h
 * @author: Daniel Seemaier
 * @date:   13.03.2023
 ******************************************************************************/
#pragma once

#include "kaminpar-shm/kaminpar.h"

namespace kaminpar::shm::partitioning {

/**
 * Given a block $0 <= B < k'$ of an intermediate partition with $k' < k$ blocks, this function
 * computes the number of blocks into which $B$ will be split for the final partition.
 *
 * Bisect both the current and final block counts recursively, giving the extra
 * block to the left child when a count is odd. Stop at a leaf of the current
 * partition; its remaining final blocks are the descendants of that leaf.
 *
 * @param block The block $B$ / the position of a node within its level.
 * @param current_k The number of blocks $k'$ in the intermediate partition / the size of the node's
 * level.
 * @param input_k The number of blocks $k$ in the final partition / the label of the root node.
 *
 * @return The number of blocks into which $B$ will be split for the final partition.
 */
BlockID compute_final_k(BlockID block, BlockID current_k, BlockID input_k);

BlockID compute_first_sub_block(BlockID block, BlockID current_k, BlockID input_k);
BlockID compute_first_invalid_sub_block(BlockID block, BlockID current_k, BlockID input_k);

// Compute smallest k_prime such that it is a power of 2 and n / k_prime <= C
BlockID compute_k_for_n(NodeID n, const Context &input_ctx);

std::size_t
compute_num_copies(const Context &input_ctx, NodeID n, bool converged, std::size_t num_threads);

int compute_num_threads_for_parallel_ip(const Context &input_ctx);

BlockID compute_next_k(BlockID current_k, const Context &input_ctx);

} // namespace kaminpar::shm::partitioning
