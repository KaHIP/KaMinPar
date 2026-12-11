/*******************************************************************************
 * Unsorted utility functions (@todo).
 *
 * @file:   utils.cc
 * @author: Daniel Seemaier
 * @date:   13.03.2023
 ******************************************************************************/
#include "kaminpar-shm/partitioning/partition_utils.h"

#include <algorithm>
#include <array>

#include "kaminpar-shm/kaminpar.h"

#include "kaminpar-common/assert.h"
#include "kaminpar-common/math.h"

namespace kaminpar::shm::partitioning {

namespace {

struct Descendants {
  BlockID first;
  BlockID count;
};

// Follow the same recursive bisections in the current and target partitions.
// A partial level can contain leaves at two different depths.
Descendants descendants(BlockID block, BlockID current_k, BlockID target_k) {
  BlockID first = 0;
  while (current_k > 1 && current_k != target_k) {
    const BlockID left = current_k - current_k / 2;
    const BlockID target_left = target_k - target_k / 2;
    if (block < left) {
      current_k = left;
      target_k = target_left;
    } else {
      block -= left;
      first += target_left;
      current_k /= 2;
      target_k /= 2;
    }
  }
  return current_k == target_k ? Descendants{first + block, 1} : Descendants{first, target_k};
}

} // namespace

BlockID compute_final_k(const BlockID block, const BlockID current_k, const BlockID input_k) {
  if (current_k == input_k) {
    return 1;
  }

  if (!math::is_power_of_2(current_k)) {
    return descendants(block, current_k, input_k).count;
  }

  // The level of the current block in the binary tree == log2(current_k)
  const BlockID level = math::floor_log2(current_k);

  // Within a level, each pair of labels l1, l2 satisfy |l1 - l2| <= 1, i.e., they differ by at most
  // one.
  // This is the smaller label of the level, i.e., the label is either base or base + 1.
  const BlockID base = input_k >> level;

  // This is the number of base + 1 labels of the level, all other have value base:
  const BlockID num_plus_one_blocks = input_k & ((BlockID{1} << level) - 1);

  // Reverse the bits of the block label, i.e., 0b0000'1010 -> 0b0000'0101 (leading zeroes are
  // discarded). This gives the order in which nodes have their labels "flipped" from base to
  // base + 1.
  static_assert(sizeof(BlockID) == 4);
  std::array<BlockID, 16> lut = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
  const std::int64_t reversed_block =
      static_cast<std::int64_t>(
          lut[(block & 0xF0'00'00'00) >> 28] | (lut[(block & 0x0F'00'00'00) >> 24] << 4) |
          (lut[(block & 0x00'F0'00'00) >> 20] << 8) | (lut[(block & 0x00'0F'00'00) >> 16] << 12) |
          (lut[(block & 0x00'00'F0'00) >> 12] << 16) | (lut[(block & 0x00'00'0F'00) >> 8] << 20) |
          (lut[(block & 0x00'00'00'F0) >> 4] << 24) | (lut[block & 0x00'00'00'0F] << 28)
      ) >>
      (32 - level);

  return base + (reversed_block < num_plus_one_blocks);
}

BlockID
compute_first_sub_block(const BlockID block, const BlockID current_k, const BlockID input_k) {
  return descendants(block, current_k, input_k).first;
}

BlockID compute_first_invalid_sub_block(
    const BlockID block, const BlockID current_k, const BlockID input_k
) {
  const auto [first, count] = descendants(block, current_k, input_k);
  return first + count;
}

BlockID compute_k_for_n(const NodeID n, const Context &input_ctx) {
  // Catch special case where log is negative:
  if (n < 2 * input_ctx.coarsening.contraction_limit) {
    return 2;
  }

  const BlockID k_prime = 1 << math::ceil_log2(n / input_ctx.coarsening.contraction_limit);
  return std::clamp<BlockID>(k_prime, 2, input_ctx.partition.k);
}

BlockID compute_next_k(const BlockID current_k, const Context &input_ctx) {
  return std::min<BlockID>(current_k * 2, input_ctx.partition.k);
}

} // namespace kaminpar::shm::partitioning
