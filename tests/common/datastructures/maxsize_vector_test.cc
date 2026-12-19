#include <memory>
#include <stdexcept>

#include <gtest/gtest.h>

#include "kaminpar-common/datastructures/maxsize_vector.h"

namespace kaminpar {

TEST(MaxSizeVectorTest, GrowsSafelyToNonPowerOfTwoChunkLimit) {
  constexpr std::size_t limit = 766;
  using Allocator = MaxCapacityAllocator<unsigned>;
  EXPECT_EQ(std::allocator_traits<Allocator>::max_size(Allocator(limit)), limit);

  MaxSizeVector<unsigned> offsets(limit);
  for (unsigned i = 0; i < limit; ++i) {
    offsets.push_back(i);
  }
  ASSERT_EQ(offsets.size(), limit);
  EXPECT_THROW(offsets.reserve(limit + 1), std::length_error);
  for (unsigned i = 0; i < limit; ++i) {
    EXPECT_EQ(offsets[i], i);
  }
}

} // namespace kaminpar
