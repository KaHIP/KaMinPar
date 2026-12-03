/**
 * @file kaminpar-shm/partitioning/catalog.cc
 * @brief Registers the shared-memory partitioning schemes.
 */
#include "kaminpar-shm/partitioning/catalog.h"

namespace kaminpar::shm {

std::span<const PartitionerComponent> partitioner_components() {
  static const PartitionerComponent components[] = {
      deep_scheme,
      vcycle_scheme,
      rb_scheme,
      kway_scheme,
  };
  return components;
}

} // namespace kaminpar::shm
