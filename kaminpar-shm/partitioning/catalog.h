/**
 * @file kaminpar-shm/partitioning/catalog.h
 * @brief Declares shared-memory partitioning scheme descriptors and their construction
 *        interface.
 */
#pragma once

#include <memory>
#include <span>
#include <string_view>

#include "kaminpar-shm/kaminpar.h"

#include "kaminpar-common/component.h"

namespace kaminpar::shm {

class Partitioner;
struct PreviousPartition;

struct PartitionerComponent {
  PartitioningMode id;
  std::string_view name;
  component::Capabilities capabilities;
  bool power_of_two_blocks_only;
  std::unique_ptr<Partitioner> (*create)(const Graph &, const Context &, const PreviousPartition *);
};

extern const PartitionerComponent deep_scheme;
extern const PartitionerComponent vcycle_scheme;
extern const PartitionerComponent rb_scheme;
extern const PartitionerComponent kway_scheme;

std::span<const PartitionerComponent> partitioner_components();

} // namespace kaminpar::shm
