/**
 * @file include/component_info.h
 * @brief Defines the graph storage, balance, and community restrictions of partitioning components.
 */
#pragma once

namespace kaminpar::component {

// A graph reports one concrete bit. A component accepts a set of bits or ANY.
enum class Storage : unsigned {
  CSR = 1u << 0,
  COMPRESSED = 1u << 1,
  ANY = ~0u, // Includes future graph representations.
};

[[nodiscard]] constexpr Storage operator|(const Storage lhs, const Storage rhs) {
  return static_cast<Storage>(static_cast<unsigned>(lhs) | static_cast<unsigned>(rhs));
}

enum class MinimumWeights {
  UNSUPPORTED,
  SUPPORTED
};

struct Capabilities {
  /// Graph representations accepted as input. Combine concrete formats with | or use Storage::ANY.
  Storage storage;

  /// Whether this stage can run with per-block lower weight bounds.
  MinimumWeights minimum_weights;

  /// Whether the stage can respect a supplied community assignment during partitioning.
  bool restricted_communities;

  [[nodiscard]] constexpr bool supports_storage(const Storage actual) const {
    return actual != Storage{} && (storage | actual) == storage;
  }
};

} // namespace kaminpar::component
