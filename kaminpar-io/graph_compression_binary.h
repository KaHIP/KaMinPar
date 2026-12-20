/*******************************************************************************
 * IO utilities for the compressed graph binary.
 *
 * @file:   graph_compression_binary.h
 * @author: Daniel Salwasser
 * @date:   12.12.2023
 ******************************************************************************/
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "kaminpar-shm/graph/compressed_graph.h"

namespace kaminpar::shm::io::compressed_binary {
//! Magic number to identify a compressed graph binary file.
// Refuse incompatible experimental payloads, including in older readers.
constexpr std::uint64_t kMagicNumber = [] {
  constexpr std::uint64_t base = 0x434F4D5052455353;
#if defined(KAMINPAR_COMPRESSION_ADAPTIVE)
  return base ^ 0x100;
#elif defined(KAMINPAR_COMPRESSION_ANCHOR)
  return base ^ 0x200;
#elif defined(KAMINPAR_COMPRESSION_PREFIX)
  return base ^ 0x400;
#else
  return base;
#endif
}();

void write(const std::string &filename, const CompressedGraph &graph);

[[nodiscard]] std::optional<Graph> read(const std::string &filename);

bool is_compressed(const std::string &filename);

} // namespace kaminpar::shm::io::compressed_binary
