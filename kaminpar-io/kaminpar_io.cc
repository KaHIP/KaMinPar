/*******************************************************************************
 * IO utilities for the shared-memory partitioner.
 *
 * @file:   kaminpar-io.cc
 * @author: Daniel Seemaier
 * @date:   21.09.2021
 ******************************************************************************/
#include "kaminpar-io/kaminpar_io.h"

#include <fstream>
#include <numeric>
#include <optional>
#include <utility>

#include "kaminpar-io/compression_ordering.h"
#include "kaminpar-io/graph_compression_binary.h"
#include "kaminpar-io/metis_parser.h"
#include "kaminpar-io/parhip_parser.h"
#include "kaminpar-io/storage_selection.h"
#include "kaminpar-io/util/file_toker.h"

#include "kaminpar-shm/graph/compressed_graph_builder.h"

namespace kaminpar::shm::io {

std::optional<Graph> read_graph(
    const std::string &filename,
    const GraphFileFormat file_format,
    const bool compress,
    const NodeOrdering ordering
) try {
  switch (file_format) {
  case GraphFileFormat::METIS:
    return metis::read_graph(filename, compress, ordering);
  case GraphFileFormat::METIS_PARALLEL:
    return metis::read_graph(filename, compress, ordering, true);
  case GraphFileFormat::PARHIP:
    return parhip::read_graph(filename, compress, ordering);
  case GraphFileFormat::COMPRESSED:
    return compressed_binary::read(filename);
  default:
    return std::nullopt;
  }
} catch (const CompressedOffsetOverflow &) {
  return std::nullopt;
}

namespace {

CompressionOrder select_compression_order(const CSRGraph &csr) {
  return choose_compression_order(
      csr.n(),
      csr.m(),
      [&](const NodeID u) { return std::pair{csr.first_edge(u), csr.first_invalid_edge(u)}; },
      [&](const EdgeID e) { return csr.raw_edges()[e]; }
  );
}

Graph compress_csr_in_order(const CSRGraph &csr, const CompressionOrder order) {
  return compress_in_order(
      order,
      csr.raw_nodes(),
      [&](const EdgeID e) { return csr.raw_edges()[e]; },
      csr.raw_node_weights(),
      csr.is_edge_weighted(),
      [&](const EdgeID e) { return csr.edge_weight(e); },
      [&](const NodeID u) { __builtin_prefetch(csr.raw_nodes().data() + u, 0, 1); }
  );
}

} // namespace

std::optional<Graph> read_graph_auto(
    const std::string &filename,
    const GraphFileFormat format,
    const GraphStoragePolicy policy,
    CompressionOrder *used_order
) try {
  if (used_order) {
    *used_order = CompressionOrder::INPUT;
  }
  if (format == GraphFileFormat::COMPRESSED) {
    return compressed_binary::read(filename);
  }
  if (format == GraphFileFormat::PARHIP) {
    return parhip::read_graph_auto(filename, policy, used_order);
  }

  const bool require_compression = policy == GraphStoragePolicy::REQUIRE_COMPRESSION;
  // Sequential METIS can compress directly from the file in input order.
  // Parallel METIS already builds CSR, so sample and compress that same graph.
  std::optional<CompressionOrder> order;
  if (require_compression && format == GraphFileFormat::METIS) {
    order = metis::select_compression_order(filename);
    if (!order) {
      return std::nullopt;
    }
    if (*order == CompressionOrder::INPUT) {
      return read_graph(filename, format, true);
    }
  }

  auto graph = read_graph(filename, format);
  if (!graph) {
    return std::nullopt;
  }
  const auto &csr = graph->csr_graph();
  if (!order) {
    order = select_compression_order(csr);
  }
  if (*order != CompressionOrder::INPUT) {
    if (policy == GraphStoragePolicy::AUTOMATIC_WITH_DEGREE_BUCKET_FALLBACK &&
        use_degree_bucket_fallback(csr.n(), csr.m(), [&](NodeID u) { return csr.degree(u); })) {
      return graph;
    }
    try {
      auto result = compress_csr_in_order(csr, *order);
      if (used_order) {
        *used_order = *order;
      }
      return result;
    } catch (const CompressedOffsetOverflow &) {
      // The original numbering may have smaller encoded offsets.
    }
  }
  if (require_compression) {
    return parallel_compress(csr);
  }
  return graph;
} catch (const CompressedOffsetOverflow &) {
  return std::nullopt;
}

std::optional<Graph> read_compressed_graph(
    const std::string &filename, const GraphFileFormat format, const CompressionOrder order
) try {
  if (order == CompressionOrder::INPUT) {
    return read_graph(filename, format, true);
  }
  if (format == GraphFileFormat::PARHIP) {
    return parhip::read_compressed_graph(filename, order);
  }
  if (format != GraphFileFormat::METIS && format != GraphFileFormat::METIS_PARALLEL) {
    return std::nullopt;
  }
  auto graph = read_graph(filename, format);
  if (!graph) {
    return std::nullopt;
  }
  const auto &csr = graph->csr_graph();
  return compress_csr_in_order(csr, order);
} catch (const CompressedOffsetOverflow &) {
  return std::nullopt;
}

void write_graph(
    const std::string &filename, const GraphFileFormat file_format, const Graph &graph
) {
  switch (file_format) {
  case GraphFileFormat::METIS:
  case GraphFileFormat::METIS_PARALLEL:
    metis::write_graph(filename, graph);
    break;
  case GraphFileFormat::PARHIP:
    parhip::write_graph(filename, graph);
    break;
  case GraphFileFormat::COMPRESSED:
    if (graph.is_compressed()) {
      compressed_binary::write(filename, graph.compressed_graph());
    }
    break;
  }
}

void write_partition(const std::string &filename, const std::span<const BlockID> partition) {
  std::ofstream out(filename);
  for (const BlockID block : partition) {
    out << block << "\n";
  }
}

std::vector<BlockID> read_partition(const std::string &filename) {
  using namespace kaminpar::io;
  MappedFileToker toker(filename);

  std::vector<BlockID> partition;
  while (toker.valid_position()) {
    partition.push_back(toker.scan_uint());
    toker.consume_char('\n');
  }

  return {partition.begin(), partition.end()};
}

void write_block_sizes(
    const std::string &filename, const BlockID k, const std::span<const BlockID> partition
) {
  std::vector<NodeID> block_sizes(k, 0);
  for (const BlockID block : partition) {
    block_sizes[block]++;
  }

  std::ofstream out(filename);
  for (const BlockID block_size : block_sizes) {
    out << block_size << "\n";
  }
}

std::vector<BlockID> read_block_sizes(const std::string &filename) {
  using namespace kaminpar::io;
  MappedFileToker toker(filename);

  std::vector<NodeID> block_sizes;
  while (toker.valid_position()) {
    block_sizes.push_back(toker.scan_uint());
    toker.consume_char('\n');
  }

  const NodeID n = std::accumulate(block_sizes.begin(), block_sizes.end(), 0);

  std::vector<BlockID> partition(n);
  NodeID cur = 0;
  BlockID block = 0;

  for (const NodeID block_size : block_sizes) {
    std::fill(partition.begin() + cur, partition.begin() + cur + block_size, block);
    cur += block_size;
    ++block;
  }

  return partition;
}

void write_remapping(const std::string &filename, std::span<const NodeID> remapping) {
  std::ofstream out(filename);
  for (const NodeID new_id : remapping) {
    out << new_id << "\n";
  }
}

} // namespace kaminpar::shm::io
