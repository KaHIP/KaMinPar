/*******************************************************************************
 * IO utilities for the shared-memory partitioner.
 *
 * @file:   kaminpar_io.h
 * @author: Daniel Seemaier
 * @date:   21.09.2021
 ******************************************************************************/
#ifndef KAMINPAR_IO_H
#define KAMINPAR_IO_H

#include <optional>
#include <span>
#include <string>

#include <kaminpar.h>

namespace kaminpar::shm::io {

/*!
 * All graph file formats that can be parsed.
 */
enum class GraphFileFormat {
  METIS = 0,
  PARHIP = 1,
  COMPRESSED = 2,
  METIS_PARALLEL = 3,
};

/*!
 * Reads a graph that is either stored in METIS, ParHiP or compressed format.
 *
 * @param filename The name of the file to read.
 * @param file_format The format of the file used to store the graph.
 * @param ordering The node ordering of the graph to read.
 * @param compress Whether to compress the graph.
 * @return The graph that is stored in the file.
 */
[[nodiscard]] std::optional<Graph> read_graph(
    const std::string &filename,
    GraphFileFormat file_format,
    bool compress = false,
    NodeOrdering ordering = NodeOrdering::NATURAL
);

enum class CompressionOrder {
  INPUT,
  SHINGLE,
  BFS
};

enum class GraphStoragePolicy {
  AUTOMATIC,
  AUTOMATIC_WITH_DEGREE_BUCKET_FALLBACK,
  REQUIRE_COMPRESSION
};

/*! Sample the input and select a vertex order for compression. In automatic
 * mode, keep CSR when reordering is unlikely to pay off. The degree-bucket
 * fallback also keeps CSR for isolate-rich graphs dominated by hubs, allowing
 * the partitioner to retain its degree ordering. REQUIRE_COMPRESSION uses
 * input-order compression whenever reordering is skipped.
 *
 * A precompressed file is read directly. If supplied, used_order receives the
 * applied permutation (INPUT for CSR and already-compressed files).
 */
[[nodiscard]] std::optional<Graph> read_graph_auto(
    const std::string &filename,
    GraphFileFormat format,
    GraphStoragePolicy policy = GraphStoragePolicy::AUTOMATIC_WITH_DEGREE_BUCKET_FALLBACK,
    CompressionOrder *used_order = nullptr
);

/*! Compress a METIS or ParHIP graph in the selected vertex order. Shingle uses
 * the smallest input neighbor ID as its key, assuming randomly labeled input.
 * A reordered graph retains the original-to-compressed ID map for partition output.
 */
[[nodiscard]] std::optional<Graph>
read_compressed_graph(const std::string &filename, GraphFileFormat format, CompressionOrder order);

void write_graph(const std::string &filename, GraphFileFormat file_format, const Graph &graph);

std::vector<BlockID> read_partition(const std::string &filename);

void write_partition(const std::string &filename, std::span<const BlockID> partition);

std::vector<BlockID> read_block_sizes(const std::string &filename);

void write_block_sizes(const std::string &filename, BlockID k, std::span<const BlockID> partition);

void write_remapping(const std::string &filename, std::span<const NodeID> partition);

} // namespace kaminpar::shm::io

#endif
