/*******************************************************************************
 * Sequential and parallel ParHiP parser.
 *
 * @file:   parhip_parser.h
 * @author: Daniel Salwasser
 * @date:   15.02.2024
 ******************************************************************************/
#pragma once

#include <optional>
#include <string>

#include "kaminpar-io/kaminpar_io.h"

namespace kaminpar::shm::io::parhip {

[[nodiscard]] std::optional<Graph> read_graph(
    const std::string &filename,
    bool compress = false,
    NodeOrdering ordering = NodeOrdering::NATURAL
);

[[nodiscard]] std::optional<Graph>
read_compressed_graph(const std::string &filename, CompressionOrder order);

[[nodiscard]] std::optional<Graph> read_graph_auto(
    const std::string &filename, GraphStoragePolicy policy, CompressionOrder *used_order
);

void write_graph(const std::string &filename, const Graph &graph);

} // namespace kaminpar::shm::io::parhip
