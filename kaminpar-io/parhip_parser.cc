/*******************************************************************************
 * Sequential and parallel ParHiP parser.
 *
 * @file:   parhip_parser.cc
 * @author: Daniel Salwasser
 * @date:   15.02.2024
 ******************************************************************************/
#include "kaminpar-io/parhip_parser.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <utility>

#include <tbb/enumerable_thread_specific.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>

#include "kaminpar-io/compression_ordering.h"
#include "kaminpar-io/storage_selection.h"
#include "kaminpar-io/util/binary_util.h"
#include "kaminpar-io/util/io_validation.h"

#include "kaminpar-shm/graph/compressed_graph.h"
#include "kaminpar-shm/graph/csr_graph.h"
#include "kaminpar-shm/graph/graph.h"
#include "kaminpar-shm/graph/compressed_graph_builder.h"
#include "kaminpar-shm/graph/permutator.h"
#include "kaminpar-shm/kaminpar.h"

#include "kaminpar-common/datastructures/static_array.h"
#include "kaminpar-common/logger.h"
#include "kaminpar-common/parallel/algorithm.h"
#include "kaminpar-common/timer.h"

namespace kaminpar::shm::io::parhip {

using namespace kaminpar::io;

namespace {

class ParHIPHeader {
public:
  static constexpr std::uint64_t kSize = 3 * sizeof(std::uint64_t);

  static ParHIPHeader parse(const BinaryReader &reader) {
    reader.require_available(0, kSize);
    const auto version = reader.read<std::uint64_t>(0);
    raise_if((version & ~std::uint64_t{63}) != 0, "Invalid ParHIP graph file version");
    const auto num_nodes = reader.read<std::uint64_t>(8);
    const auto num_edges = reader.read<std::uint64_t>(16);
    return ParHIPHeader(version, num_nodes, num_edges);
  }

  [[nodiscard]] static std::uint64_t version(
      const bool has_edge_weights,
      const bool has_node_weights,
      const bool has_64_bit_edge_id = sizeof(EdgeID) == 8,
      const bool has_64_bit_node_id = sizeof(NodeID) == 8,
      const bool has_64_bit_node_weight = sizeof(NodeWeight) == 8,
      const bool has_64_bit_edge_weight = sizeof(EdgeWeight) == 8
  ) {
    const auto make_flag = [&](const bool flag, const std::uint64_t shift) {
      return static_cast<std::uint64_t>(flag ? 0 : 1) << shift;
    };

    const std::uint64_t version =
        make_flag(has_64_bit_edge_weight, 5) | make_flag(has_64_bit_node_weight, 4) |
        make_flag(has_64_bit_node_id, 3) | make_flag(has_64_bit_edge_id, 2) |
        make_flag(has_node_weights, 1) | make_flag(has_edge_weights, 0);
    return version;
  }

  bool has_edge_weights;
  bool has_node_weights;
  bool has_64_bit_edge_id;
  bool has_64_bit_node_id;
  bool has_64_bit_node_weight;
  bool has_64_bit_edge_weight;
  std::uint64_t num_nodes;
  std::uint64_t num_edges;

  explicit ParHIPHeader(
      const std::uint64_t version, const std::uint64_t num_nodes, const std::uint64_t num_edges
  )
      : has_edge_weights((version & 1) == 0),
        has_node_weights((version & 2) == 0),
        has_64_bit_edge_id((version & 4) == 0),
        has_64_bit_node_id((version & 8) == 0),
        has_64_bit_node_weight((version & 16) == 0),
        has_64_bit_edge_weight((version & 32) == 0),
        num_nodes(num_nodes),
        num_edges(num_edges),
        _node_id_width(has_64_bit_node_id ? 8 : 4),
        _edge_id_width(has_64_bit_edge_id ? 8 : 4),
        _node_weight_width(has_64_bit_node_weight ? 8 : 4),
        _edge_weight_width(has_64_bit_edge_weight ? 8 : 4),
        _nodes_offset_base(checked_add(
            ParHIPHeader::kSize,
            checked_mul(
                checked_add(num_nodes, 1, "ParHIP graph has too many nodes"),
                _edge_id_width,
                "ParHIP graph file layout is too large"
            ),
            "ParHIP graph file layout is too large"
        )) {}

  [[nodiscard]] std::size_t nodes_offset() const {
    return ParHIPHeader::kSize;
  }

  [[nodiscard]] std::size_t edges_offset() const {
    return _nodes_offset_base;
  }

  [[nodiscard]] std::size_t node_weights_offset() const {
    return checked_add(
        edges_offset(),
        checked_mul(num_edges, _node_id_width, "ParHIP graph file layout is too large"),
        "ParHIP graph file layout is too large"
    );
  }

  [[nodiscard]] std::size_t edge_weights_offset() const {
    return checked_add(
        node_weights_offset(),
        has_node_weights
            ? checked_mul(num_nodes, _node_weight_width, "ParHIP graph file layout is too large")
            : 0,
        "ParHIP graph file layout is too large"
    );
  }

  [[nodiscard]] EdgeID map_edge_offset(const std::uint64_t edge_offset) const {
    raise_if(edge_offset < _nodes_offset_base, "Invalid ParHIP node offset");
    const std::uint64_t relative_offset = edge_offset - _nodes_offset_base;
    raise_if((relative_offset & (_node_id_width - 1)) != 0, "Invalid ParHIP node offset alignment");
    const std::uint64_t edge = relative_offset >> (has_64_bit_node_id ? 3 : 2);
    raise_if(edge > num_edges, "ParHIP node offset points past the edge array");
    return checked_cast<EdgeID>(edge, "ParHIP node offset is too large for the edge ID type");
  }

  [[nodiscard]] EdgeID map_validated_edge_offset(const std::uint64_t edge_offset) const {
    return static_cast<EdgeID>((edge_offset - _nodes_offset_base) >> (has_64_bit_node_id ? 3 : 2));
  }

  [[nodiscard]] std::size_t file_size() const {
    return checked_add(
        edge_weights_offset(),
        has_edge_weights
            ? checked_mul(num_edges, _edge_weight_width, "ParHIP graph file layout is too large")
            : 0,
        "ParHIP graph file layout is too large"
    );
  }

  void validate(const BinaryReader &reader) const {
    ensure_fits<NodeID>(num_nodes, "number of nodes is too large for the node ID type");
    ensure_fits<EdgeID>(num_edges, "number of edges is too large for the edge ID type");
    raise_if(file_size() != reader.length(), "ParHIP graph file has an unexpected size");
  }

private:
  std::size_t _node_id_width;
  std::size_t _edge_id_width;
  std::size_t _node_weight_width;
  std::size_t _edge_weight_width;
  std::size_t _nodes_offset_base;
};

template <typename T, typename Raw, typename Transformer>
StaticArray<T> read_raw_array(
    const BinaryReader &reader,
    const std::size_t offset,
    const std::size_t length,
    Transformer transformer
) {
  StaticArray<T> data(length, static_array::noinit);
  reader.require_available(
      offset, checked_mul(length, sizeof(Raw), "ParHIP graph file layout is too large")
  );
  if (length == 0) {
    return data;
  }

  const std::uint8_t *raw_data = reader.fetch_raw(offset);
  tbb::parallel_for<std::size_t>(0, length, [&](const auto i) {
    data[i] = transformer(fetch_unaligned<Raw>(raw_data, i));
  });

  return data;
}

template <typename T, typename Transformer = std::identity>
StaticArray<T> read_unsigned_array(
    const BinaryReader &reader,
    const std::size_t offset,
    const std::size_t length,
    const bool is_64_bit,
    Transformer transformer = {}
) {
  if (is_64_bit) {
    return read_raw_array<T, std::uint64_t>(
        reader, offset, length, std::forward<Transformer>(transformer)
    );
  } else {
    return read_raw_array<T, std::uint32_t>(
        reader, offset, length, std::forward<Transformer>(transformer)
    );
  }
}

template <typename Weight, typename FetchWeight>
void parallel_validate_weight_sum(
    const std::size_t length, FetchWeight &&fetch_weight, const char *message
) {
  constexpr auto max = static_cast<std::uint64_t>(std::numeric_limits<Weight>::max());
  const auto add = [&](const std::uint64_t lhs, const std::uint64_t rhs) {
    raise_if(rhs > max || lhs > max - rhs, message);
    return lhs + rhs;
  };
  tbb::parallel_reduce(
      tbb::blocked_range<std::size_t>(0, length, 16'384),
      std::uint64_t{0},
      [&](const auto &r, std::uint64_t total) {
        for (std::size_t i = r.begin(); i != r.end(); ++i) {
          total = add(total, static_cast<std::uint64_t>(fetch_weight(i)));
        }
        return total;
      },
      add
  );
}

template <typename Weight>
StaticArray<Weight> read_weights(
    const BinaryReader &reader,
    const std::size_t offset,
    const std::size_t length,
    const bool is_64_bit,
    const char *sum_message
) {
  reader.require_available(
      offset, checked_mul(length, is_64_bit ? 8u : 4u, "ParHIP graph file layout is too large")
  );
  StaticArray<Weight> weights(length, static_array::noinit);
  const auto *raw_weights = reader.fetch_raw(offset);
  const auto read = [&]<typename RawWeight>() {
    parallel_validate_weight_sum<Weight>(
        length,
        [&](const std::size_t i) {
          const Weight weight = parse_positive_weight<Weight>(
              fetch_unaligned<RawWeight>(raw_weights, i), "Invalid ParHIP node or edge weight"
          );
          weights[i] = weight;
          return weight;
        },
        sum_message
    );
  };
  if (is_64_bit) {
    read.template operator()<std::int64_t>();
  } else {
    read.template operator()<std::int32_t>();
  }
  return weights;
}

NodeID parse_edge_endpoint(const std::uint64_t v, const ParHIPHeader &header) {
  raise_if(v >= header.num_nodes, "ParHIP edge endpoint is out of bounds");
  return checked_cast<NodeID>(v, "ParHIP edge endpoint is too large for the node ID type");
}

void validate_node_offsets(const StaticArray<EdgeID> &nodes, const ParHIPHeader &header) {
  raise_if(nodes.size() != header.num_nodes + 1, "Invalid ParHIP node offset array");
  raise_if(nodes[0] != 0, "Invalid ParHIP first node offset");
  raise_if(nodes[header.num_nodes] != header.num_edges, "Invalid ParHIP final node offset");

  tbb::parallel_for(
      tbb::blocked_range<std::size_t>(0, header.num_nodes, 16'384), [&](const auto &r) {
        for (std::size_t u = r.begin(); u != r.end(); ++u) {
          raise_if(nodes[u] > nodes[u + 1], "ParHIP node offsets are not monotone");
        }
      }
  );
}

template <typename FetchRawOffset>
void validate_raw_node_offsets(const ParHIPHeader &header, FetchRawOffset &&fetch_raw_offset) {
  raise_if(header.map_edge_offset(fetch_raw_offset(0)) != 0, "Invalid ParHIP first node offset");
  raise_if(
      header.map_edge_offset(fetch_raw_offset(header.num_nodes)) != header.num_edges,
      "Invalid ParHIP final node offset"
  );
  tbb::parallel_for(
      tbb::blocked_range<std::size_t>(0, header.num_nodes, 16'384), [&](const auto &r) {
        EdgeID previous = header.map_edge_offset(fetch_raw_offset(r.begin()));
        for (std::size_t u = r.begin(); u != r.end(); ++u) {
          const EdgeID next = header.map_edge_offset(fetch_raw_offset(u + 1));
          raise_if(previous > next, "ParHIP node offsets are not monotone");
          previous = next;
        }
      }
  );
}

std::optional<Graph> csr_read(const std::string &filename, const bool sorted) {
  try {
    const BinaryReader reader(filename);
    const ParHIPHeader header = ParHIPHeader::parse(reader);
    header.validate(reader);

    StaticArray<EdgeID> nodes = read_unsigned_array<EdgeID>(
        reader,
        header.nodes_offset(),
        header.num_nodes + 1,
        header.has_64_bit_edge_id,
        [&](const std::uint64_t e) { return header.map_edge_offset(e); }
    );
    validate_node_offsets(nodes, header);

    StaticArray<NodeID> edges = read_unsigned_array<NodeID>(
        reader,
        header.edges_offset(),
        header.num_edges,
        header.has_64_bit_node_id,
        [&](const std::uint64_t v) { return parse_edge_endpoint(v, header); }
    );

    StaticArray<NodeWeight> node_weights;
    if (header.has_node_weights) {
      node_weights = read_weights<NodeWeight>(
          reader,
          header.node_weights_offset(),
          header.num_nodes,
          header.has_64_bit_node_weight,
          "Total ParHIP node weight is too large"
      );
    }

    StaticArray<EdgeWeight> edge_weights;
    if (header.has_edge_weights) {
      edge_weights = read_weights<EdgeWeight>(
          reader,
          header.edge_weights_offset(),
          header.num_edges,
          header.has_64_bit_edge_weight,
          "Total ParHIP edge weight is too large"
      );
    }

    return Graph(
        std::make_unique<CSRGraph>(
            std::move(nodes),
            std::move(edges),
            std::move(node_weights),
            std::move(edge_weights),
            sorted
        )
    );
  } catch (const IOException &) {
    return std::nullopt;
  }
}

std::optional<Graph> csr_read_deg_buckets(const std::string &filename) {
  try {
    const BinaryReader reader(filename);
    const ParHIPHeader header = ParHIPHeader::parse(reader);
    header.validate(reader);

    const auto *raw_nodes = reader.fetch_raw(header.nodes_offset());
    const auto fetch_edge_offset = [&](const NodeID u) -> std::uint64_t {
      return fetch_unsigned(raw_nodes, header.has_64_bit_edge_id, u);
    };
    validate_raw_node_offsets(header, fetch_edge_offset);

    const auto *raw_edges = reader.fetch_raw(header.edges_offset());
    const auto fetch_adjacent_node = [&](const EdgeID e) -> NodeID {
      return parse_edge_endpoint(fetch_unsigned(raw_edges, header.has_64_bit_node_id, e), header);
    };

    const auto *raw_node_weights = reader.fetch_raw(header.node_weights_offset());
    const auto fetch_node_weight = [&](const NodeID u) -> NodeWeight {
      return parse_positive_weight<NodeWeight>(
          fetch_signed(raw_node_weights, header.has_64_bit_node_weight, u),
          "Invalid ParHIP node weight"
      );
    };

    const auto *raw_edge_weights = reader.fetch_raw(header.edge_weights_offset());
    const auto fetch_edge_weight = [&](const EdgeID e) -> EdgeWeight {
      return parse_positive_weight<EdgeWeight>(
          fetch_signed(raw_edge_weights, header.has_64_bit_edge_weight, e),
          "Invalid ParHIP edge weight"
      );
    };

    if (header.has_node_weights) {
      parallel_validate_weight_sum<NodeWeight>(
          header.num_nodes, fetch_node_weight, "Total ParHIP node weight is too large"
      );
    }
    if (header.has_edge_weights) {
      parallel_validate_weight_sum<EdgeWeight>(
          header.num_edges, fetch_edge_weight, "Total ParHIP edge weight is too large"
      );
    }

    const auto fetch_degree = [&](const NodeID u) -> NodeID {
      return static_cast<NodeID>(
          header.map_validated_edge_offset(fetch_edge_offset(u + 1)) -
          header.map_validated_edge_offset(fetch_edge_offset(u))
      );
    };

    auto [perm, inv_perm] =
        graph::compute_node_permutation_by_degree_buckets(header.num_nodes, fetch_degree);

    StaticArray<EdgeID> nodes(header.num_nodes + 1, static_array::noinit);
    StaticArray<NodeWeight> node_weights;
    if (header.has_node_weights) {
      node_weights = StaticArray<NodeWeight>(header.num_nodes, static_array::noinit);
    }

    TIMED_SCOPE("Read nodes") {
      tbb::parallel_for<NodeID>(0, header.num_nodes, [&](const NodeID old_u) {
        const NodeID new_u = perm[old_u];

        nodes[new_u + 1] = fetch_degree(old_u);
        if (header.has_node_weights) [[unlikely]] {
          node_weights[new_u] = fetch_node_weight(old_u);
        }
      });
    };

    TIMED_SCOPE("Compute prefix sum") {
      nodes[0] = 0;
      parallel::prefix_sum(nodes.begin(), nodes.end(), nodes.begin());
    };

    StaticArray<NodeID> edges(header.num_edges, static_array::noinit);
    StaticArray<EdgeWeight> edge_weights;
    if (header.has_edge_weights) {
      edge_weights = StaticArray<EdgeWeight>(header.num_edges, static_array::noinit);
    }

    TIMED_SCOPE("Read edges") {
      tbb::parallel_for<NodeID>(0, header.num_nodes, [&](const NodeID old_u) {
        const NodeID new_u = perm[old_u];
        const EdgeID old_edge_start = header.map_validated_edge_offset(fetch_edge_offset(old_u));
        const EdgeID old_edge_end = header.map_validated_edge_offset(fetch_edge_offset(old_u + 1));

        EdgeID cur_edge = nodes[new_u];
        for (EdgeID old_edge = old_edge_start; old_edge < old_edge_end; ++old_edge) {
          const NodeID old_v = fetch_adjacent_node(old_edge);
          const NodeID v = perm[old_v];

          edges[cur_edge] = v;
          if (header.has_edge_weights) [[unlikely]] {
            edge_weights[cur_edge] = fetch_edge_weight(old_edge);
          }

          cur_edge += 1;
        }
      });
    };

    CSRGraph csr_graph = CSRGraph(
        std::move(nodes), std::move(edges), std::move(node_weights), std::move(edge_weights), true
    );
    csr_graph.set_permutation(std::move(perm));

    return Graph(std::make_unique<CSRGraph>(std::move(csr_graph)));
  } catch (const IOException &) {
    return std::nullopt;
  }
}

} // namespace

std::optional<Graph> csr_read(const std::string &filename, const NodeOrdering ordering) {
  if (ordering == NodeOrdering::EXTERNAL_DEGREE_BUCKETS) {
    return csr_read_deg_buckets(filename);
  }

  const bool sorted = ordering == NodeOrdering::IMPLICIT_DEGREE_BUCKETS;
  return csr_read(filename, sorted);
}

namespace {

std::optional<Graph> compressed_read(
    const std::string &filename,
    const bool sorted,
    const CompressionOrder order = CompressionOrder::INPUT
) {
  try {
    const BinaryReader reader(filename);
    const ParHIPHeader header = ParHIPHeader::parse(reader);
    header.validate(reader);

    StaticArray<EdgeID> nodes;
    if (order == CompressionOrder::INPUT) {
      nodes = read_unsigned_array<EdgeID>(
          reader,
          header.nodes_offset(),
          header.num_nodes + 1,
          header.has_64_bit_edge_id,
          [&](const std::uint64_t e) { return header.map_edge_offset(e); }
      );
      validate_node_offsets(nodes, header);
    }

    StaticArray<NodeWeight> node_weights;
    if (header.has_node_weights) {
      node_weights = read_weights<NodeWeight>(
          reader,
          header.node_weights_offset(),
          header.num_nodes,
          header.has_64_bit_node_weight,
          "Total ParHIP node weight is too large"
      );
    }

    const auto *edges = reader.fetch_raw(header.edges_offset());
    const auto fetch_adjacent_node = [&](const EdgeID e) -> NodeID {
      return parse_edge_endpoint(fetch_unsigned(edges, header.has_64_bit_node_id, e), header);
    };

    const auto *edge_weights = reader.fetch_raw(header.edge_weights_offset());
    const auto fetch_edge_weight = [&](const EdgeID e) -> EdgeWeight {
      return parse_positive_weight<EdgeWeight>(
          fetch_signed(edge_weights, header.has_64_bit_edge_weight, e), "Invalid ParHIP edge weight"
      );
    };

    if (header.has_edge_weights) {
      parallel_validate_weight_sum<EdgeWeight>(
          header.num_edges, fetch_edge_weight, "Total ParHIP edge weight is too large"
      );
    }

    if (order != CompressionOrder::INPUT) {
      // The input remains mapped during reordering. Read validated offsets from
      // that mapping to avoid a second full offset table at the I/O memory peak.
      const auto *raw = reader.fetch_raw(header.nodes_offset());
      const auto raw_offset = [&](const std::size_t i) {
        return fetch_unsigned(raw, header.has_64_bit_edge_id, i);
      };
      validate_raw_node_offsets(header, raw_offset);
      const auto offsets =
          std::views::iota(std::size_t{0}, static_cast<std::size_t>(header.num_nodes) + 1) |
          std::views::transform([&](const std::size_t i) {
            return header.map_validated_edge_offset(raw_offset(i));
          });
      return compress_in_order(
          order,
          offsets,
          fetch_adjacent_node,
          node_weights,
          header.has_edge_weights,
          fetch_edge_weight,
          [&](const NodeID u) {
            __builtin_prefetch(
                raw + static_cast<std::size_t>(u) * (header.has_64_bit_edge_id ? 8 : 4), 0, 1
            );
          }
      );
    }

    const auto fetch_degree = [&](const NodeID u) {
      return static_cast<NodeID>(nodes[u + 1] - nodes[u]);
    };

    if (header.has_edge_weights) {
      using Edge = std::pair<NodeID, EdgeWeight>;
      const auto fetch_neighborhood = [&](const NodeID u, std::span<Edge> neighborhood) {
        const EdgeID first_edge = nodes[u];
        const EdgeID last_edge = nodes[u + 1];
        const NodeID degree = static_cast<NodeID>(last_edge - first_edge);

        for (NodeID i = 0; i < degree; ++i) {
          const EdgeID e = first_edge + i;
          neighborhood[i] = std::make_pair(fetch_adjacent_node(e), fetch_edge_weight(e));
        }
      };

      return parallel_compress_weighted(
          header.num_nodes,
          header.num_edges,
          fetch_degree,
          fetch_neighborhood,
          std::move(node_weights),
          sorted
      );
    } else {
      const auto fetch_neighborhood = [&](const NodeID u, std::span<NodeID> neighborhood) {
        const EdgeID first_edge = nodes[u];
        const EdgeID last_edge = nodes[u + 1];
        const NodeID degree = static_cast<NodeID>(last_edge - first_edge);

        for (NodeID i = 0; i < degree; ++i) {
          const EdgeID e = first_edge + i;
          neighborhood[i] = fetch_adjacent_node(e);
        }
      };

      return parallel_compress(
          header.num_nodes,
          header.num_edges,
          fetch_degree,
          fetch_neighborhood,
          std::move(node_weights),
          sorted
      );
    }
  } catch (const IOException &) {
    return std::nullopt;
  }
}

std::optional<Graph> compressed_read_deg_buckets(const std::string &filename) {
  try {
    const BinaryReader reader(filename);
    const ParHIPHeader header = ParHIPHeader::parse(reader);
    header.validate(reader);

    const auto *raw_nodes = reader.fetch_raw(header.nodes_offset());
    const auto fetch_edge_offset = [&](const NodeID u) -> std::uint64_t {
      return fetch_unsigned(raw_nodes, header.has_64_bit_edge_id, u);
    };
    validate_raw_node_offsets(header, fetch_edge_offset);

    const auto *raw_edges = reader.fetch_raw(header.edges_offset());
    const auto fetch_adjacent_node = [&](const EdgeID e) -> NodeID {
      return parse_edge_endpoint(fetch_unsigned(raw_edges, header.has_64_bit_node_id, e), header);
    };

    const auto *raw_node_weights = reader.fetch_raw(header.node_weights_offset());
    const auto fetch_node_weight = [&](const NodeID u) -> NodeWeight {
      return parse_positive_weight<NodeWeight>(
          fetch_signed(raw_node_weights, header.has_64_bit_node_weight, u),
          "Invalid ParHIP node weight"
      );
    };

    const auto *raw_edge_weights = reader.fetch_raw(header.edge_weights_offset());
    const auto fetch_edge_weight = [&](const EdgeID e) -> EdgeWeight {
      return parse_positive_weight<EdgeWeight>(
          fetch_signed(raw_edge_weights, header.has_64_bit_edge_weight, e),
          "Invalid ParHIP edge weight"
      );
    };

    if (header.has_node_weights) {
      parallel_validate_weight_sum<NodeWeight>(
          header.num_nodes, fetch_node_weight, "Total ParHIP node weight is too large"
      );
    }
    if (header.has_edge_weights) {
      parallel_validate_weight_sum<EdgeWeight>(
          header.num_edges, fetch_edge_weight, "Total ParHIP edge weight is too large"
      );
    }

    const auto fetch_degree = [&](const NodeID u) -> NodeID {
      return static_cast<NodeID>(
          header.map_validated_edge_offset(fetch_edge_offset(u + 1)) -
          header.map_validated_edge_offset(fetch_edge_offset(u))
      );
    };

    auto [perm, inv_perm] =
        graph::compute_node_permutation_by_degree_buckets(header.num_nodes, fetch_degree);

    ParallelCompressedGraphBuilder builder(
        header.num_nodes, header.num_edges, header.has_node_weights, header.has_edge_weights, true
    );

    if (header.has_node_weights) {
      SCOPED_TIMER("Read node weights");

      tbb::parallel_for<NodeID>(0, header.num_nodes, [&](const NodeID old_u) {
        const NodeID new_u = perm[old_u];
        builder.add_node_weight(new_u, fetch_node_weight(old_u));
      });
    }

    tbb::enumerable_thread_specific<std::vector<std::pair<NodeID, EdgeWeight>>> neighbourhood_ets;

    TIMED_SCOPE("First pass") {
      tbb::parallel_for<NodeID>(0, header.num_nodes, [&](const NodeID old_u) {
        auto &neighborhood = neighbourhood_ets.local();

        const NodeID new_u = perm[old_u];
        const EdgeID old_edge_start = header.map_validated_edge_offset(fetch_edge_offset(old_u));
        const EdgeID old_edge_end = header.map_validated_edge_offset(fetch_edge_offset(old_u + 1));

        for (EdgeID old_edge = old_edge_start; old_edge < old_edge_end; ++old_edge) {
          const NodeID old_v = fetch_adjacent_node(old_edge);
          const NodeID v = perm[old_v];
          const EdgeWeight w = header.has_edge_weights ? fetch_edge_weight(old_edge) : 1;
          neighborhood.emplace_back(v, w);
        }

        builder.register_neighborhood(new_u, neighborhood);
        neighborhood.clear();
      });
    };

    TIMED_SCOPE("Compute offsets") {
      builder.compute_offsets();
    };

    TIMED_SCOPE("Second pass") {
      tbb::parallel_for<NodeID>(0, header.num_nodes, [&](const NodeID old_u) {
        auto &neighborhood = neighbourhood_ets.local();

        const NodeID new_u = perm[old_u];
        const EdgeID old_edge_start = header.map_validated_edge_offset(fetch_edge_offset(old_u));
        const EdgeID old_edge_end = header.map_validated_edge_offset(fetch_edge_offset(old_u + 1));

        for (EdgeID old_edge = old_edge_start; old_edge < old_edge_end; ++old_edge) {
          const NodeID old_v = fetch_adjacent_node(old_edge);
          const NodeID v = perm[old_v];
          const EdgeWeight w = header.has_edge_weights ? fetch_edge_weight(old_edge) : 1;
          neighborhood.emplace_back(v, w);
        }

        builder.add_neighborhood(new_u, neighborhood);
        neighborhood.clear();
      });
    };

    Graph graph = builder.build();
    graph.compressed_graph().set_permutation(std::move(perm));

    return graph;
  } catch (const IOException &) {
    return std::nullopt;
  }
}

} // namespace

std::optional<Graph>
read_compressed_graph(const std::string &filename, const CompressionOrder order) {
  return compressed_read(filename, false, order);
}

std::optional<Graph> compressed_read(const std::string &filename, const NodeOrdering ordering) {
  if (ordering == NodeOrdering::EXTERNAL_DEGREE_BUCKETS) {
    return compressed_read_deg_buckets(filename);
  }

  const bool sorted = ordering == NodeOrdering::IMPLICIT_DEGREE_BUCKETS;
  return compressed_read(filename, sorted);
}

std::optional<Graph>
read_graph(const std::string &filename, const bool compress, const NodeOrdering ordering) {
  if (compress) {
    return compressed_read(filename, ordering);
  } else {
    return csr_read(filename, ordering);
  }
}

std::optional<Graph> read_graph_auto(
    const std::string &filename, const GraphStoragePolicy policy, CompressionOrder *used_order
) {
  CompressionOrder order;
  try {
    const BinaryReader reader(filename);
    const auto header = ParHIPHeader::parse(reader);
    header.validate(reader);
    const auto *nodes = reader.fetch_raw(header.nodes_offset());
    const auto *edges = reader.fetch_raw(header.edges_offset());
    const auto range = [&](const NodeID u) {
      const auto offset = [&](const std::size_t i) {
        return header.map_edge_offset(fetch_unsigned(nodes, header.has_64_bit_edge_id, i));
      };
      const auto begin = offset(u);
      const auto end = offset(static_cast<std::size_t>(u) + 1);
      raise_if(begin > end, "ParHIP node offsets are not monotone");
      return std::pair{begin, end};
    };
    // Sparse mmap reads can be expensive on a cold file. Check between small batches
    // and use the input-order reader if I/O stalls.
    const auto deadline = std::chrono::steady_clock::now() + kCompressionOrderProbeBudget;
    order = choose_compression_order(
        header.num_nodes,
        header.num_edges,
        range,
        [&](const EdgeID e) {
          return parse_edge_endpoint(fetch_unsigned(edges, header.has_64_bit_node_id, e), header);
        },
        [&] { return std::chrono::steady_clock::now() >= deadline; }
    );
    if (order != CompressionOrder::INPUT &&
        policy == GraphStoragePolicy::AUTOMATIC_WITH_DEGREE_BUCKET_FALLBACK &&
        use_degree_bucket_fallback(header.num_nodes, header.num_edges, [&](NodeID u) {
          const auto [begin, end] = range(u);
          return end - begin;
        })) {
      order = CompressionOrder::INPUT;
    }
  } catch (const IOException &) {
    return std::nullopt;
  }
  if (order != CompressionOrder::INPUT) {
    try {
      auto graph = read_compressed_graph(filename, order);
      if (graph && used_order) {
        *used_order = order;
      }
      return graph;
    } catch (const CompressedOffsetOverflow &) {
      // The input order can have smaller encoded offsets than the permutation.
    }
  }
  return read_graph(filename, policy == GraphStoragePolicy::REQUIRE_COMPRESSION);
}

void write_graph(const std::string &filename, const Graph &graph) {
  BinaryWriter writer(filename);

  const bool has_node_weights = graph.is_node_weighted();
  const bool has_edge_weights = graph.is_edge_weighted();

  const std::uint64_t version = ParHIPHeader::version(has_edge_weights, has_node_weights);
  writer.write_int(version);

  const std::uint64_t num_nodes = graph.n();
  writer.write_int(num_nodes);

  const std::uint64_t num_edges = graph.m();
  writer.write_int(num_edges);

  reified(graph, [&](const auto &graph) {
    const NodeID num_total_nodes = num_nodes + 1;
    const EdgeID nodes_offset_base = ParHIPHeader::kSize + num_total_nodes * sizeof(EdgeID);

    StaticArray<EdgeID> raw_nodes(num_total_nodes, static_array::noinit);
    raw_nodes[0] = 0;
    tbb::parallel_for<NodeID>(0, num_nodes, [&](const NodeID u) {
      raw_nodes[u + 1] = graph.degree(u);
    });
    parallel::prefix_sum(raw_nodes.begin(), raw_nodes.end(), raw_nodes.begin());

    StaticArray<NodeID> raw_edges(num_edges, static_array::noinit);
    StaticArray<EdgeWeight> raw_edge_weights;
    if (has_edge_weights) {
      raw_edge_weights.resize(num_edges, static_array::noinit);
    }

    tbb::parallel_for<NodeID>(0, num_nodes, [&](const NodeID u) {
      EdgeID edge = raw_nodes[u];
      graph.adjacent_nodes(u, [&](const NodeID v, const EdgeWeight w) {
        raw_edges[edge] = v;

        if (has_edge_weights) {
          raw_edge_weights[edge] = w;
        }

        edge += 1;
      });
    });

    tbb::parallel_for<NodeID>(0, num_total_nodes, [&](const NodeID u) {
      raw_nodes[u] = nodes_offset_base + raw_nodes[u] * sizeof(NodeID);
    });

    writer.write_raw_static_array(raw_nodes);
    writer.write_raw_static_array(raw_edges);

    if (has_node_weights) {
      writer.write_raw_static_array(graph.raw_node_weights());
    }

    if (has_edge_weights) {
      writer.write_raw_static_array(raw_edge_weights);
    }
  });
}

} // namespace kaminpar::shm::io::parhip
