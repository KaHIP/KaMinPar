/*******************************************************************************
 * Implements common synchronization operations for distributed graphs.
 *
 * @file:   graph_synchronization.cc
 * @author: Daniel Seemaier
 * @date:   15.07.2022
 ******************************************************************************/
#include "kaminpar-dist/graphutils/synchronization.h"

#include "kaminpar-dist/datastructures/distributed_partitioned_graph.h"
#include "kaminpar-dist/graphutils/communication.h"

namespace kaminpar::dist::graph {

namespace {

template <typename Get, typename Set>
void exchange_node_values(const DistributedGraph &graph, Get get, Set set) {
  struct Message {
    NodeID node;
    std::invoke_result_t<Get, NodeID> value;
  };

  mpi::graph::sparse_alltoall_interface_to_pe<Message>(
      graph,
      [&](const NodeID u) -> Message { return {.node = u, .value = get(u)}; },
      [&](const auto &recv_buffer, const PEID pe) {
        tbb::parallel_for<std::size_t>(0, recv_buffer.size(), [&](const std::size_t i) {
          const auto [local_node_on_pe, value] = recv_buffer[i];
          const auto global_node = static_cast<GlobalNodeID>(graph.offset_n(pe) + local_node_on_pe);
          const NodeID local_node = graph.global_to_local_node(global_node);
          set(local_node, value);
        });
      }
  );
}

} // namespace

void synchronize_ghost_node_block_ids(DistributedPartitionedGraph &p_graph) {
  exchange_node_values(
      p_graph.graph(),
      [&](NodeID u) { return p_graph.block(u); },
      [&](NodeID u, BlockID b) { p_graph.set_block<false>(u, b); }
  );
}

void synchronize_ghost_node_block_ids(const DistributedGraph &graph, std::span<BlockID> labels) {
  exchange_node_values(
      graph, [&](NodeID u) { return labels[u]; }, [&](NodeID u, BlockID b) { labels[u] = b; }
  );
}

void synchronize_ghost_node_clusters(
    const DistributedGraph &graph, std::span<GlobalNodeID> clusters
) {
  exchange_node_values(
      graph,
      [&](NodeID u) { return clusters[u]; },
      [&](NodeID u, GlobalNodeID c) { clusters[u] = c; }
  );
}

} // namespace kaminpar::dist::graph
