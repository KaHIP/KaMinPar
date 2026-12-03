/**
 * @file kaminpar-dist/graphutils/csr_import.h
 * @brief Declares conversion from distributed CSR arrays to a distributed graph on an MPI
 *        communicator.
 */
#pragma once

#include "kaminpar-dist/datastructures/distributed_graph.h"

namespace kaminpar::dist::graph {

DistributedGraph import_csr(
    MPI_Comm comm,
    std::span<const GlobalNodeID> vtxdist,
    std::span<const GlobalEdgeID> xadj,
    std::span<const GlobalNodeID> adjncy,
    std::span<const GlobalNodeWeight> vwgt,
    std::span<const GlobalEdgeWeight> adjwgt
);

} // namespace kaminpar::dist::graph
