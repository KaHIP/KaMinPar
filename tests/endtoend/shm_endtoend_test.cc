/*******************************************************************************
 * End-to-end test for the shared-memory library interface.
 *
 * @file:   shm_endtoend_test.cc
 * @author: Daniel Seemaier
 * @date:   06.10.023
 ******************************************************************************/
#include <utility>
#include <vector>

#include <gmock/gmock.h>

#include "kaminpar-shm/graph/compressed_graph.h"
#include "kaminpar-shm/kaminpar.h"

namespace kaminpar::shm {

namespace data {

static std::vector<EdgeID> xadj = {
#include "data.graph.xadj"
};

static std::vector<NodeID> adjncy = {
#include "data.graph.adjncy"
};

} // namespace data

TEST(ShmEndToEndTest, lists_and_constructs_preset_aliases) {
  const auto names = get_preset_names();
  for (const auto *alias :
       {"flow",
        "largek-fm",
        "largek-flow",
        "esa21",
        "diss",
        "diss-smallk",
        "diss-largek",
        "diss-largek-fast",
        "diss-strong"}) {
    EXPECT_TRUE(names.contains(alias)) << alias;
  }
  for (const auto &name : names) {
    EXPECT_NO_THROW(create_context_by_preset_name(name)) << name;
  }
}

TEST(ShmEndToEndTest, respects_storage_across_borrowed_copied_and_supplied_graphs) {
  std::vector<EdgeID> nodes{0, 1, 3, 5, 6};
  std::vector<NodeID> edges{1, 0, 2, 1, 3, 2};
  std::vector<BlockID> partition(4);
  KaMinPar shm(1, create_default_context());
  shm.set_output_level(OutputLevel::QUIET);
  ASSERT_TRUE(shm.context().compression.enabled);

  shm.copy_graph(nodes, edges);
  ASSERT_TRUE(shm.graph()->is_compressed());
  EXPECT_EQ(shm.compute_partition(2, 0.03, partition), 1);
  EXPECT_TRUE(shm.context().compression.is_compressed);
  auto compressed = shm.take_graph();

  auto borrowed_nodes = nodes;
  auto borrowed_edges = edges;
  shm.borrow_and_mutate_graph(borrowed_nodes, borrowed_edges);
  ASSERT_TRUE(shm.graph()->is_csr());
  EXPECT_EQ(shm.compute_partition(2, 0.03, partition), 1);
  EXPECT_FALSE(shm.context().compression.is_compressed);
  EXPECT_TRUE(shm.graph()->sorted());
  EXPECT_TRUE(shm.context().compression.enabled);
  shm.copy_graph(nodes, edges);
  EXPECT_TRUE(shm.graph()->is_compressed());

  shm.context().compression.enabled = false;
  shm.set_graph(std::move(compressed));
  EXPECT_EQ(shm.compute_partition(2, 0.03, partition), 1);
  EXPECT_TRUE(shm.context().compression.is_compressed);
  shm.copy_graph(nodes, edges);
  EXPECT_TRUE(shm.graph()->is_csr());
}

TEST(ShmEndToEndTest, compressed_iteration_order_follows_the_context_on_repeated_calls) {
  std::vector<EdgeID> nodes{0, 1, 3, 5, 6};
  std::vector<NodeID> edges{1, 0, 2, 1, 3, 2};
  std::vector<BlockID> partition(4);
  KaMinPar shm(1, create_default_context());
  shm.set_output_level(OutputLevel::QUIET);
  shm.copy_graph(nodes, edges);
  ASSERT_TRUE(shm.graph()->is_compressed());
  for (const auto order :
       {NodeOrdering::DEGREE_BUCKETS, NodeOrdering::NATURAL, NodeOrdering::DEGREE_BUCKETS}) {
    shm.context().node_ordering = order;
    EXPECT_EQ(shm.compute_partition(2, 0.03, partition), 1);
    const auto &graph = shm.graph()->compressed_graph();
    EXPECT_EQ(graph.use_degree_bucket_iteration(), order == NodeOrdering::DEGREE_BUCKETS);
    EXPECT_FALSE(graph.sorted());
    EXPECT_FALSE(graph.permuted());
  }
}

TEST(ShmEndToEndTest, clears_minimum_block_weights_between_runs) {
  std::vector<EdgeID> nodes{0, 1, 3, 5, 6};
  std::vector<NodeID> edges{1, 0, 2, 1, 3, 2};
  std::vector<BlockID> partition(4);
  KaMinPar shm(1, create_default_context());
  shm.set_output_level(OutputLevel::QUIET);
  shm.copy_graph(nodes, edges);
  shm.set_absolute_min_block_weights(std::vector<BlockWeight>{1, 1});
  shm.compute_partition(2, partition);
  ASSERT_TRUE(shm.context().partition.has_min_block_weights());

  shm.clear_min_block_weights();
  shm.compute_partition(2, partition);
  EXPECT_FALSE(shm.context().partition.has_min_block_weights());
  EXPECT_EQ(shm.context().partition.min_block_weight(0), 0);
}

TEST(ShmEndToEndTest, partitions_empty_unweighted_graph) {
  std::vector<EdgeID> xadj{0};
  std::vector<NodeID> adjncy{};

  { // copy graph
    std::vector<BlockID> partition{};
    KaMinPar shm(4, create_default_context());
    shm.set_output_level(OutputLevel::QUIET);
    shm.copy_graph(xadj, adjncy);
    shm.set_k(16);
    shm.set_uniform_max_block_weights(0.03);

    EXPECT_EQ(shm.compute_partition(partition), 0);
  }

  { // take ownership of graph
    std::vector<BlockID> partition{};
    KaMinPar shm(4, create_default_context());
    shm.set_output_level(OutputLevel::QUIET);
    shm.borrow_and_mutate_graph(xadj, adjncy);
    shm.set_k(16);
    shm.set_uniform_max_block_weights(0.03);

    EXPECT_EQ(shm.compute_partition(partition), 0);
  }
}

TEST(ShmEndToEndTest, partitions_empty_weighted_graph) {
  std::vector<EdgeID> xadj{0};
  std::vector<NodeID> adjncy{};
  std::vector<NodeWeight> vwgt{};
  std::vector<EdgeWeight> adjwgt{};

  { // copy graph
    std::vector<BlockID> partition{};
    KaMinPar shm(4, create_default_context());
    shm.set_output_level(OutputLevel::QUIET);
    shm.copy_graph(xadj, adjncy, vwgt, adjwgt);
    shm.set_k(16);
    shm.set_uniform_max_block_weights(0.03);

    EXPECT_EQ(shm.compute_partition(partition), 0);
  }

  { // take ownership of graph
    std::vector<BlockID> partition{};
    KaMinPar shm(4, create_default_context());
    shm.set_output_level(OutputLevel::QUIET);
    shm.borrow_and_mutate_graph(xadj, adjncy, vwgt, adjwgt);
    shm.set_k(16);
    shm.set_uniform_max_block_weights(0.03);

    EXPECT_EQ(shm.compute_partition(partition), 0);
  }
}

TEST(ShmEndToEndTest, partitions_empty_graph_repeatedly_with_separate_partitioner_instances) {
  for (const int seed : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}) {
    std::vector<EdgeID> xadj{0};
    std::vector<NodeID> adjncy{};
    std::vector<NodeWeight> vwgt{};
    std::vector<EdgeWeight> adjwgt{};
    std::vector<BlockID> partition{};

    KaMinPar::reseed(seed);
    KaMinPar shm(4, create_default_context());
    shm.set_output_level(OutputLevel::QUIET);
    shm.borrow_and_mutate_graph(xadj, adjncy, vwgt, adjwgt);
    shm.set_k(16);
    shm.set_uniform_max_block_weights(0.03);

    EXPECT_EQ(shm.compute_partition(partition), 0);
  }
}

TEST(ShmEndToEndTest, partitions_empty_graph_repeatedly_with_one_partitioner_instances) {
  KaMinPar shm(4, create_default_context());
  shm.set_output_level(OutputLevel::QUIET);

  for (const int seed : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}) {
    std::vector<EdgeID> xadj{0};
    std::vector<NodeID> adjncy{};
    std::vector<NodeWeight> vwgt{};
    std::vector<EdgeWeight> adjwgt{};
    std::vector<BlockID> partition{};

    KaMinPar::reseed(seed);
    shm.borrow_and_mutate_graph(xadj, adjncy, vwgt, adjwgt);
    shm.set_k(16);
    shm.set_uniform_max_block_weights(0.03);

    EXPECT_EQ(shm.compute_partition(partition), 0);
  }
}

TEST(ShmEndToEndTest, partitions_empty_graph_repeatedly_after_borrow) {
  std::vector<EdgeID> xadj{0};
  std::vector<NodeID> adjncy{};
  std::vector<NodeWeight> vwgt{};
  std::vector<EdgeWeight> adjwgt{};
  std::vector<BlockID> partition{};

  KaMinPar shm(4, create_default_context());
  shm.borrow_and_mutate_graph(xadj, adjncy, vwgt, adjwgt);
  shm.set_output_level(OutputLevel::QUIET);
  shm.set_k(16);
  shm.set_uniform_max_block_weights(0.03);

  for (const int seed : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}) {
    KaMinPar::reseed(seed);
    EXPECT_EQ(shm.compute_partition(partition), 0);
  }
}

TEST(ShmEndToEndTest, partitions_unweighted_walshaw_data_graph) {
  auto &xadj = data::xadj;
  auto &adjncy = data::adjncy;
  const NodeID n = xadj.size() - 1;
  constexpr BlockID k = 16;

  EdgeWeight csr_cut = 0;

  for (const bool compress : {true, false}) {
    SCOPED_TRACE(compress);
    std::vector<BlockID> partition(n);
    KaMinPar::reseed(0);
    KaMinPar shm(1, create_default_context()); // 1 thread: deterministic
    shm.set_output_level(OutputLevel::QUIET);
    shm.context().compression.enabled = compress;
    shm.copy_graph(xadj, adjncy);
    ASSERT_EQ(shm.graph()->is_compressed(), compress);
    shm.set_k(k);
    shm.set_uniform_max_block_weights(0.03);

    const EdgeWeight reported_cut = shm.compute_partition(partition);
    if (!compress) {
      csr_cut = reported_cut;
    }

    // Cut should be around 1200 -- 1300
    EXPECT_LE(reported_cut, 2000);

    EdgeWeight expected_cut = 0;
    std::vector<BlockWeight> block_weights(k);
    for (NodeID u = 0; u < n; ++u) {
      ASSERT_LT(partition[u], k);
      ++block_weights[partition[u]];
      for (EdgeID e = xadj[u]; e < xadj[u + 1]; ++e) {
        if (partition[u] != partition[adjncy[e]]) {
          ++expected_cut;
        }
      }
    }
    EXPECT_EQ(reported_cut, expected_cut / 2);
    for (BlockID b = 0; b < k; ++b) {
      EXPECT_LE(block_weights[b], shm.context().partition.max_block_weight(b));
    }
  }

  { // Borrow graph
    std::vector<BlockID> partition(n);
    KaMinPar::reseed(0);
    KaMinPar shm(1, create_default_context()); // 1 thread: deterministic
    shm.set_output_level(OutputLevel::QUIET);
    shm.borrow_and_mutate_graph(xadj, adjncy);
    shm.set_k(k);
    shm.set_uniform_max_block_weights(0.03);

    // Borrowed and copied CSR use the same node and neighbor order.
    EXPECT_EQ(shm.compute_partition(partition), csr_cut);
  }
}

TEST(ShmEndToEndTest, partitions_unweighted_walshaw_data_graph_with_unconstrained_fm) {
  auto &xadj = data::xadj;
  auto &adjncy = data::adjncy;
  const NodeID n = xadj.size() - 1;
  constexpr BlockID k = 16;

  Context ctx = create_default_context();
  ctx.refinement.algorithms = {
      RefinementAlgorithm::OVERLOAD_BALANCER,
      RefinementAlgorithm::UNCONSTRAINED_FM,
      RefinementAlgorithm::OVERLOAD_BALANCER,
  };
  ctx.refinement.kway_fm.num_iterations = 2;

  std::vector<BlockID> partition(n);
  KaMinPar::reseed(0);
  KaMinPar shm(4, ctx);
  shm.set_output_level(OutputLevel::QUIET);
  shm.copy_graph(xadj, adjncy);
  shm.set_k(k);
  shm.set_uniform_max_block_weights(0.03);

  const EdgeWeight reported_cut = shm.compute_partition(partition);

  EdgeWeight expected_cut = 0;
  std::vector<BlockWeight> block_weights(k);
  for (NodeID u = 0; u < n; ++u) {
    ASSERT_LT(partition[u], k);
    ++block_weights[partition[u]];

    for (EdgeID e = xadj[u]; e < xadj[u + 1]; ++e) {
      if (partition[u] != partition[adjncy[e]]) {
        ++expected_cut;
      }
    }
  }

  EXPECT_EQ(reported_cut, expected_cut / 2);
  for (BlockID b = 0; b < k; ++b) {
    EXPECT_LE(block_weights[b], shm.context().partition.max_block_weight(b));
  }
}

TEST(ShmEndToEndTest, partitions_unweighted_walshaw_data_graph_with_eco_preset) {
  auto &xadj = data::xadj;
  auto &adjncy = data::adjncy;
  const NodeID n = xadj.size() - 1;
  constexpr BlockID k = 16;

  Context ctx = create_eco_context();
  ctx.refinement.kway_fm.num_iterations = 2;

  std::vector<BlockID> partition(n);
  KaMinPar::reseed(0);
  KaMinPar shm(4, ctx);
  shm.set_output_level(OutputLevel::QUIET);
  shm.copy_graph(xadj, adjncy);
  shm.set_k(k);
  shm.set_uniform_max_block_weights(0.03);

  const EdgeWeight reported_cut = shm.compute_partition(partition);

  EdgeWeight expected_cut = 0;
  std::vector<BlockWeight> block_weights(k);
  for (NodeID u = 0; u < n; ++u) {
    ASSERT_LT(partition[u], k);
    ++block_weights[partition[u]];

    for (EdgeID e = xadj[u]; e < xadj[u + 1]; ++e) {
      if (partition[u] != partition[adjncy[e]]) {
        ++expected_cut;
      }
    }
  }

  EXPECT_EQ(reported_cut, expected_cut / 2);
  for (BlockID b = 0; b < k; ++b) {
    EXPECT_LE(block_weights[b], shm.context().partition.max_block_weight(b));
  }
}

TEST(ShmEndToEndTest, partitions_unweighted_walshaw_graph_multiple_times_with_same_seed) {
  auto &xadj = data::xadj;
  auto &adjncy = data::adjncy;
  const NodeID n = xadj.size() - 1;

  std::vector<BlockID> seed0_partition(n);
  KaMinPar::reseed(0);
  KaMinPar shm(1, create_default_context()); // 1 thread: deterministic
  shm.set_output_level(OutputLevel::QUIET);
  shm.copy_graph(xadj, adjncy);
  shm.set_k(16);
  shm.set_uniform_max_block_weights(0.03);

  shm.compute_partition(seed0_partition);

  // Partition with the same seed multiple times: result should stay the same
  for (const int seed : {0, 0, 0}) {
    std::vector<BlockID> partition(n);
    KaMinPar::reseed(seed);
    KaMinPar shm(1, create_default_context()); // 1 thread: deterministic
    shm.set_output_level(OutputLevel::QUIET);
    shm.copy_graph(xadj, adjncy);
    shm.set_k(16);
    shm.set_uniform_max_block_weights(0.03);

    shm.compute_partition(partition);
    EXPECT_EQ(seed0_partition, partition);
  }
}

TEST(ShmEndToEndTest, partitions_unweighted_walshaw_graph_multiple_times_with_different_seeds) {
  auto &xadj = data::xadj;
  auto &adjncy = data::adjncy;
  const NodeID n = xadj.size() - 1;

  std::vector<BlockID> seed0_partition(n);
  KaMinPar::reseed(0);
  KaMinPar shm(1, create_default_context()); // 1 thread: deterministic
  shm.set_output_level(OutputLevel::QUIET);
  shm.copy_graph(xadj, adjncy);
  shm.set_k(16);
  shm.set_uniform_max_block_weights(0.03);

  shm.compute_partition(seed0_partition);

  // Partition with the different seeds: result should change
  for (const int seed : {1, 2, 3}) {
    std::vector<BlockID> partition(n);
    KaMinPar::reseed(seed);
    KaMinPar shm(1, create_default_context()); // 1 thread: deterministic
    shm.set_output_level(OutputLevel::QUIET);
    shm.copy_graph(xadj, adjncy);
    shm.set_k(16);

    shm.set_uniform_max_block_weights(0.03);
    shm.compute_partition(partition);
    EXPECT_NE(seed0_partition, partition);
  }
}

} // namespace kaminpar::shm
