/*******************************************************************************
 * Deep multilevel graph partitioner that can use multiple v-cycles.
 *
 * @file:   vcycle_deep_multilevel.cc
 * @author: Daniel Seemaier
 * @date:   31.10.2024
 ******************************************************************************/
#include "kaminpar-shm/partitioning/deep/vcycle_deep_multilevel.h"

#include "kaminpar-shm/component_selection.h"
#include "kaminpar-shm/kaminpar.h"
#include "kaminpar-shm/partitioning/catalog.h"
#include "kaminpar-shm/partitioning/partition_utils.h"

namespace kaminpar::shm {

namespace {

SET_DEBUG(false);

std::vector<BlockWeight>
aggregate_weights(const BlockID k, const std::span<const BlockWeight> next_weights) {
  std::vector<BlockWeight> weights(k);
  BlockID first = 0;
  for (BlockID b = 0; b < k; ++b) {
    const BlockID count = partitioning::compute_final_k(b, k, next_weights.size());
    const auto children = next_weights.subspan(first, count);
    weights[b] = std::accumulate(children.begin(), children.end(), BlockWeight{0});
    first += count;
  }
  KASSERT(first == next_weights.size());
  return weights;
}

} // namespace

std::vector<VcycleBlockWeights> compute_vcycle_block_weights(
    const PartitionContext &partition, const std::span<const BlockID> intermediate_ks
) {
  if (partition.k < 2 || !std::is_sorted(intermediate_ks.begin(), intermediate_ks.end()) ||
      (!intermediate_ks.empty() &&
       (intermediate_ks.front() < 2 || intermediate_ks.back() > partition.k))) {
    throw std::invalid_argument("V-cycle block counts must be nondecreasing and between 2 and k");
  }

  std::vector<VcycleBlockWeights> steps(intermediate_ks.size() + 1);
  const auto max_weights = partition.max_block_weights();
  steps.back().max.assign(max_weights.begin(), max_weights.end());
  if (partition.has_min_block_weights()) {
    steps.back().min.resize(partition.k);
    for (BlockID b = 0; b < partition.k; ++b) {
      steps.back().min[b] = partition.min_block_weight(b);
    }
  }

  for (std::size_t i = intermediate_ks.size(); i > 0; --i) {
    const BlockID k = intermediate_ks[i - 1];
    steps[i - 1].max = aggregate_weights(k, steps[i].max);
    if (!steps[i].min.empty()) {
      steps[i - 1].min = aggregate_weights(k, steps[i].min);
    }
  }
  return steps;
}

VcycleDeepMultilevelPartitioner::VcycleDeepMultilevelPartitioner(
    const Graph &input_graph, const Context &input_ctx
)
    : _input_graph(input_graph),
      _input_ctx(input_ctx) {}

PartitionedGraph VcycleDeepMultilevelPartitioner::partition() {
  // Need two copies of the same thing since BlockID and NodeID could be different types
  StaticArray<NodeID> communities;
  StaticArray<BlockID> partition(_input_graph.n());

  auto steps = compute_vcycle_block_weights(_input_ctx.partition, _input_ctx.partitioning.vcycles);
  Context ctx = _input_ctx;
  ctx.partitioning.mode = PartitioningMode::DEEP;

  PartitionContext prev_p_ctx = {};

  for (std::size_t i = 0; i < steps.size(); ++i) {
    ctx.partition.set_epsilon(-1.0);
    ctx.partition.setup(_input_graph, std::move(steps[i].max));
    if (!steps[i].min.empty()) {
      ctx.partition.setup_min_block_weights(std::move(steps[i].min));
    }

    DBG << "Block weights: ";
    for (BlockID b = 0; b < ctx.partition.k; ++b) {
      DBG << "w(" << b << "): max: " << ctx.partition.max_block_weight(b);
    }

    auto partitioner = [&] {
      if (communities.empty()) {
        ctx.partitioning.deep_initial_partitioning_mode =
            DeepInitialPartitioningMode::ASYNCHRONOUS_PARALLEL;
        return selection::create_partitioner(_input_graph, ctx);
      }
      ctx.partitioning.deep_initial_partitioning_mode = DeepInitialPartitioningMode::COMMUNITIES;
      return selection::create_deep_partitioner(_input_graph, ctx, {communities, prev_p_ctx});
    }();
    partitioner->enable_metrics_output();
    PartitionedGraph p_graph = partitioner->partition();

    DBG << "Block weights: ";
    for (const BlockID b : p_graph.blocks()) {
      DBG << "w(" << b << "): " << p_graph.block_weight(b)
          << "; max: " << ctx.partition.max_block_weight(b);
    }

    // Make sure that the restricted refinement option actually restricts nodes to their block
    KASSERT(
        !ctx.partitioning.restrict_vcycle_refinement || communities.empty() ||
            [&] {
              std::vector<BlockID> parent(p_graph.k());
              auto child = parent.begin();
              for (BlockID b = 0; b < prev_p_ctx.k; ++b) {
                child = std::fill_n(
                    child, partitioning::compute_final_k(b, prev_p_ctx.k, p_graph.k()), b
                );
              }
              for (NodeID u = 0; u < p_graph.n(); ++u) {
                KASSERT(
                    parent[p_graph.block(u)] == communities[u],
                    "Node " << u << " left its previous block",
                    assert::always
                );
              }
              return true;
            }(),
        "",
        assert::heavy
    );

    if (communities.empty()) {
      communities.resize(p_graph.graph().n());
    }

    tbb::parallel_for<NodeID>(0, p_graph.graph().n(), [&](const NodeID u) {
      communities[u] = p_graph.block(u);
      partition[u] = p_graph.block(u);
    });

    prev_p_ctx = ctx.partition;
  }

  return {_input_graph, _input_ctx.partition.k, std::move(partition)};
}

constinit const PartitionerComponent vcycle_scheme{
    .id = PartitioningMode::VCYCLE,
    .name = "vcycle",
    .capabilities =
        {.storage = component::Storage::ANY,
         .minimum_weights = component::MinimumWeights::SUPPORTED,
         .restricted_communities = true},
    .power_of_two_blocks_only = false,
    .create = [](const Graph &graph,
                 const Context &ctx,
                 const PreviousPartition *) -> std::unique_ptr<Partitioner> {
      return std::make_unique<VcycleDeepMultilevelPartitioner>(graph, ctx);
    },
};

} // namespace kaminpar::shm
