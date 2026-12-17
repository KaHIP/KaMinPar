/*******************************************************************************
 * Context structs.
 *
 * @file:   context.h
 * @author: Daniel Seemaier
 * @date:   13.03.2023
 ******************************************************************************/
#pragma once

#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>

// Parts of this header are part of the public interace:
#include "kaminpar-shm/kaminpar.h"

namespace kaminpar::shm {

struct InitialPoolRepetitionLimits {
  int min;
  int max;
  int non_adaptive;
};

InitialPoolRepetitionLimits
initial_pool_repetition_limits(const InitialPoolPartitionerContext &pool, BlockID k);

//
// String to enum to string conversion
//

std::ostream &operator<<(std::ostream &out, NodeOrdering ordering);

std::unordered_map<std::string, NodeOrdering> get_node_orderings();

std::ostream &operator<<(std::ostream &out, EdgeOrdering ordering);

std::unordered_map<std::string, EdgeOrdering> get_edge_orderings();

std::ostream &operator<<(std::ostream &out, CoarseningAlgorithm algorithm);

std::unordered_map<std::string, CoarseningAlgorithm> get_coarsening_algorithms();

std::ostream &operator<<(std::ostream &out, SparsificationAlgorithm algorithm);

std::unordered_map<std::string, SparsificationAlgorithm> get_sparsification_algorithms();

std::ostream &operator<<(std::ostream &out, ClusteringAlgorithm algorithm);

std::unordered_map<std::string, ClusteringAlgorithm> get_clustering_algorithms();

std::ostream &operator<<(std::ostream &out, ClusterWeightLimit limit);

std::unordered_map<std::string, ClusterWeightLimit> get_cluster_weight_limits();

std::ostream &operator<<(std::ostream &out, LabelPropagationRatingAggregation rating_aggregation);

std::unordered_map<std::string, LabelPropagationRatingAggregation> get_lp_rating_aggregations();

std::ostream &operator<<(std::ostream &out, LabelPropagationIterationOrder iteration_order);

std::unordered_map<std::string, LabelPropagationIterationOrder> get_lp_iteration_orders();

std::ostream &operator<<(std::ostream &out, TwoHopStrategy strategy);

std::unordered_map<std::string, TwoHopStrategy> get_two_hop_strategies();

std::ostream &operator<<(std::ostream &out, const ContractionAlgorithm algorithm);

std::unordered_map<std::string, ContractionAlgorithm> get_contraction_algorithms();

std::ostream &operator<<(std::ostream &out, const ContractionImplementation mode);

std::unordered_map<std::string, ContractionImplementation> get_contraction_implementations();

std::ostream &operator<<(std::ostream &out, RefinementAlgorithm algorithm);

std::unordered_map<std::string, RefinementAlgorithm> get_refinement_algorithms();

std::ostream &operator<<(std::ostream &out, GainCacheStrategy strategy);

std::unordered_map<std::string, GainCacheStrategy> get_gain_cache_strategies();

std::unordered_map<std::string, GainCacheStrategy> get_jet_gain_cache_strategies();

std::ostream &operator<<(std::ostream &out, JetBalancingAlgorithm algorithm);

std::unordered_map<std::string, JetBalancingAlgorithm> get_jet_balancing_algorithms();

std::ostream &operator<<(std::ostream &out, InitialRefinementAlgorithm algorithm);

std::unordered_map<std::string, InitialRefinementAlgorithm> get_initial_refinement_algorithms();

std::ostream &operator<<(std::ostream &out, PartitioningMode mode);

std::unordered_map<std::string, PartitioningMode> get_partitioning_modes();

std::ostream &operator<<(std::ostream &out, DeepInitialPartitioningMode mode);

std::unordered_map<std::string, DeepInitialPartitioningMode> get_deep_initial_partitioning_modes();

std::ostream &operator<<(std::ostream &out, KwayInitialPartitioningMode mode);

std::unordered_map<std::string, KwayInitialPartitioningMode> get_kway_initial_partitioning_modes();

//
// Context structs
//

std::ostream &operator<<(std::ostream &out, const Context &ctx);

std::ostream &operator<<(std::ostream &out, const PartitionContext &p_ctx);

std::ostream &operator<<(std::ostream &out, const PartitioningContext &p_ctx);

std::ostream &operator<<(std::ostream &out, const GraphCompressionContext &c_ctx);

std::ostream &operator<<(std::ostream &out, const CoarseningContext &c_ctx);

std::ostream &operator<<(std::ostream &out, const LabelPropagationCoarseningContext &lp_ctx);

std::ostream &operator<<(std::ostream &out, const InitialPartitioningContext &i_ctx);

std::ostream &operator<<(std::ostream &out, const RefinementContext &r_ctx);

//
// Misc
//

template <typename T> std::string stringify_enum(const T val) {
  std::stringstream ss;
  ss << val;
  return ss.str();
}

} // namespace kaminpar::shm
