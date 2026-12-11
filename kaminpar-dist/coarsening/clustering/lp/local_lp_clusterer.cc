/*******************************************************************************
 * Label propagation clustering that only clusters node within a PE (i.e.,
 * ignores ghost nodes).
 *
 * @file:   local_lp_clusterer.cc
 * @author: Daniel Seemaier
 * @date:   30.09.2021
 ******************************************************************************/
#include "kaminpar-dist/coarsening/clustering/lp/local_lp_clusterer.h"

#include "kaminpar-dist/catalog.h"
#include "kaminpar-dist/algorithms/distributed_label_propagation.h"
#include "kaminpar-dist/graph/synchronization.h"

namespace kaminpar::dist {
namespace {

struct LocalLPClusteringConfig : public LabelPropagationConfig {
  using ClusterID = NodeID;
  using ClusterWeight = NodeWeight;
};

struct LocalLPClusteringMemoryContext
    : public LabelPropagationMemoryContext<LocalLPClusteringConfig::RatingMap> {
  OwnedRelaxedClusterWeightVector<NodeID, NodeWeight>::ClusterWeights cluster_weights;
};

template <typename Graph>
class LocalLPClusteringImpl final
    : public LabelPropagation<LocalLPClusteringImpl<Graph>, LocalLPClusteringConfig, Graph>,
      public NonatomicClusterVectorRef<NodeID, NodeID>,
      public OwnedRelaxedClusterWeightVector<NodeID, NodeWeight> {
  SET_DEBUG(false);

  using Base = LabelPropagation<LocalLPClusteringImpl<Graph>, LocalLPClusteringConfig, Graph>;
  using ClusterBase = NonatomicClusterVectorRef<NodeID, NodeID>;
  using ClusterWeightBase = OwnedRelaxedClusterWeightVector<NodeID, NodeWeight>;

  using Config = LocalLPClusteringConfig;
  using ClusterID = Config::ClusterID;

public:
  LocalLPClusteringImpl(const LocalLabelPropagationCoarseningContext &config)
      : _ignore_ghost_nodes(config.ignore_ghost_nodes),
        _keep_ghost_clusters(config.keep_ghost_clusters) {
    set_max_num_iterations(config.num_iterations);
    Base::set_max_degree(config.active_high_degree_threshold);
    Base::set_max_num_neighbors(config.max_num_neighbors);
  }

  void setup(LocalLPClusteringMemoryContext &memory_context) {
    Base::setup(memory_context);
    ClusterWeightBase::setup_cluster_weights(std::move(memory_context.cluster_weights));
  }

  LocalLPClusteringMemoryContext release() {
    return {
        Base::release(),
        ClusterWeightBase::take_cluster_weights(),
    };
  }

  void preinitialize(const NodeID num_nodes) {
    Base::preinitialize(num_nodes, num_nodes);
  }

  void initialize(const Graph &graph) {
    Base::allocate();
    ClusterWeightBase::allocate_cluster_weights(_ignore_ghost_nodes ? graph.n() : graph.total_n());
    Base::initialize(&graph, graph.n());
  }

  void set_max_cluster_weight(const GlobalNodeWeight max_cluster_weight) {
    _max_cluster_weight = max_cluster_weight;
  }

  void compute_clustering(StaticArray<NodeID> &clustering, const Graph &graph) {
    init_clusters_ref(clustering);
    initialize(graph);

    // initialize ghost nodes
    if (!_ignore_ghost_nodes) {
      init_ghost_nodes();
    }

    DBG << "Computing clustering on graph with " << graph.global_n()
        << " nodes (local: " << graph.n() << ", ghost: " << graph.ghost_n()
        << "), max cluster weight " << _max_cluster_weight << ", and at most "
        << _max_num_iterations << " iterations";

    std::size_t iteration;
    for (iteration = 0; iteration < _max_num_iterations; ++iteration) {
      if (Base::perform_iteration() == 0) {
        break;
      }
    }
    DBG << "Converged / stopped after " << iteration << " iterations";

    // Choose an owned member as representative before removing ghost labels. An old
    // cluster ID may belong to a node that has left that cluster, so reusing node IDs
    // directly during cleanup can accidentally merge otherwise separate clusters.
    if (!_ignore_ghost_nodes) {
      StaticArray<NodeID> representatives(graph.total_n(), kInvalidNodeID);
      for (const NodeID u : graph.nodes()) {
        auto &representative = representatives[cluster(u)];
        if (representative == kInvalidNodeID) {
          representative = u;
        }
      }
      graph.pfor_nodes([&](const NodeID u) {
        const ClusterID old_cluster = cluster(u);
        move_node(
            u,
            !_keep_ghost_clusters && graph.is_ghost_node(old_cluster) ? u
                                                                      : representatives[old_cluster]
        );
      });
    }
  }

  void set_max_num_iterations(const std::size_t max_num_iterations) {
    _max_num_iterations =
        (max_num_iterations == 0) ? std::numeric_limits<std::size_t>::max() : max_num_iterations;
  }

  void init_ghost_nodes() {
    tbb::parallel_for(_graph->n(), _graph->total_n(), [&](const NodeID ghost) {
      const ClusterID cluster = initial_cluster(ghost);
      init_cluster(ghost, cluster);
      init_cluster_weight(ghost, initial_cluster_weight(cluster));
    });
  }

  //
  // Called from base class
  //

  [[nodiscard]] NodeID initial_cluster(const NodeID u) {
    return u;
  }

  [[nodiscard]] NodeWeight initial_cluster_weight(const NodeID cluster) {
    return _graph->node_weight(cluster);
  }

  [[nodiscard]] NodeWeight max_cluster_weight(const NodeID) {
    return _max_cluster_weight;
  }

  [[nodiscard]] bool accept_neighbor(const NodeID u, const NodeID v) {
    return (_partition == nullptr || _partition[u] == _partition[v]) &&
           (_ignore_ghost_nodes == false || _graph->is_owned_node(v));
  }

  [[nodiscard]] bool activate_neighbor(const NodeID u) {
    return _graph->is_owned_node(u);
  }

  using Base::_graph;
  NodeWeight _max_cluster_weight = std::numeric_limits<NodeWeight>::max();
  std::size_t _max_num_iterations;
  bool _ignore_ghost_nodes;
  bool _keep_ghost_clusters;

  const BlockID *_partition = nullptr;
};

} // namespace

struct LocalLPClusterer::Workspace {
  ReifiedGraphComponent<LocalLPClusteringImpl> kernels;
  LocalLPClusteringMemoryContext memory;
};

LocalLPClusterer::LocalLPClusterer(const LocalLabelPropagationCoarseningContext &config)
    : _workspace(std::make_unique<Workspace>()),
      _config(config) {}

LocalLPClusterer::LocalLPClusterer(LocalLPClusterer &&) = default;

LocalLPClusterer &LocalLPClusterer::operator=(LocalLPClusterer &&) = default;

LocalLPClusterer::~LocalLPClusterer() = default;

void LocalLPClusterer::set_communities(const StaticArray<BlockID> &communities) {
  _partition = communities.data();
}

void LocalLPClusterer::clear_communities() {
  _partition = nullptr;
}

void LocalLPClusterer::set_max_cluster_weight(const GlobalNodeWeight weight) {
  _max_cluster_weight = weight;
}

void LocalLPClusterer::cluster_local(
    StaticArray<NodeID> &clustering, const DistributedGraph &graph
) {
  const NodeID num_nodes = graph.total_n();
  graph.reified([&]<typename Graph>(const Graph &concrete_graph) {
    auto &impl = _workspace->kernels.ensure<Graph>(_config);
    impl._partition = _partition;
    impl.set_max_cluster_weight(_max_cluster_weight);
    impl.preinitialize(num_nodes);
    impl.setup(_workspace->memory);
    impl.compute_clustering(clustering, concrete_graph);
    _workspace->memory = impl.release();
  });
}

void LocalLPClusterer::cluster(StaticArray<GlobalNodeID> &labels, const DistributedGraph &graph) {
  StaticArray<NodeID> local_labels(graph.total_n(), static_array::noinit);
  cluster_local(local_labels, graph);
  graph.pfor_nodes([&](NodeID u) { labels[u] = graph.local_to_global_node(local_labels[u]); });
  if (mpi::get_comm_size(graph.communicator()) > 1) {
    graph::synchronize_ghost_node_clusters(graph, {labels.data(), labels.size()});
  }
}

constinit const ClusteringComponent local_lp_clusterer_component{
    .id = ClusteringAlgorithm::LOCAL_LP,
    .name = "local-lp",
    .aliases = {},
    .description = "Run label propagation locally on each rank.",
    .capabilities =
        {.storage = component::Storage::ANY,
         .minimum_weights = component::MinimumWeights::UNSUPPORTED,
         .restricted_communities = false},
    .make = [](const CoarseningContext &config,
               const ParallelContext &) -> std::unique_ptr<Clusterer> {
      return std::make_unique<LocalLPClusterer>(config.local_lp);
    },
};

} // namespace kaminpar::dist
