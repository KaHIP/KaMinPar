/**
 * @file kaminpar-shm/refinement/catalog.cc
 * @brief Constructs refiners and applies their capability checks.
 */
#include "kaminpar-shm/refinement/catalog.h"

#include "kaminpar-shm/refinement/refiner.h"

#include "kaminpar-common/logger.h"

namespace kaminpar::shm {

std::span<const RefinerComponent> refiner_components() {
  static const RefinerComponent components[]{
      noop_refiner_component,
      overload_refiner_component,
      underload_refiner_component,
      lp_refiner_component,
      ulp_refiner_component,
      fm_refiner_component,
      ufm_refiner_component,
      flow_refiner_component,
      jet_refiner_component,
  };
  return components;
}

namespace {

class CheckedRefiner final : public Refiner {
public:
  CheckedRefiner(const RefinerComponent &component, std::unique_ptr<Refiner> implementation)
      : _component(component),
        _implementation(std::move(implementation)) {}

  std::string name() const final {
    return _implementation->name();
  }

  void initialize(const Graph &graph) final {
    if (!_skip_for_communities && accepts_graph(graph)) {
      _implementation->set_output_prefix(_output_prefix);
      _implementation->set_output_level(_output_level);
      _implementation->initialize(graph);
    }
  }

  bool refine(PartitionedGraph &graph, const PartitionContext &partition) final {
    if (_skip_for_communities) {
      return false;
    }
    if (!accepts_graph(graph.graph())) {
      LOG_WARNING << "Skipping " << _component.name << " on a level with unsupported graph storage";
      return false;
    }
    if (partition.has_min_block_weights() &&
        _component.capabilities.minimum_weights == component::MinimumWeights::UNSUPPORTED) {
      throw std::invalid_argument(
          std::string(_component.name) + " does not support minimum block weights"
      );
    }
    return _implementation->refine(graph, partition);
  }

  void set_communities(const std::span<const NodeID> communities) final {
    const bool skip = !communities.empty() && !_component.capabilities.restricted_communities;
    if (skip && !_skip_for_communities) {
      LOG << "Skipping " << _component.name << " during community-restricted refinement";
    }
    _skip_for_communities = skip;
    if (!_skip_for_communities) {
      _implementation->set_communities(communities);
    }
  }

private:
  bool accepts_graph(const Graph &graph) const {
    if (_component.capabilities.supports_storage(graph.storage())) {
      return true;
    }
    if (_component.skip_unsupported_storage) {
      return false;
    }
    throw std::invalid_argument(
        std::string(_component.name) + " does not support this graph representation"
    );
  }

  RefinerComponent _component;
  std::unique_ptr<Refiner> _implementation;
  bool _skip_for_communities = false;
};

} // namespace

std::unique_ptr<Refiner> make_refiner(const RefinerComponent &entry, RefinerInputs inputs) {
  return std::make_unique<CheckedRefiner>(entry, entry.make(inputs));
}

} // namespace kaminpar::shm
