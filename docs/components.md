# Partitioning components

Use a family's `catalog.h` to look up algorithm IDs, names and capabilities.
Only the selectors can invoke the catalog's factories. Include the shared-memory
or distributed `component_selection.h` and the interface of the component you
want to construct. The selectors check prerequisites known at construction,
such as a power-of-two block count or a previous partition for a deep V-cycle pass.

Bind a reusable worker to the inputs of each invocation. `bind(graph)` checks
the current graph representation. `bind(graph, partition)` also checks minimum
block weights for the current subproblem. `bind(graph, partition, communities)`
additionally checks whether the worker can respect a nonempty community assignment.

Storage describes the input graph at a stage. Use `Storage::ANY` when the
component accepts every graph representation supported by the framework. For
example, shared-memory LP and FM use the common graph dispatcher to run the same
kernel for each concrete graph class. Adding a class to that dispatcher also
makes it eligible for these refiners.

Use an explicit mask such as `Storage::CSR | Storage::COMPRESSED` when a
component has implementations for specific representations. Unconstrained FM
uses a cached rebalancer explicitly instantiated for those two graph classes.
Use a single flag for a storage-specific algorithm. For example, two-way flow
can refine CSR levels during uncoarsening and skips compressed levels. The
initial bipartitioner pool can materialize a CSR copy before invoking a CSR-only
worker.

`MinimumWeights::SUPPORTED` means the stage can run with lower block-weight
bounds. For example, LP checks the lower bound before moving weight out of a
block. The underload balancer can also repair an existing deficit.

## Adding a tuning option

For shared-memory LP refinement, add the field and default to
`LabelPropagationRefinementContext` in `include/kaminpar.h`. Bind
it in `create_lp_refinement_options()` in `kaminpar-cli/kaminpar_arguments.cc`.
The refiner receives its typed settings through its constructor. For distributed
components, the corresponding files are `include/dkaminpar.h`
and `kaminpar-cli/dkaminpar_arguments.cc`. A preset only needs an assignment
when it overrides the field's default.

The public C++ configuration composes these typed settings. One possible override is shown below.

```cpp
auto config = kaminpar::shm::create_default_context();
config.refinement.lp.num_iterations = 2;
kaminpar::KaMinPar partitioner(8, std::move(config));
```

## Adding a built-in algorithm

Give the algorithm a stable ID and canonical name in its family. The family
catalog associates the ID with its factory, capabilities, and any CLI aliases.
For a shared-memory refiner, see the descriptor in
`kaminpar-shm/refinement/lp/lp_refiner.cc` and the built-in list in
`kaminpar-shm/refinement/catalog.cc`. Pass settings used by the algorithm
through its constructor. Supply graph- and subproblem-specific state at the
stage call. Families that create children also receive the configuration or
factories for those children.

The shared-memory refinement pipeline preserves stage order and reuses the
implementation when an ID appears more than once. The distributed pipeline
keeps graph-bound factories so that they can reuse allocations across levels.

A shared-memory refiner may override `initialize(const Graph &)` to select
a storage-specific implementation or size per-node scratch space. The driver
calls it immediately before every refinement pass, even for repeated entries
on the same graph. In `refine(PartitionedGraph &, const PartitionContext &)`,
read the current labels and bounds. An earlier stage may have changed the
partition since the preceding pass. Coarseners initialize once per hierarchy,
while distributed refiners can prepare state from their bound partition.
