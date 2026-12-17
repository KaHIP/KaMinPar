# Relay Plus refinement

Relay moves several groups of vertices together when a profitable transfer
would overload its destination. A receiving block can make room by forwarding
weight to a third block or by sending weight back. The weights transferred in
each direction can differ.

```sh
./build/apps/KaMinPar input.metis 16 -P relay-plus -t 8 -e 0.03 --no-empty-blocks -o result.part
```

The shared-memory preset starts from `strong` and limits two-way flow to
two rounds with a border region scaling factor of four. Relay then searches
for transfers on each refinement level. On the finest graph with the
requested number of blocks, it also searches larger regions or jointly
optimizes batches of moves. This final search can add substantial runtime.
Existing presets keep their original settings.

| API | Context |
|---|---|
| C++ | `kaminpar::shm::create_relay_plus_context()` |
| C | `kaminpar_create_context_by_preset_name("relay-plus")` |
| Python | `kaminpar.context_by_name("relay-plus")` |

The stage itself is available as `RefinementAlgorithm::RELAY` or `relay` in
`--r-algorithms`. To add the sampled search after the `eco` stages on every
level, run

```sh
./build/apps/KaMinPar input.metis 16 -P eco -t 8 --no-empty-blocks \
  --r-algorithms overload-balancer underload-balancer unconstrained-lp \
    unconstrained-fm overload-balancer underload-balancer relay
```

The search assumes an undirected graph with nonnegative weights and matching
edge weights in both adjacency lists. Relay accepts only strict cut
improvements that satisfy all block-weight bounds at the end of the joint
move. It skips infeasible partitions, so place a balancer before it when
necessary. Relay supports CSR and compressed graphs and skips refinement
when communities restrict moves. Other stages retain their own storage
restrictions. For instance, two-way flow skips compressed levels.
The cut guarantee is relative to the partition entering this stage. Independent
parallel partitioning runs can reach different starting partitions.

## A move that needs two other vertices

Consider three blocks with weights 5, 5 and 3. Each block must have weight
between 3 and 5, and the middle block must weigh exactly 5. Sending a vertex
of weight 2 from the first to the middle block would save ten cut units.
The middle block has two nonadjacent unit-weight vertices that can each move
to the third block at a cost of three cut units. Together the three moves
leave weights 3, 5 and 5 and save four cut units. The example is exercised by
`TwoSeparatedLossesMakeRoomForOneHeavyVertex` in the
[refinement tests](../tests/shm/refinement/relay_refiner_test.cc).

## Searching for transfers

Each round samples boundary vertices by source block. Each vertex proposes
the adjacent block to which it has the strongest connection. The sample
combines high-gain vertices with a reproducible random subset. On large
levels later rounds rescore the sample, moved vertices and nearby
low-degree neighborhoods.

The search builds two kinds of ordered vertex lists. A connected list grows
from one seed using marginal gain divided by the square root of weighted
degree. A scattered list groups vertices that propose the same destination
and orders them by gain per unit of weight. Both lists record cumulative
weight and cut gain at every prefix, including losing prefixes. An edge
inside a moving group stays internal, so the second endpoint corrects the
two charges in the individual gains.

For paths of three to six transfers, a bounded beam search propagates the
weight that must leave the next block. Suffix maxima identify candidate
prefixes that can release enough weight. A path can finish at a block with
available capacity or return to its starting block. Before committing, the
search rechecks all loads and simulates every move using temporary labels.
This accounts for interactions even when several groups touch.

## Selecting two prefixes exactly

Let `give(A)` be the weight above the minimum of block A and `take(A)` the
capacity below its maximum. For transfers A → B of weight x and B → C of
weight y with distinct endpoints, the feasible prefix pairs satisfy

```text
x     ≤ give(A)        y     ≤ take(C)
x − y ≤ take(B)        y − x ≤ give(B)
```

For a swap, C equals A. Only the net transfers matter. The two bounds become
`x − y ≤ min(take(B), give(A))` and `y − x ≤ min(give(B), take(A))`.

The feasible interval of y moves monotonically as x increases. Ignoring
edges between the lists gives an upper bound on the joint gain. A sliding
maximum screens pairs in linear time in their combined length. The search
retains a promising partner per destination and also considers direct moves.

For each retained pair, the [prefix matcher](../kaminpar-shm/refinement/relay/prefix_matcher.cc)
rescans the current labels and stops each list at its first stale vertex.
It sweeps the first prefix and keeps the marginal gains of the second in a
segment tree. Each interval stores its sum and maximum prefix sum. When the
sweep encounters an edge of weight w to the second list, the edge remains cut
if both endpoints move. Discounting the other endpoint's marginal by w, or
by 2w for a swap, corrects every prefix containing that endpoint. A range
query then chooses the best feasible second prefix, including the empty one.

For lists of length at most L, scanning D incident arcs and correcting E
cross-list edges costs O(D + (L + E) log(L + 1)) time and O(L) scratch space.
The optimization is exact for each retained pair of current lists. Sampling,
partner selection and longer paths are heuristic. List generation and search
run in parallel. The final checks and commits run serially against current
labels, so an earlier commit cannot invalidate a later gain calculation.

The idea of coupling directed local searches across blocks has precedent in
[Sanders and Schulz, *Think Locally, Act Globally*](https://arxiv.org/abs/1210.0477).
Relay permits edges between the two transfer lists and accounts for them
during weighted prefix selection under both lower and upper load limits.

## Search limits

The C++ settings live in `ctx.refinement.relay`. The table shows the values
used by `-P relay-plus`. When adding `relay` to another preset, the final
search is off by default. All other limits are the same.

| CLI option | C++ field | Relay Plus |
|---|---|---:|
| `--r-relay-rounds` | `num_rounds` | 4 |
| `--r-relay-seeds` | `num_seed_nodes` | 32 |
| `--r-relay-length` | `max_prefix_length` | 128 |
| `--r-relay-scatter` | `max_scattered_candidates` | 2,048 |
| `--r-relay-hops` | `max_hops` | 6 |
| `--r-relay-final-only` | `final_only` | false |
| `--r-relay-polish` | `polish` | true |

Use one hop for direct transfers, two for paired prefixes and up to six for
longer paths and cycles. A scatter limit of zero restricts each transfer to a
connected group. Setting rounds, seed count or prefix length to zero disables
the stage. A round without a successful move ends the search.

Seed and length budgets taper with the average number of vertices per block.
The search also bounds the number of adjacency entries examined when growing
a list. A vertex whose degree exceeds that budget cannot be a seed. These
limits can leave improvements undiscovered, particularly near hubs.

## Additional refinement on the finest graph

The `--r-relay-polish` flag enables a second search after the sampled rounds
at level zero with the requested block count. Use
`-P relay-plus --r-relay-polish=false` to run just the sampled search with
the same two-way flow budget. The sampling and hop limits in the table
apply to the first search. Disabling Relay also disables the additional
search. For more than 128 blocks, only the sampled search runs because
the additional block graph can have quadratically many routes.

### Transfer regions

On a narrow boundary, a useful move can require changing a long section
of the interface at once. Each boundary vertex chooses the adjacent block
with greatest connection weight. From each recipient's boundary vertices
a separate breadth-first search grows into the source block. Two searches
may explore the same sites. This lets a recipient take a connected region
across a junction even if some of its vertices lie closer to a different
recipient. Within each region, let
S be the vertices offered from block A to block B. Moving S alone gains
`w(S,B) − w(S,A ∖ S)`. Connections to blocks other than A and B have no
effect. A binary cut finds the best group in this region before balancing.
The cut solver packs the residual arcs of each site into contiguous rows
and visits them in reverse insertion order.

An optimal group can be too heavy for B. For a group of mass M and gain
G, maximize `M · gain(T) − G · mass(T)` over its subsets T. Both endpoints
score zero. A strictly better subset gives a denser first piece. Recurse on
the remaining vertices with the first piece fixed in B. This gives
breakpoints for the existing prefix search. The residual network also
identifies whole components that can move at no further cut cost. Those
components can release capacity for a transfer through a different border.
Both steps only produce orders. Relay rechecks the coupled moves on the
current partition before committing.

Each source divides its budget among recipients in proportion to their
boundary seed counts. The first pass grows up to 192 hops and targets the
average block size. A repair pass uses 96 hops and one quarter of that size.
The boundary itself and a minimum target of 128 sites per search can exceed
these soft limits. All regions of one source together use at most 1,048,576
sites and 8,388,608 incident adjacency entries per pass, counting overlaps.
A transfer path checks the original block of every site. A prefix search
stops when it reaches a site claimed by another transfer.

On thicker interfaces with at least one boundary vertex per 24 vertices
and at least 16 incident edges per boundary vertex on average, the search
starts with one interior layer shared among recipients. Up to five more
passes use the boundary alone. A credit of one cut unit per four units
of mass released helps expose transfers to make room. Only the original
cut counts for acceptance.

### Balanced batches

On unit vertex weights, if at least a fifth of the vertices touch another
block, the search uses up to 128 rounds of balanced batches in place of
region construction. Each vertex makes at most one offer. The exact
correction for moving both endpoints of an edge of weight w, from blocks
a and c to b and d, is `w · ([a = c] + [b = d] − [a = d] − [b = c])`
relative to adding the two individual gains. The conservative estimate
charges every negative correction to the lower-priority offer. These
credits lower-bound the true gain of every subset.

The search sorts offers between each ordered pair of blocks by credit and
selects prefixes by an integral min-cost circulation. A reservoir arc per
block bounds its net change in load. Among maximum-credit solutions the
solver favors more transfers. Only a group of equal credits that straddles
a selected prefix needs a priority tie break. The block prices from that
optimization guide the next round's destination choices.

When the prices differ by at most two cut units, adjacent bidders can
split potential positive corrections. If this gives no improvement, the
search retries with conservative credits. When prices differ more, the
search first solves the conservative problem and then recalculates offers
against those winners. It takes the better of the two batches. Only exact
gains with all edge interactions decide acceptance. A neutral batch is
tentative and is rolled back unless the following batch lowers the cut.
Unsuccessful refinement therefore leaves all labels unchanged.

The dense FM gain cache maintains incident weights as neighbors move.
It is used when the table fits in 2 GiB and has at most twice the number
of adjacency entries plus eight entries per vertex. Larger tables fall
back to rescanning the adjacency lists. With cached connections and unit
edge weights, a vertex's external degree bounds its connection to any other
block. The search skips vertices that cannot qualify even if all external
neighbors were in the cheapest block. With at most 64 blocks it uses a bit
mask to visit destinations with positive connection in increasing block
order.
