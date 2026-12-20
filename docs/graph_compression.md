# Graph Compression

The shared-memory partitioner compresses the input graph by default. Pass `--no-compress` to keep CSR.

With the default `--node-order deg-buckets`, KaMinPar rearranges CSR rows by degree. On compressed input it keeps the original node IDs to preserve small gaps between neighbors. The default label propagation clusterer groups visits by degree using a temporary array with one node ID per non-isolated vertex. This leaves the encoded rows and output numbering intact. Use `--node-order natural` to disable degree grouping. Neighborhood sorting and parallel execution can still affect the cut at a fixed seed.

Reordered CSR places isolated vertices at the end and sets them aside during partitioning. On compressed input the degree-based visit order skips isolated vertices. The clusterer groups them separately within the cluster weight and community limits to keep them from adding unnecessary coarsening levels.

The `strong` and `largek-strong` presets and their flow aliases default to CSR so two-way flow refinement can run on the finest level. Use `-c` or `--compress` to override the preset. The CLI uses CSR whenever `--validate`, `--ignore-node-weights` or `--ignore-edge-weights` is requested. The distributed partitioner's defaults are unchanged.

The compressed edge array uses byte offsets. If its payload reaches 4 GiB, use `-DKAMINPAR_64BIT_EDGE_IDS=ON` even if the edge count fits in 32 bits. File readers report an error if offsets exceed the configured range. The partitioner's `copy_graph` falls back to CSR in that case.

## Compress an Uncompressed Graph

With the default context, `KaMinPar::copy_graph` compresses the supplied CSR arrays directly. Set `partitioner.context().compression.enabled = false` before copying to request CSR. The C equivalent is `kaminpar_set_compression(partitioner, false)`. Borrowing arrays keeps them in CSR, and `set_graph` preserves an existing graph's representation. Neither operation changes the preference for subsequent copies.

To construct a compressed graph independently of the partitioner, use the sequential or parallel compression interface.

```cpp
#include <kaminpar.h>

using namespace kaminpar::shm;

// To compress a graph in CSR format sequentially.
Graph graph = compress(
    std::span<const EdgeID> nodes,
    std::span<const NodeID> edges,
    std::span<const NodeWeight> node_weights = {},
    std::span<const EdgeWeight> edge_weights = {}
);

// To compress a graph in CSR format in parallel.
Graph graph = parallel_compress(
    std::span<const EdgeID> nodes,
    std::span<const NodeID> edges,
    std::span<const NodeWeight> node_weights = {},
    std::span<const EdgeWeight> edge_weights = {}
);
```

## Compress a Graph during I/O

The default CLI reader (`-f metis-parallel`) splits the input into windows of complete rows. Workers count the rows to determine vertex IDs, compress neighborhoods in parallel, and copy the encoded chunks to their final offsets. The reader releases consumed input pages as it advances. Scratch space depends on the number of workers and the longest rows. Explicit edge weights are checked until the first non-unit weight is found so that all-unit inputs can use the unweighted encoding. The reader never materializes a full CSR during compression. Use `-f metis` for sequential input or `-f parhip` for parallel binary input.

In C++, `read_graph` returns a compressed graph by default. Passing `false` requests CSR, including when reading a compatible [compressed binary](graph_file_format.md#compressed-graph-file-format). The optional fourth argument controls node ordering and defaults to `NodeOrdering::NATURAL`. In Python, use `load_graph(..., compress=False)` for CSR.

```cpp
#include <kaminpar_io.h>

using namespace kaminpar::shm::io;

auto graph = read_graph("graph.metis", GraphFileFormat::METIS);
auto csr = read_graph("graph.metis", GraphFileFormat::METIS, false);
```

## Compress a Graph using the Builder Interface

The compressed graph builder is the most powerful method of creating a compressed graph as it does not require a specific uncompressed graph layout as opposed to the previous two methods. We provide three builders to construct compressed graphs: a sequential graph builder, a parallel two-pass graph builder, and a parallel single-pass graph builder that requires random access on the graph to compress.

### Sequential Graph Builder

This section outlines how to use the sequential builder to compress graphs. For usage examples, please refer to the end of this section.

To begin using the `CompressedGraphBuilder`, you must first instantiate the class by providing information about the graph to compress. The constructor requires the number of nodes and edges in the graph you intend to compress. Additionally, you need to specify whether the graph includes node or edge weights. There is also an option to indicate if the nodes are stored in degree-bucket order, which is not related to graph compression and can therefore be safely ignored, i.e., set to `false`.

```cpp
#include <kaminpar.h>

using namespace kaminpar::shm;

CompressedGraphBuilder builder(
    NodeID num_nodes,
    EdgeID num_edges,
    bool has_node_weights,
    bool has_edge_weights,
    bool sorted = false
);
```

Once the `CompressedGraphBuilder` is initialized, you can proceed to add nodes to the builder one by one using the `add_node` method. It is required to add the nodes in increasing order, starting from node `0`, followed by node `1`, and so forth. The `add_node` method supports multiple formats for specifying neighborhoods:

```cpp
// Adds the next node by specifying its adjacent nodes.
builder.add_node(
    std::span<NodeID> neighbors
);

// Adds the next node by specifying its adjacent nodes
// and corresponding edge weights.
builder.add_node(
    std::span<std::pair<NodeID, EdgeWeight>> neighborhood
);

// Adds the next node by separately specifying its adjacent
// nodes and corresponding edge weights.
builder.add_node(
    std::span<NodeID> neighbors,
    std::span<EdgeWeight> edge_weights
);
```

In addition to adding nodes, you have the option to assign weights to individual nodes using the `add_node_weight` method. Unlike the `add_node` method, `add_node_weight` does not require nodes to be added in any specific order. Note that this method can only be used if the `CompressedGraphBuilder` was constructed with `has_node_weights` set to `true`. Nodes that are not explicitly assigned a weight will default to a weight of one.

```cpp
builder.add_node_weight(NodeID node, NodeWeight weight);
```

After all nodes and optionally their weights have been added, you finalize the compression process by calling the `build()` method. This method constructs and returns the `CompressedGraph` object. It is important to note that once `build()` is invoked, the `CompressedGraphBuilder` instance cannot be reused to create another compressed graph. If you need to compress a different graph, you must instantiate a new `CompressedGraphBuilder`.

```cpp
Graph compressed_graph = builder.build();
```

#### Example Usage

```cpp
#include <kaminpar.h>

using namespace kaminpar::shm;

Graph create_cycle(NodeID num_nodes, NodeWeight node_weight, EdgeWeight edge_weight) {
    CompressedGraphBuilder builder(num_nodes, 2 * num_nodes, true, true);

    std::vector<std::pair<NodeID, EdgeWeight>> neighborhood;
    for (NodeID node = 0; node < num_nodes; ++node) {
        NodeID prev_adjacent_node = (node > 0) ? (u - 1) : (num_nodes - 1);
        NodeID next_adjacent_node = (u + 1) % num_nodes;

        neighborhood.clear();
        neighborhood.emplace_back(prev_adjacent_node, edge_weight);
        neighborhood.emplace_back(next_adjacent_node, edge_weight);

        builder.add_node(neighborhood)
        builder.add_node_weight(node, node_weight);
    }

    return builder.build();
}
```

### Parallel Graph Builder

We provide two parallel graph builders: a single-pass builder and a two-pass builder. The single-pass builder is faster, as it compresses the graph only once. However, it requires neighborhoods to be provided in a random-access manner. If this is not possible, the two-pass builder serves as a more flexible alternative.

#### Single-Pass Builder

The single-pass builder allows you to create a compressed graph in one pass. This approach is the most efficient for scenarios where you can provide the necessary information about the neighborhoods in a random-access fashion. Internally, we use Intel's Threading Building Blocks (TBB) as a parallelization library, allowing the use of `tbb::task_arena` or similar TBB constructs to configure the task scheduler. There is also an option to indicate if the nodes are stored in degree-bucket order, which is not related to graph compression and can therefore be safely ignored, i.e., set to `false`.

```cpp
#include <kaminpar.h>

using namespace kaminpar::shm;

NodeID num_nodes = ...;
EdgeID num_edges = ...;

// Create a function object that returns the degree of a node upon calling
// (in this case a lambda expression).
auto fetch_degree = [&](NodeID u) -> NodeID {
    /* Return the degree of node u. */
};

// Create a function object that fills a buffer with the adjacent nodes of
// a node upon calling.
auto fetch_neighborhood = [&](NodeID u, std::span<NodeID> adjacent_nodes) -> void {
    /* Fill adjacent_nodes with the neighbors of node u. */
};

Graph graph = parallel_compress(
    num_nodes,
    num_edges,
    fetch_degree,
    fetch_neighborhood,
    std::span<const NodeWeight> node_weights = {},
    bool sorted = false
);
```

To compress graphs with edge weights, use the `parallel_compress_weighted` method that requires you to fill a `std::span<std::span<NodeID, EdgeWeight>>` when `fetch_neighborhood` is called.

#### Two-Pass Builder

The two-pass builder allows you to create a compressed graph in two passes, which is slower than the single-pass builder. However, this builder is useful when the neighborhood cannot be provided in a random-access fashion as required by the single-pass builder. Below, we outline how to use the two-pass builder. Note that the `register_neighborhood` and `add_neighborhood` methods are run sequentially and are thread-safe. To take advantage of task parallelism, you need to call these methods in parallel.

To begin using the `ParallelCompressedGraphBuilder`, you must first instantiate the class by providing information about the graph to compress. The constructor requires the number of nodes and edges in the graph you intend to compress. Additionally, you need to specify whether the graph includes node or edge weights. There is also an option to indicate if the nodes are stored in degree-bucket order, which is not related to graph compression and can therefore be safely ignored, i.e., set to `false`.


```cpp
#include <kaminpar.h>

using namespace kaminpar::shm;

ParallelCompressedGraphBuilder builder(
    NodeID num_nodes,
    EdgeID num_edges,
    bool has_node_weights,
    bool has_edge_weights,
    bool sorted = false
);
```

In the first pass, register the neighborhoods of each node by calling `register_neighborhood`, which can be called in an arbitrary node order. This method supports multiple formats for specifying neighborhoods:

```cpp
// Register a node by specifying its adjacent nodes.
builder.register_neighborhood(
    NodeID node,
    std::span<NodeID> neighbors
);

// Register a node specifying its adjacent nodes
// and corresponding edge weights.
builder.register_neighborhood(
    NodeID node,
    std::span<std::pair<NodeID, EdgeWeight>> neighborhood
);

// Register a node by separately specifying its adjacent
// nodes and corresponding edge weights.
builder.register_neighborhood(
    NodeID node,
    std::span<NodeID> neighbors,
    std::span<EdgeWeight> edge_weights
);
```

After registering all neighborhoods, compute the offsets into the edge array for each node by calling `compute_offsets`. This step is necessary to prepare the internal data structures for the second pass.

```cpp
builder.compute_offsets();
```

In the second pass, add the neighborhoods of each node by calling `add_neighborhood`. This method populates the internal data structures with the actual neighborhood data. Similar to `register_neighborhood`, the method can be called in an arbitrary node order and there are multiple overloads:

```cpp
// Add a node by specifying its adjacent nodes.
builder.add_neighborhood(
    NodeID node,
    std::span<NodeID> neighbors
);

// Add a node specifying its adjacent nodes
// and corresponding edge weights.
builder.add_neighborhood(
    NodeID node,
    std::span<std::pair<NodeID, EdgeWeight>> neighborhood
);

// Add a node by separately specifying its adjacent
// nodes and corresponding edge weights.
builder.add_neighborhood(
    NodeID node,
    std::span<NodeID> neighbors,
    std::span<EdgeWeight> edge_weights
);
```

In addition to adding nodes, you have the option to assign weights to individual nodes using the `add_node_weight` method. Note that this method can only be used if the `ParallelCompressedGraphBuilder` was constructed with `has_node_weights` set to `true`. Nodes that are not explicitly assigned a weight will default to a weight of one.

```cpp
builder.add_node_weight(NodeID node, NodeWeight weight);
```

After all nodes have been added, build the compressed graph by calling `build()`. This method finalizes the compressed graph and returns it. Note that once `build()` is invoked, the `ParallelCompressedGraphBuilder` instance cannot be reused to create another compressed graph. If you need to compress a different graph, you must instantiate a new instance.

```cpp
Graph graph = builder.build();
```

## Codec and traversal options

Fresh builds with 32-bit node IDs and weights enable `ADAPTIVE` and `FIXED` by default, including builds with 64-bit edge IDs. AdaptiveGap encodes graphs without edge weights. Graphs with edge weights use StreamVByte. Builds with 64-bit node IDs or weights, including combined builds with dKaMinPar, default to VarInt.

Use a separate build directory for each configuration. To read files created with the previous default VarInt codec, use the original ID and weight widths and build with AdaptiveGap disabled.

```sh
cmake -S . -B build-varint -DCMAKE_BUILD_TYPE=Release -DKAMINPAR_COMPRESSION_ADAPTIVE=OFF
cmake --build build-varint --target KaMinParApp
```

Each name below takes the prefix `KAMINPAR_COMPRESSION_`. Selecting `STREAMVBYTE_ENCODING`, `BATCH`, `ANCHOR` or `PREFIX` in a fresh build disables the AdaptiveGap default. Selecting `BLOCKS` disables `FIXED`.

| Option | Effect |
| --- | --- |
| `LP_REUSE` | Decode unweighted rows of up to 256 neighbors into stack storage once per visit in clustering and unrestricted balanced label propagation. Larger rows use the ordinary iterator unless `ADAPTIVE` is enabled. Rows with edge weights always use the ordinary iterator. |
| `STREAMVBYTE_ENCODING` | Select the existing StreamVByte codec for residuals with at least three gaps. |
| `BATCH` | Enable StreamVByte and LP reuse. Decode groups of 16 residual gaps into the row buffer on AVX2, with a scalar fallback. |
| `ANCHOR` | Enable StreamVByte and start unweighted residuals at the first neighbor already encoded in the row or part. Can be combined with `BATCH`. |
| `ADAPTIVE` | Enable `BATCH` and `ANCHOR`. Select one of 16 bit-width sets for each unweighted residual stream. Short streams can omit zero control bytes. |
| `PREFIX` | Use a prefix length for degree, interval and neighbor varints. Incompatible with StreamVByte. |
| `BLOCKS` | Store 28 row ranges per cache line when this saves space and all groups fit in 16-bit relative offsets. Raw access materializes flat offsets. |
| `FIXED` | Use fixed-width loads and masks on flat offsets. Incompatible with `BLOCKS`. |

StreamVByte requires 32-bit node IDs and weights. Prefix varints require 32-bit node IDs. The `ANCHOR`, `ADAPTIVE` and `PREFIX` formats each have a separate compressed binary signature. Read those files with the same codec used to write them. Reuse, batched traversal and offset options preserve the binary format of the selected codec.

The adaptive width sets and batched prefix sums follow [Ginger's compression design](https://github.com/google/ginger/blob/main/ginger/docs/graph_storage.md). The implementation retains KaMinPar's interval sections, first-neighbor encoding and high-degree parts.

The adaptive iterator decodes up to 16 residual neighbors at a time. It carries the payload position across batches and stops invoking the callback immediately when requested. Short unweighted LP visits reuse the degree and decode into a padded scratch buffer. Only the valid neighbors are visible to the visitor. The padding belongs to the scratch buffer and does not change the stored graph.

With `ADAPTIVE`, LP can also reuse an unweighted row of 257 through 262,144 neighbors. This uses a temporary allocation of up to 1 MiB per active visit. The allocation ends with the visit. Larger rows stream through the ordinary iterator.

The build selects instructions at compile time. AVX2 accelerates gap groups and writes eight consecutive IDs per iteration for short LP intervals. AVX-512F widens those stores to 16 IDs. On x86-64 with AVX2 and BMI2, the adaptive decoder uses PEXT for the first neighbor and multi-byte IDs. It can also read both fields of a short LP interval from one word. AVX-512 VBMI2 with VL can expand sparse controls in one instruction.

The scalar implementation reads the same files. When building for other CPUs, disable native tuning with `-DKAMINPAR_BUILD_WITH_MTUNE_NATIVE=OFF` and choose compiler flags supported by the target.
