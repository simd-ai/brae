#pragma once
// A captured graph replays after a buffer it names comes back at another address: the nodes naming the old block are
// rewritten to the same offset in the new one, in the graph and its executable, so nothing is captured again.

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <vector>

namespace brae
{

// the nodes of a graph that name its buffers, made at its first move (graph_relocate.cu)
struct GraphIndex;

// the buffers a captured graph names that may move between launches, in a fixed order
struct GraphBuffers
{
    std::vector<const void*> at;
    std::vector<std::size_t> bytes;
    // held by the graph's own list: a move rewrites the nodes listed there alone, not every node of the graph
    std::shared_ptr<GraphIndex> index;
    void clear()
    {
        at.clear();
        bytes.clear();
        index.reset();
    }
    void add(
        const void* p,
        std::size_t n)
    {
        at.push_back(p);
        bytes.push_back(n);
    }
};

enum class GraphMove
{
    same,
    relocated,
    recapture
};

// `graphs`: the instantiated graph, then each conditional body. recapture where a size changed or a node naming a moved buffer
// cannot be rewritten; BRAE_GRAPH_RELOCATE=0 recaptures every move
GraphMove graphRelocate(
    const std::vector<cudaGraph_t>& graphs,
    cudaGraphExec_t exec,
    GraphBuffers& held,
    const GraphBuffers& now,
    const char* who);

// a kernel whose struct arguments hold only pointers and small values in each 8-byte word: its structs are rewritten too.
// Another kernel's struct naming a moved buffer makes the graph recapture
void graphRelocateStructsOf(
    const void* kernel);

// what the rewrites cost, for the census and the tests
struct GraphRelocateCounts
{
    long relocations = 0;
    long nodes = 0;
    long recaptures = 0;
    double seconds = 0.0;
};
GraphRelocateCounts& graphRelocateCounts();

} // namespace brae
