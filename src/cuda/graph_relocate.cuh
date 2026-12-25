#pragma once
// A captured graph keeps replaying after a buffer it names was handed back and taken again at another address: every
// kernel, memcpy and memset node that names an address inside the buffer's old block is rewritten to the same offset in the
// new one, in the graph and in its executable. No kernel changes and nothing is captured again, so a solve replays the same
// launches on the same values.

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

// `held` is what the graphs name, `now` what they must name. same: nothing moved. relocated: each moved buffer kept its size
// and every node naming it was rewritten; `held` is then `now`. recapture: the lists differ in length, a buffer appeared,
// emptied or changed size, or a node the rewrite cannot take names a moved buffer; the caller captures again. `graphs` is the
// instantiated graph first, then the body graph of each conditional node in it. `who` names the graph in the BRAE_POOL_STATS
// census. BRAE_GRAPH_RELOCATE=0 answers recapture to every move. BRAE_CONTROL_GRAPH_RELOCATE_SKIP=1 is a gate's CONTROL,
// deliberately wrong: the move is taken as done and the graph replays the old addresses
GraphMove graphRelocate(
    const std::vector<cudaGraph_t>& graphs,
    cudaGraphExec_t exec,
    GraphBuffers& held,
    const GraphBuffers& now,
    const char* who);

// a kernel whose by-value struct arguments hold, in each aligned 8-byte word, a pointer or a value no device address can equal
// (small counts, zeroed padding): its structs are rewritten too. A struct argument of any other kernel that names a moved
// buffer makes the graph recapture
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
