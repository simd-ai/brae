// The rewrite of a captured graph's moved buffers (graph_relocate.cuh).

#include "graph_relocate.cuh"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace brae
{

namespace
{

struct Move
{
    std::uintptr_t from = 0;
    std::size_t bytes = 0;
    std::uintptr_t to = 0;
};

std::set<const void*>& structKernels()
{
    static auto& s = *new std::set<const void*>();
    return s;
}

struct Param
{
    std::size_t offset = 0;
    std::size_t size = 0;
};

// a kernel's arguments, from the runtime; null where it does not say
const std::vector<Param>* paramsOf(
    const void* func)
{
    static auto& cache = *new std::map<const void*, std::vector<Param>>();
    const auto hit = cache.find(func);
    if (hit != cache.end()) return &hit->second;
    // a function the runtime does not know has no list to read: not "no arguments"
    cudaFuncAttributes attr;
    if (cudaFuncGetAttributes(&attr, func) != cudaSuccess)
    {
        cudaGetLastError();
        return nullptr;
    }
    std::vector<Param> ps;
    for (std::size_t i = 0;; ++i)
    {
        Param p;
        const cudaError_t e = cudaFuncGetParamInfo(func, i, &p.offset, &p.size);
        if (e != cudaSuccess)
        {
            cudaGetLastError();
            if (e != cudaErrorInvalidValue) return nullptr;
            break;
        }
        ps.push_back(p);
        if (i > 4096) return nullptr;
    }
    return &(cache[func] = std::move(ps));
}

// the held blocks, merged: whether a word lies inside one of them
struct Blocks
{
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> spans;

    bool has(
        std::uintptr_t w) const
    {
        auto it = std::upper_bound(spans.begin(),
                                   spans.end(),
                                   w,
                                   [](std::uintptr_t v, const std::pair<std::uintptr_t, std::uintptr_t>& s) { return v < s.first; });
        if (it == spans.begin()) return false;
        --it;
        return w < it->second;
    }
};

Blocks blocksOf(
    const GraphBuffers& held)
{
    Blocks b;
    for (std::size_t i = 0; i < held.at.size(); ++i)
    {
        if (held.bytes[i] == 0 || held.at[i] == nullptr) continue;
        const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(held.at[i]);
        b.spans.emplace_back(a, a + held.bytes[i]);
    }
    std::sort(b.spans.begin(), b.spans.end());
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> merged;
    for (const auto& s : b.spans)
    {
        if (!merged.empty() && s.first <= merged.back().second)
        {
            merged.back().second = std::max(merged.back().second, s.second);
            continue;
        }
        merged.push_back(s);
    }
    b.spans = std::move(merged);
    return b;
}

} // namespace

struct GraphIndex
{
    struct KernelSlot
    {
        cudaGraphNode_t node = nullptr;
        cudaKernelNodeParams p = {};
        std::vector<std::vector<unsigned char>> values;
        std::vector<void*> args;
        bool dirty = false;
    };
    struct CopySlot
    {
        cudaGraphNode_t node = nullptr;
        cudaMemcpy3DParms p = {};
        bool dirty = false;
    };
    struct SetSlot
    {
        cudaGraphNode_t node = nullptr;
        cudaMemsetParams p = {};
        bool dirty = false;
    };
    // `refused`: a word the rewrite cannot take (a struct of a kernel not registered, an array copy, a child graph's node); a
    // move of its block makes the graph recapture
    enum class Kind
    {
        kernelWord,
        copySrc,
        copyDst,
        setDst,
        refused
    };
    struct Ref
    {
        Kind kind = Kind::refused;
        std::size_t slot = 0;
        std::size_t param = 0;
        std::size_t off = 0;
    };
    std::vector<KernelSlot> kernels;
    std::vector<CopySlot> copies;
    std::vector<SetSlot> sets;
    // every word naming a held block, by the address it holds now
    std::multimap<std::uintptr_t, Ref> refs;
};

namespace
{

using Kind = GraphIndex::Kind;
using Ref = GraphIndex::Ref;

void refuse(
    GraphIndex& idx,
    std::uintptr_t w)
{
    Ref r;
    r.kind = Kind::refused;
    idx.refs.emplace(w, r);
}

// false where the node cannot be listed: the graph then recaptures at any move
bool indexKernel(
    cudaGraphNode_t node,
    const Blocks& blocks,
    GraphIndex& idx,
    bool refusedOnly)
{
    cudaKernelNodeParams p = {};
    if (cudaGraphKernelNodeGetParams(node, &p) != cudaSuccess)
    {
        cudaGetLastError();
        return false;
    }
    if (p.extra != nullptr) return false;
    const std::vector<Param>* params = paramsOf(p.func);
    if (params == nullptr) return false;
    const std::vector<Param>& layout = *params;
    if (!layout.empty() && p.kernelParams == nullptr) return false;
    // a struct of a kernel not known to hold only pointers and small values could hold a pair of ints that reads as one
    const bool structs = structKernels().count(p.func) != 0;
    GraphIndex::KernelSlot slot;
    slot.node = node;
    slot.values.resize(layout.size());
    const std::size_t at = idx.kernels.size();
    bool named = false;
    for (std::size_t i = 0; i < layout.size(); ++i)
    {
        const std::size_t sz = layout[i].size;
        const unsigned char* src = static_cast<const unsigned char*>(p.kernelParams[i]);
        slot.values[i].assign(src, src + sz);
        for (std::size_t off = 0; off + sizeof(std::uintptr_t) <= sz; off += sizeof(std::uintptr_t))
        {
            std::uintptr_t w = 0;
            std::memcpy(&w, slot.values[i].data() + off, sizeof w);
            if (!blocks.has(w)) continue;
            if (refusedOnly || (sz != sizeof(std::uintptr_t) && !structs))
            {
                refuse(idx, w);
                continue;
            }
            Ref r;
            r.kind = Kind::kernelWord;
            r.slot = at;
            r.param = i;
            r.off = off;
            idx.refs.emplace(w, r);
            named = true;
        }
    }
    if (!named) return true;
    slot.p = p;
    slot.p.kernelParams = nullptr;
    idx.kernels.push_back(std::move(slot));
    return true;
}

bool indexCopy(
    cudaGraphNode_t node,
    const Blocks& blocks,
    GraphIndex& idx,
    bool refusedOnly)
{
    cudaMemcpy3DParms p = {};
    if (cudaGraphMemcpyNodeGetParams(node, &p) != cudaSuccess)
    {
        cudaGetLastError();
        return false;
    }
    const std::size_t at = idx.copies.size();
    bool named = false;
    const std::uintptr_t src = reinterpret_cast<std::uintptr_t>(p.srcPtr.ptr);
    const std::uintptr_t dst = reinterpret_cast<std::uintptr_t>(p.dstPtr.ptr);
    if (blocks.has(src))
    {
        if (refusedOnly || p.srcArray != nullptr)
        {
            refuse(idx, src);
        }
        else
        {
            Ref r;
            r.kind = Kind::copySrc;
            r.slot = at;
            idx.refs.emplace(src, r);
            named = true;
        }
    }
    if (blocks.has(dst))
    {
        if (refusedOnly || p.dstArray != nullptr)
        {
            refuse(idx, dst);
        }
        else
        {
            Ref r;
            r.kind = Kind::copyDst;
            r.slot = at;
            idx.refs.emplace(dst, r);
            named = true;
        }
    }
    if (!named) return true;
    GraphIndex::CopySlot slot;
    slot.node = node;
    slot.p = p;
    idx.copies.push_back(slot);
    return true;
}

bool indexSet(
    cudaGraphNode_t node,
    const Blocks& blocks,
    GraphIndex& idx,
    bool refusedOnly)
{
    cudaMemsetParams p = {};
    if (cudaGraphMemsetNodeGetParams(node, &p) != cudaSuccess)
    {
        cudaGetLastError();
        return false;
    }
    const std::uintptr_t dst = reinterpret_cast<std::uintptr_t>(p.dst);
    if (!blocks.has(dst)) return true;
    if (refusedOnly)
    {
        refuse(idx, dst);
        return true;
    }
    Ref r;
    r.kind = Kind::setDst;
    r.slot = idx.sets.size();
    idx.refs.emplace(dst, r);
    GraphIndex::SetSlot slot;
    slot.node = node;
    slot.p = p;
    idx.sets.push_back(slot);
    return true;
}

// `conditionals`: the conditional nodes the graph holds are counted there, their bodies handed in by the caller; null where
// the graph may hold none. `refusedOnly`: a child graph's nodes, which are not rewritten here: a word of theirs naming a held
// block makes a move of that block recapture
bool indexGraph(
    cudaGraph_t g,
    const Blocks& blocks,
    GraphIndex& idx,
    int* conditionals,
    bool refusedOnly)
{
    std::size_t n = 0;
    if (cudaGraphGetNodes(g, nullptr, &n) != cudaSuccess)
    {
        cudaGetLastError();
        return false;
    }
    std::vector<cudaGraphNode_t> nodes(n);
    if (n > 0 && cudaGraphGetNodes(g, nodes.data(), &n) != cudaSuccess)
    {
        cudaGetLastError();
        return false;
    }
    for (cudaGraphNode_t node : nodes)
    {
        cudaGraphNodeType t;
        if (cudaGraphNodeGetType(node, &t) != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }
        bool ok = true;
        switch (t)
        {
            case cudaGraphNodeTypeKernel:
                ok = indexKernel(node, blocks, idx, refusedOnly);
                break;
            case cudaGraphNodeTypeMemcpy:
                ok = indexCopy(node, blocks, idx, refusedOnly);
                break;
            case cudaGraphNodeTypeMemset:
                ok = indexSet(node, blocks, idx, refusedOnly);
                break;
            case cudaGraphNodeTypeGraph:
            {
                cudaGraph_t child = nullptr;
                ok = cudaGraphChildGraphNodeGetGraph(node, &child) == cudaSuccess;
                if (!ok)
                {
                    cudaGetLastError();
                    break;
                }
                ok = indexGraph(child, blocks, idx, nullptr, true);
                break;
            }
            // a conditional node's body is handed in as a graph of its own; the others name no device buffer
            case cudaGraphNodeTypeConditional:
                ok = conditionals != nullptr;
                if (ok)
                {
                    ++*conditionals;
                }
                break;
            case cudaGraphNodeTypeEmpty:
            case cudaGraphNodeTypeWaitEvent:
            case cudaGraphNodeTypeEventRecord:
                break;
            default:
                ok = false;
                break;
        }
        if (!ok) return false;
    }
    return true;
}

// the graphs' nodes naming the held blocks; null where a node cannot be listed
std::shared_ptr<GraphIndex> indexOf(
    const std::vector<cudaGraph_t>& graphs,
    const GraphBuffers& held)
{
    const Blocks blocks = blocksOf(held);
    auto idx = std::make_shared<GraphIndex>();
    // the bodies are not reachable from their node here: the top graph's conditional nodes must be the bodies handed in, and
    // a body may hold none of its own
    int conditionals = 0;
    if (!indexGraph(graphs.front(), blocks, *idx, &conditionals, false)) return nullptr;
    for (std::size_t k = 1; k < graphs.size(); ++k)
    {
        if (graphs[k] == nullptr || !indexGraph(graphs[k], blocks, *idx, nullptr, false)) return nullptr;
    }
    if (conditionals != static_cast<int>(graphs.size()) - 1) return nullptr;
    return idx;
}

// the rewritten nodes into the graphs and the executable; false where one was refused, the graphs then part rewritten
bool apply(
    GraphIndex& idx,
    cudaGraph_t top,
    cudaGraphExec_t exec,
    long& nodes)
{
    bool update = false;
    nodes = 0;
    for (GraphIndex::KernelSlot& e : idx.kernels)
    {
        if (!e.dirty) continue;
        e.dirty = false;
        nodes += 1;
        e.args.resize(e.values.size());
        for (std::size_t i = 0; i < e.values.size(); ++i)
        {
            e.args[i] = e.values[i].data();
        }
        e.p.kernelParams = e.args.empty() ? nullptr : e.args.data();
        const cudaError_t te = cudaGraphKernelNodeSetParams(e.node, &e.p);
        e.p.kernelParams = nullptr;
        if (te != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }
        e.p.kernelParams = e.args.empty() ? nullptr : e.args.data();
        const cudaError_t xe = update ? cudaSuccess : cudaGraphExecKernelNodeSetParams(exec, e.node, &e.p);
        e.p.kernelParams = nullptr;
        if (xe != cudaSuccess)
        {
            cudaGetLastError();
            update = true;
        }
    }
    for (GraphIndex::CopySlot& e : idx.copies)
    {
        if (!e.dirty) continue;
        e.dirty = false;
        nodes += 1;
        if (cudaGraphMemcpyNodeSetParams(e.node, &e.p) != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }
        if (!update && cudaGraphExecMemcpyNodeSetParams(exec, e.node, &e.p) != cudaSuccess)
        {
            cudaGetLastError();
            update = true;
        }
    }
    for (GraphIndex::SetSlot& e : idx.sets)
    {
        if (!e.dirty) continue;
        e.dirty = false;
        nodes += 1;
        if (cudaGraphMemsetNodeSetParams(e.node, &e.p) != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }
        if (!update && cudaGraphExecMemsetNodeSetParams(exec, e.node, &e.p) != cudaSuccess)
        {
            cudaGetLastError();
            update = true;
        }
    }
    // a node the executable would not take by itself (one in a conditional body, say): the whole graph's update
    if (update)
    {
        cudaGraphExecUpdateResultInfo info = {};
        if (cudaGraphExecUpdate(exec, top, &info) != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }
    }
    return true;
}

} // namespace

void graphRelocateStructsOf(
    const void* kernel)
{
    structKernels().insert(kernel);
}

GraphRelocateCounts& graphRelocateCounts()
{
    static GraphRelocateCounts c;
    return c;
}

GraphMove graphRelocate(
    const std::vector<cudaGraph_t>& graphs,
    cudaGraphExec_t exec,
    GraphBuffers& held,
    const GraphBuffers& now,
    const char* who)
{
    GraphRelocateCounts& counts = graphRelocateCounts();
    static const bool census = std::getenv("BRAE_POOL_STATS") != nullptr;
    const auto recapture = [&](const char* why, std::size_t i)
    {
        ++counts.recaptures;
        if (census)
        {
            std::fprintf(stderr, "[graph] %s: captured again, %s (buffer %zu of %zu)\n", who, why, i, now.at.size());
        }
        return GraphMove::recapture;
    };
    if (held.at.size() != now.at.size() || held.bytes.size() != now.bytes.size() || held.at.size() != held.bytes.size())
    {
        return recapture("another list of buffers", held.at.size());
    }
    std::vector<Move> moves;
    for (std::size_t i = 0; i < now.at.size(); ++i)
    {
        if (held.bytes[i] != now.bytes[i]) return recapture("a buffer of another length", i);
        if (now.bytes[i] == 0) continue;
        if (held.at[i] == now.at[i]) continue;
        if (held.at[i] == nullptr || now.at[i] == nullptr) return recapture("a buffer made or dropped", i);
        Move m;
        m.from = reinterpret_cast<std::uintptr_t>(held.at[i]);
        m.bytes = now.bytes[i];
        m.to = reinterpret_cast<std::uintptr_t>(now.at[i]);
        moves.push_back(m);
    }
    if (moves.empty()) return GraphMove::same;
    // one buffer listed twice moves once; two old blocks that overlap are not the graph's buffers
    std::sort(moves.begin(), moves.end(), [](const Move& a, const Move& b) { return a.from < b.from; });
    std::vector<Move> unique;
    for (const Move& m : moves)
    {
        if (!unique.empty() && unique.back().from == m.from && unique.back().bytes == m.bytes && unique.back().to == m.to) continue;
        if (!unique.empty() && unique.back().from + unique.back().bytes > m.from) return recapture("two old blocks overlap", 0);
        unique.push_back(m);
    }
    static const bool off = []()
    {
        const char* v = std::getenv("BRAE_GRAPH_RELOCATE");
        return v != nullptr && std::string(v) == "0";
    }();
    if (off || graphs.empty() || exec == nullptr)
    {
        return recapture(off ? "BRAE_GRAPH_RELOCATE=0" : "no graph", 0);
    }
    static const bool skip = std::getenv("BRAE_CONTROL_GRAPH_RELOCATE_SKIP") != nullptr;
    if (skip)
    {
        static bool said = false;
        if (!said)
        {
            said = true;
            std::printf("  *** CONTROL BRAE_CONTROL_GRAPH_RELOCATE_SKIP: a captured graph replays the addresses of buffers that "
                        "moved. This run is deliberately wrong. ***\n");
            std::fflush(stdout);
        }
        held.at = now.at;
        held.bytes = now.bytes;
        return GraphMove::same;
    }
    const auto t0 = std::chrono::steady_clock::now();
    // the graph's nodes naming its buffers, listed at its first move and kept with its list: a later move rewrites those alone
    const bool built = held.index == nullptr;
    if (built)
    {
        held.index = indexOf(graphs, held);
        if (held.index == nullptr)
        {
            return recapture("a node the rewrite does not take", 0);
        }
    }
    GraphIndex& idx = *held.index;
    // every word in a moved block, found before any is changed: a buffer moved into another's old block is moved once
    std::vector<std::pair<std::multimap<std::uintptr_t, Ref>::iterator, std::uintptr_t>> hits;
    for (const Move& m : unique)
    {
        for (auto it = idx.refs.lower_bound(m.from); it != idx.refs.end() && it->first < m.from + m.bytes; ++it)
        {
            if (it->second.kind == Kind::refused)
            {
                return recapture("a word the rewrite does not take names a moved buffer", 0);
            }
            hits.emplace_back(it, m.to + (it->first - m.from));
        }
    }
    for (const auto& h : hits)
    {
        const Ref& r = h.first->second;
        const std::uintptr_t to = h.second;
        switch (r.kind)
        {
            case Kind::kernelWord:
                std::memcpy(idx.kernels[r.slot].values[r.param].data() + r.off, &to, sizeof to);
                idx.kernels[r.slot].dirty = true;
                break;
            case Kind::copySrc:
                idx.copies[r.slot].p.srcPtr.ptr = reinterpret_cast<void*>(to);
                idx.copies[r.slot].dirty = true;
                break;
            case Kind::copyDst:
                idx.copies[r.slot].p.dstPtr.ptr = reinterpret_cast<void*>(to);
                idx.copies[r.slot].dirty = true;
                break;
            case Kind::setDst:
                idx.sets[r.slot].p.dst = reinterpret_cast<void*>(to);
                idx.sets[r.slot].dirty = true;
                break;
            case Kind::refused:
                break;
        }
    }
    for (const auto& h : hits)
    {
        const Ref r = h.first->second;
        idx.refs.erase(h.first);
        idx.refs.emplace(h.second, r);
    }
    long nodes = 0;
    if (!apply(idx, graphs.front(), exec, nodes))
    {
        return recapture("the runtime refused the rewrite", 0);
    }
    held.at = now.at;
    held.bytes = now.bytes;
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++counts.relocations;
    counts.nodes += nodes;
    counts.seconds += s;
    if (census)
    {
        std::fprintf(stderr,
                     "[graph] %s: %zu buffers moved, %ld nodes rewritten in %.1f us%s (relocation %ld)\n",
                     who,
                     unique.size(),
                     nodes,
                     s*1e6,
                     built ? ", its nodes listed first" : "",
                     counts.relocations);
    }
    return GraphMove::relocated;
}

} // namespace brae
