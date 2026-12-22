#pragma once
// Cell renumbering methods: the orders brae can hold a mesh in, and the measures that rank them.
//
// provenance:
//   openfoam: src/OpenFOAM/meshes/bandCompression/bandCompression.C:38-136 (cuthill_mckee_algorithm),
//             src/renumber/renumberMethods/CuthillMcKeeRenumber/CuthillMcKeeRenumber.C (renumber; reverse),
//             src/OpenFOAM/meshes/polyMesh/globalMeshData/globalMeshDataTopology.C:44-298 (calcCellCellsImpl: the
//             connectivity the algorithm walks), applications/utilities/mesh/manipulation/renumberMesh/renumberMesh.C:
//             217-310 (getBand), 312-392 (getFaceOrder), 527-673 (reorderMesh: the flip of a face whose new owner is
//             the higher cell)
//   brae:
//     apply:  src/renumber/renumberMesh/case_renumbering.cuh (the mesh and every field at the case's files)
//     tests:  tests/renumber_mapping.sh, tests/renumber_restart.sh (the order is renumberMesh's, face for face)
//
// Host code only, run once at mesh load: nothing here touches the device.
//
// WHY A SOLVER CARES ABOUT THE ORDER. Three of brae's paths read the cell order directly:
//   - OpenFOAM's own Gauss-Seidel / symGaussSeidel sweep and the DILU/DIC factorisation, run on the device by level
//     scheduling (device_sym_gauss_seidel.cuh, device_dilu.cuh): one launch a level, a level the cells whose lower
//     neighbours are all in earlier levels. The level count is the longest chain of lower neighbours, a property of
//     the order alone. On the 66.15 M-cell DrivAer (4 GH200, 2026-11-19) the archive's order had 6,902 levels and the
//     U walk took 59.7 ms; CuthillMcKee had 1,069 and 12.8 ms.
//   - every cell-gather (SpMV, face fluxes into cells, gradients): one thread a cell reading its neighbours, whose
//     distance in memory is the bandwidth of the order.
//   - the pressure AMG's aggregation, which visits cells in order and numbers its coarse cells in that order.
// The face order is not free: brae and OpenFOAM hold internal faces upper-triangular (sorted by owner, then by
// neighbour), which the cell order fixes face for face (getFaceOrder).
#include "cf_types.cuh"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace brae
{
namespace renumber
{

// A cell's neighbours as OpenFOAM's calcCellCells lists them: CSR rows, a row in the order its entries were met
struct CellCells
{
    std::vector<label> offsets;
    std::vector<label> cells;

    label size() const { return static_cast<label>(offsets.size()) - 1; }
    label rowSize(label c) const { return offsets[static_cast<std::size_t>(c) + 1] - offsets[static_cast<std::size_t>(c)]; }
};

// calcCellCellsImpl in serial (globalMeshDataTopology.C:93-273, parallel false): every internal face in face order adds
// the neighbour to the owner's row and the owner to the neighbour's; then every coupled face (a cyclic's, never a
// processor's) adds the cell across it to its own cell's row; a row then keeps the first of each cell it lists (the
// labelHashSet pass, lines 225-272). coupledOwner[k] and coupledOther[k]: the k-th coupled face's cell and the cell
// on the other side, in patch order then face order.
inline CellCells cellCellsOf(
    label nCells,
    const std::vector<label>& owner,
    const std::vector<label>& neighbour,
    const std::vector<label>& coupledOwner,
    const std::vector<label>& coupledOther)
{
    const std::size_t nInt = neighbour.size();
    std::vector<label> count(static_cast<std::size_t>(nCells), 0);
    for (std::size_t f = 0; f < nInt; ++f)
    {
        ++count[static_cast<std::size_t>(owner[f])];
        ++count[static_cast<std::size_t>(neighbour[f])];
    }
    for (std::size_t k = 0; k < coupledOwner.size(); ++k)
    {
        if (coupledOther[k] != coupledOwner[k]) ++count[static_cast<std::size_t>(coupledOwner[k])];
    }
    CellCells cc;
    cc.offsets.assign(static_cast<std::size_t>(nCells) + 1, 0);
    for (label c = 0; c < nCells; ++c)
    {
        cc.offsets[static_cast<std::size_t>(c) + 1] = cc.offsets[static_cast<std::size_t>(c)] + count[static_cast<std::size_t>(c)];
    }
    cc.cells.assign(static_cast<std::size_t>(cc.offsets.back()), -1);
    std::fill(count.begin(), count.end(), 0);
    for (std::size_t f = 0; f < nInt; ++f)
    {
        const std::size_t o = static_cast<std::size_t>(owner[f]);
        const std::size_t n = static_cast<std::size_t>(neighbour[f]);
        cc.cells[static_cast<std::size_t>(cc.offsets[o] + count[o]++)] = neighbour[f];
        cc.cells[static_cast<std::size_t>(cc.offsets[n] + count[n]++)] = owner[f];
    }
    for (std::size_t k = 0; k < coupledOwner.size(); ++k)
    {
        if (coupledOther[k] == coupledOwner[k]) continue;
        const std::size_t o = static_cast<std::size_t>(coupledOwner[k]);
        cc.cells[static_cast<std::size_t>(cc.offsets[o] + count[o]++)] = coupledOther[k];
    }
    // duplicates out, the first kept, the cell itself never listed (the pass starts its set with `self`)
    std::vector<label> seenBy(static_cast<std::size_t>(nCells), -1);
    std::size_t write = 0;
    std::size_t start = 0;
    for (label c = 0; c < nCells; ++c)
    {
        const std::size_t end = static_cast<std::size_t>(cc.offsets[static_cast<std::size_t>(c) + 1]);
        seenBy[static_cast<std::size_t>(c)] = c;
        for (std::size_t i = start; i < end; ++i)
        {
            const label nb = cc.cells[i];
            if (seenBy[static_cast<std::size_t>(nb)] == c) continue;
            seenBy[static_cast<std::size_t>(nb)] = c;
            cc.cells[write++] = nb;
        }
        start = end;
        cc.offsets[static_cast<std::size_t>(c) + 1] = static_cast<label>(write);
    }
    cc.cells.resize(write);
    return cc;
}

// cuthill_mckee_algorithm (bandCompression.C:38-136), new to old: each disconnected region from its first cell (lowest
// label) of fewest neighbours; breadth first, a cell's unvisited neighbours queued by ascending neighbour count,
// ties in row order (Foam::sortedOrder is a stable sort, List.C:474-486)
inline std::vector<label> cuthillMcKee(const CellCells& cc)
{
    const label n = cc.size();
    std::vector<char> unvisited(static_cast<std::size_t>(n), 1);
    std::vector<label> newToOld(static_cast<std::size_t>(n), -1);
    std::vector<label> queue;
    queue.reserve(1024);
    std::vector<label> nbrCells;
    std::vector<label> weights;
    std::vector<label> order;
    label inOrder = 0;
    label scanFrom = 0;
    while (true)
    {
        // the unvisited cell of fewest neighbours, the lowest label among equals (minCount > nbrCount, strict). Every
        // cell before scanFrom is visited, so the scan starts there; the minimum is over all the unvisited cells.
        while (scanFrom < n && !unvisited[static_cast<std::size_t>(scanFrom)]) ++scanFrom;
        label start = -1;
        label minCount = std::numeric_limits<label>::max();
        for (label c = scanFrom; c < n; ++c)
        {
            if (!unvisited[static_cast<std::size_t>(c)]) continue;
            const label k = cc.rowSize(c);
            if (minCount > k)
            {
                minCount = k;
                start = c;
            }
        }
        if (start < 0) break;
        queue.clear();
        std::size_t head = 0;
        queue.push_back(start);
        while (head < queue.size())
        {
            const label cur = queue[head++];
            if (!unvisited[static_cast<std::size_t>(cur)]) continue;
            unvisited[static_cast<std::size_t>(cur)] = 0;
            newToOld[static_cast<std::size_t>(inOrder++)] = cur;
            nbrCells.clear();
            weights.clear();
            for (label i = cc.offsets[static_cast<std::size_t>(cur)]; i < cc.offsets[static_cast<std::size_t>(cur) + 1]; ++i)
            {
                const label nb = cc.cells[static_cast<std::size_t>(i)];
                if (unvisited[static_cast<std::size_t>(nb)])
                {
                    nbrCells.push_back(nb);
                    weights.push_back(cc.rowSize(nb));
                }
            }
            order.resize(weights.size());
            for (std::size_t i = 0; i < order.size(); ++i) order[i] = static_cast<label>(i);
            std::stable_sort(
                order.begin(),
                order.end(),
                [&](label a, label b) { return weights[static_cast<std::size_t>(a)] < weights[static_cast<std::size_t>(b)]; });
            for (const label i : order) queue.push_back(nbrCells[static_cast<std::size_t>(i)]);
            // the queue only grows: drop what has been read once it is most of the buffer (CircularBuffer's FIFO, the
            // same order)
            if (head > 4096 && head * 2 > queue.size())
            {
                queue.erase(queue.begin(), queue.begin() + static_cast<std::ptrdiff_t>(head));
                head = 0;
            }
        }
    }
    if (inOrder != n) throw std::logic_error("renumber::cuthillMcKee: " + std::to_string(inOrder) + " of " + std::to_string(n) + " cells ordered");
    return newToOld;
}

// Hilbert and Morton keys on 21 bits an axis in the cells' bounding box: a space-filling curve's order, cells of equal
// key by their old label. The Hilbert transform is Skilling's (AIP Conf. Proc. 707, 381 (2004), AxestoTranspose).
inline std::uint64_t spreadBits3(std::uint64_t v)
{
    v &= 0x1fffffULL;
    v = (v | (v << 32)) & 0x1f00000000ffffULL;
    v = (v | (v << 16)) & 0x1f0000ff0000ffULL;
    v = (v | (v << 8)) & 0x100f00f00f00f00fULL;
    v = (v | (v << 4)) & 0x10c30c30c30c30c3ULL;
    v = (v | (v << 2)) & 0x1249249249249249ULL;
    return v;
}

inline std::uint64_t mortonKey(
    std::uint32_t x,
    std::uint32_t y,
    std::uint32_t z)
{
    return (spreadBits3(x) << 2) | (spreadBits3(y) << 1) | spreadBits3(z);
}

inline std::uint64_t hilbertKey(
    std::uint32_t x,
    std::uint32_t y,
    std::uint32_t z)
{
    const int bits = 21;
    std::uint32_t X[3] = {x, y, z};
    const std::uint32_t M = 1u << (bits - 1);
    for (std::uint32_t Q = M; Q > 1; Q >>= 1)
    {
        const std::uint32_t P = Q - 1;
        for (int i = 0; i < 3; ++i)
        {
            if (X[i] & Q)
            {
                X[0] ^= P;
            }
            else
            {
                const std::uint32_t t = (X[0] ^ X[i]) & P;
                X[0] ^= t;
                X[i] ^= t;
            }
        }
    }
    for (int i = 1; i < 3; ++i) X[i] ^= X[i - 1];
    std::uint32_t t = 0;
    for (std::uint32_t Q = M; Q > 1; Q >>= 1)
    {
        if (X[2] & Q) t ^= Q - 1;
    }
    for (int i = 0; i < 3; ++i) X[i] ^= t;
    // the transposed form read out as one key, the most significant bit of x first
    std::uint64_t key = 0;
    for (int b = bits - 1; b >= 0; --b)
    {
        for (int i = 0; i < 3; ++i)
        {
            key = (key << 1) | ((X[i] >> b) & 1u);
        }
    }
    return key;
}

inline std::vector<label> curveOrder(
    const std::vector<vector>& centres,
    bool hilbert)
{
    const std::size_t n = centres.size();
    vector lo{1e300, 1e300, 1e300};
    vector hi{-1e300, -1e300, -1e300};
    for (const vector& c : centres)
    {
        lo.x = std::min(lo.x, c.x);
        lo.y = std::min(lo.y, c.y);
        lo.z = std::min(lo.z, c.z);
        hi.x = std::max(hi.x, c.x);
        hi.y = std::max(hi.y, c.y);
        hi.z = std::max(hi.z, c.z);
    }
    // one scale for the three axes, so the curve's cells are cubes and a flat mesh is not stretched across the box
    const scalar span = std::max(std::max(hi.x - lo.x, hi.y - lo.y), std::max(hi.z - lo.z, scalar(1e-300)));
    const scalar s = scalar((1u << 21) - 1) / span;
    std::vector<std::pair<std::uint64_t, label>> keyed(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        const std::uint32_t x = static_cast<std::uint32_t>((centres[i].x - lo.x) * s);
        const std::uint32_t y = static_cast<std::uint32_t>((centres[i].y - lo.y) * s);
        const std::uint32_t z = static_cast<std::uint32_t>((centres[i].z - lo.z) * s);
        keyed[i] = {hilbert ? hilbertKey(x, y, z) : mortonKey(x, y, z), static_cast<label>(i)};
    }
    std::sort(keyed.begin(), keyed.end());
    std::vector<label> newToOld(n);
    for (std::size_t i = 0; i < n; ++i) newToOld[i] = keyed[i].second;
    return newToOld;
}

// A colour-blocked order: the cells coloured greedily in the base order (the lowest colour no earlier neighbour holds),
// then every colour's cells together, in the base order within a colour. OpenFOAM's sweep in such an order has as
// many levels as colours: no cell has a lower neighbour of its own colour.
inline std::vector<label> colourBlocked(
    const CellCells& cc,
    const std::vector<label>& baseNewToOld)
{
    const std::size_t n = baseNewToOld.size();
    std::vector<int> colour(n, -1);
    std::vector<int> stamp;
    int nColours = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        const label c = baseNewToOld[i];
        for (label k = cc.offsets[static_cast<std::size_t>(c)]; k < cc.offsets[static_cast<std::size_t>(c) + 1]; ++k)
        {
            const int nc = colour[static_cast<std::size_t>(cc.cells[static_cast<std::size_t>(k)])];
            if (nc >= 0)
            {
                if (static_cast<std::size_t>(nc) >= stamp.size()) stamp.resize(static_cast<std::size_t>(nc) + 1, -1);
                stamp[static_cast<std::size_t>(nc)] = static_cast<int>(i);
            }
        }
        int pick = 0;
        while (static_cast<std::size_t>(pick) < stamp.size() && stamp[static_cast<std::size_t>(pick)] == static_cast<int>(i)) ++pick;
        colour[static_cast<std::size_t>(c)] = pick;
        nColours = std::max(nColours, pick + 1);
    }
    std::vector<label> start(static_cast<std::size_t>(nColours) + 1, 0);
    for (std::size_t c = 0; c < n; ++c) ++start[static_cast<std::size_t>(colour[c]) + 1];
    for (int k = 0; k < nColours; ++k) start[static_cast<std::size_t>(k) + 1] += start[static_cast<std::size_t>(k)];
    std::vector<label> newToOld(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        const label c = baseNewToOld[i];
        newToOld[static_cast<std::size_t>(start[static_cast<std::size_t>(colour[static_cast<std::size_t>(c)])]++)] = c;
    }
    return newToOld;
}

inline std::vector<label> invertOrder(const std::vector<label>& newToOld)
{
    std::vector<label> oldToNew(newToOld.size(), -1);
    for (std::size_t i = 0; i < newToOld.size(); ++i)
    {
        const label o = newToOld[i];
        if (o < 0 || static_cast<std::size_t>(o) >= newToOld.size() || oldToNew[static_cast<std::size_t>(o)] >= 0)
            throw std::logic_error("renumber::invertOrder: not a permutation at " + std::to_string(i));
        oldToNew[static_cast<std::size_t>(o)] = static_cast<label>(i);
    }
    return oldToNew;
}

// What an order costs: renumberMesh's band and profile (getBand, renumberMesh.C:252-310: a cell's width is its farthest
// lower neighbour), the level count of OpenFOAM's Gauss-Seidel sweep in that order (the longest chain of lower
// neighbours, one level a link) and the colours a greedy colouring in that order takes
struct OrderMeasures
{
    label bandwidth = 0;
    double profile = 0;
    label levels = 0;
    label widestLevel = 0;
    label colours = 0;
};

inline OrderMeasures measureOrder(
    const CellCells& cc,
    const std::vector<label>& newToOld)
{
    const std::size_t n = newToOld.size();
    const std::vector<label> oldToNew = invertOrder(newToOld);
    OrderMeasures m;
    std::vector<label> level(n, 0);
    std::vector<int> colour(n, -1);
    std::vector<int> stamp;
    for (std::size_t i = 0; i < n; ++i)
    {
        const label c = newToOld[i];
        label width = 0;
        label lv = 0;
        for (label k = cc.offsets[static_cast<std::size_t>(c)]; k < cc.offsets[static_cast<std::size_t>(c) + 1]; ++k)
        {
            const std::size_t j = static_cast<std::size_t>(oldToNew[static_cast<std::size_t>(cc.cells[static_cast<std::size_t>(k)])]);
            if (j >= i) continue;
            width = std::max(width, static_cast<label>(i - j));
            lv = std::max(lv, level[j] + 1);
            const int nc = colour[j];
            if (static_cast<std::size_t>(nc) >= stamp.size()) stamp.resize(static_cast<std::size_t>(nc) + 1, -1);
            stamp[static_cast<std::size_t>(nc)] = static_cast<int>(i);
        }
        level[i] = lv;
        int pick = 0;
        while (static_cast<std::size_t>(pick) < stamp.size() && stamp[static_cast<std::size_t>(pick)] == static_cast<int>(i)) ++pick;
        colour[i] = pick;
        m.bandwidth = std::max(m.bandwidth, width);
        m.profile += double(width);
        m.levels = std::max(m.levels, lv + 1);
        m.colours = std::max(m.colours, static_cast<label>(pick + 1));
    }
    std::vector<label> width(static_cast<std::size_t>(m.levels), 0);
    for (std::size_t i = 0; i < n; ++i) ++width[static_cast<std::size_t>(level[i])];
    for (const label w : width) m.widestLevel = std::max(m.widestLevel, w);
    return m;
}

// The internal faces in the upper-triangular order the new cell order fixes (getFaceOrder, renumberMesh.C:312-392), new
// to old: the new cells in turn, each one's faces (OpenFOAM's cells(): the faces it owns in face order, then those it
// neighbours, primitiveMeshCells.C:32-98) sorted by the new label of the cell across them (stably), the faces to a
// higher cell taken. Boundary faces keep their places. flip[f] says the new face f's owner is its old neighbour
// (reorderMesh, renumberMesh.C:562-571): its points are reversed (face::flip, face.C:499-510) and an oriented field's
// value on it negated.
struct FaceOrder
{
    std::vector<label> newToOld;
    std::vector<char> flip;
    std::vector<label> owner;
    std::vector<label> neighbour;
};

inline FaceOrder faceOrderOf(
    label nCells,
    const std::vector<label>& owner,
    const std::vector<label>& neighbour,
    const std::vector<label>& cellNewToOld)
{
    const std::size_t nFaces = owner.size();
    const std::size_t nInt = neighbour.size();
    const std::vector<label> oldToNew = invertOrder(cellNewToOld);
    // cells(): every face a cell owns (boundary faces included) in face order, then the internal faces it neighbours
    std::vector<label> start(static_cast<std::size_t>(nCells) + 1, 0);
    for (std::size_t f = 0; f < nFaces; ++f) ++start[static_cast<std::size_t>(owner[f]) + 1];
    for (std::size_t f = 0; f < nInt; ++f) ++start[static_cast<std::size_t>(neighbour[f]) + 1];
    for (label c = 0; c < nCells; ++c) start[static_cast<std::size_t>(c) + 1] += start[static_cast<std::size_t>(c)];
    std::vector<label> cellFaces(static_cast<std::size_t>(start.back()));
    std::vector<label> fill(start.begin(), start.end() - 1);
    for (std::size_t f = 0; f < nFaces; ++f) cellFaces[static_cast<std::size_t>(fill[static_cast<std::size_t>(owner[f])]++)] = static_cast<label>(f);
    for (std::size_t f = 0; f < nInt; ++f) cellFaces[static_cast<std::size_t>(fill[static_cast<std::size_t>(neighbour[f])]++)] = static_cast<label>(f);
    FaceOrder fo;
    fo.newToOld.reserve(nInt);
    std::vector<label> nbr;
    std::vector<label> order;
    for (label nc = 0; nc < nCells; ++nc)
    {
        const label oc = cellNewToOld[static_cast<std::size_t>(nc)];
        const label b = start[static_cast<std::size_t>(oc)];
        const label e = start[static_cast<std::size_t>(oc) + 1];
        nbr.clear();
        for (label k = b; k < e; ++k)
        {
            const std::size_t f = static_cast<std::size_t>(cellFaces[static_cast<std::size_t>(k)]);
            label other = -1;
            if (f < nInt)
            {
                other = oldToNew[static_cast<std::size_t>(neighbour[f])];
                if (other == nc) other = oldToNew[static_cast<std::size_t>(owner[f])];
                if (other <= nc) other = -1;
            }
            nbr.push_back(other);
        }
        order.resize(nbr.size());
        for (std::size_t i = 0; i < order.size(); ++i) order[i] = static_cast<label>(i);
        std::stable_sort(
            order.begin(),
            order.end(),
            [&](label a, label c) { return nbr[static_cast<std::size_t>(a)] < nbr[static_cast<std::size_t>(c)]; });
        for (const label i : order)
        {
            if (nbr[static_cast<std::size_t>(i)] >= 0) fo.newToOld.push_back(cellFaces[static_cast<std::size_t>(b + i)]);
        }
    }
    if (fo.newToOld.size() != nInt)
        throw std::logic_error("renumber::faceOrderOf: " + std::to_string(fo.newToOld.size()) + " of " + std::to_string(nInt) + " internal faces placed");
    fo.flip.assign(nInt, 0);
    fo.owner.resize(nInt);
    fo.neighbour.resize(nInt);
    for (std::size_t f = 0; f < nInt; ++f)
    {
        const std::size_t of = static_cast<std::size_t>(fo.newToOld[f]);
        label o = oldToNew[static_cast<std::size_t>(owner[of])];
        label n = oldToNew[static_cast<std::size_t>(neighbour[of])];
        if (o > n)
        {
            std::swap(o, n);
            fo.flip[f] = 1;
        }
        fo.owner[f] = o;
        fo.neighbour[f] = n;
    }
    return fo;
}

} // namespace renumber
} // namespace brae
