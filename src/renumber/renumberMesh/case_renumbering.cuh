#pragma once
// BRAE_RENUMBER: the case's mesh solved in another cell order, the case left as it is.
//
// provenance:
//   openfoam: applications/utilities/mesh/manipulation/renumberMesh/renumberMesh.C:312-392 (getFaceOrder),
//             527-673 (reorderMesh), src/renumber/renumberMethods/CuthillMcKeeRenumber (the method and its reverse)
//   brae:
//     methods: src/renumber/renumberMethods/renumber_methods.cuh
//     maps:    src/renumber/renumberMesh/case_order.cuh (every read and write goes through them)
//     tests:   tests/renumber_mapping.sh (the mesh face for face, the maps, OpenFOAM's cell centres in the files' order),
//              tests/renumber_restart.sh (the run of renumberMesh's mesh; restarts from either order's files; controls
//              that skip a map, which must fail)
//
// WHAT IT DOES. After the polyMesh is read and before any geometry or device structure is built from it, the cells are
// put into the selected order and the internal faces into the upper-triangular order that follows from it, exactly as
// `renumberMesh -overwrite` would write them (the same algorithm, the same ties: tests/renumber_restart.sh holds the
// renumbered run to brae's run of renumberMesh's mesh). Boundary faces and points keep their numbers. The run then solves
// what OpenFOAM would solve on the renumbered case; the files stay the case's: every field is mapped in on read and
// back on write (case_order.cuh).
//
// WHY IT IS NOT THE DEFAULT. A different order is a different Gauss-Seidel sweep, a different DILU factorisation and a
// different pressure agglomeration: the run differs from the case-order run by what the solvers leave unconverged, as
// OpenFOAM's own run of the renumbered case does, but it is not OpenFOAM's sweep of the case's order, which every exact
// gate holds brae to. The default stays the case's order; BRAE_RENUMBER=cm is the selection for production runs (the
// measurements are in docs/performance.md, "Mesh renumbering").
#include "case_order.cuh"
#include "primitive_mesh.cuh"
#include "renumber_methods.cuh"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae
{

// BRAE_RENUMBER's value: none (unset, the default), cm (OpenFOAM's CuthillMcKee) or rcm (its reverse); anything else
// is refused by name
inline std::string renumberMethodSelected()
{
    const char* e = std::getenv("BRAE_RENUMBER");
    const std::string v = e ? e : "";
    if (v.empty() || v == "none") return "none";
    if (v == "cm" || v == "rcm") return v;
    throw std::runtime_error("brae: BRAE_RENUMBER='" + v + "' is not a renumbering brae has: none (the case's own order, the "
                             "default), cm (OpenFOAM's CuthillMcKee, renumberMesh's default) or rcm (its reverse)");
}

// The coupled faces calcCellCells walks in serial (globalMeshDataTopology.C:111-135, 184-215): a cyclic's faces, each to the
// cell across the paired face of its neighbour patch, in patch order then face order. A patch type whose pairing this
// cannot give (an AMI's weights, a processor face) is refused under renumbering rather than walked as a wall.
inline void renumberCoupling(
    const PrimitiveMesh& m,
    std::vector<label>& own,
    std::vector<label>& other,
    const std::string& method)
{
    const std::vector<PatchInfo>& ps = m.patches();
    for (std::size_t i = 0; i < ps.size(); ++i)
    {
        const std::string& t = ps[i].type;
        if (t == "cyclicAMI" || t == "cyclicACMI" || t == "cyclicPeriodicAMI" || t.rfind("processor", 0) == 0)
            throw std::runtime_error("brae: BRAE_RENUMBER=" + method + ": patch " + ps[i].name + " is a " + t + ", which this "
                                     "renumbering does not take: run without BRAE_RENUMBER");
        if (t != "cyclic") continue;
        std::size_t nb = ps.size();
        for (std::size_t j = 0; j < ps.size(); ++j)
        {
            if (ps[j].name == ps[i].neighbourPatch) nb = j;
        }
        if (nb == ps.size() || ps[nb].size != ps[i].size)
            throw std::runtime_error("brae: BRAE_RENUMBER=" + method + ": cyclic " + ps[i].name + " has no neighbour patch of its size");
        for (label k = 0; k < ps[i].size; ++k)
        {
            own.push_back(m.owner()[static_cast<std::size_t>(ps[i].start + k)]);
            other.push_back(m.owner()[static_cast<std::size_t>(ps[nb].start + k)]);
        }
    }
}

// Put `m` into BRAE_RENUMBER's order and set caseOrder(). Call right after the mesh is read, before its geometry, patches
// or any field: everything built afterwards is built in the run's order. `solver` names the caller in the notice.
inline void applyCaseRenumbering(
    PrimitiveMesh& m,
    const std::string& polyMeshDir,
    const std::string& solver)
{
    const std::string method = renumberMethodSelected();
    CaseOrder& o = caseOrder();
    if (method == "none") return;
    if (o.active)
        throw std::logic_error("brae: BRAE_RENUMBER: the mesh is renumbered twice in one run (" + solver + ")");
    const auto t0 = std::chrono::steady_clock::now();
    const label nCells = m.nCells();
    std::vector<label> cOwn, cOther;
    renumberCoupling(m, cOwn, cOther, method);
    const renumber::CellCells cc = renumber::cellCellsOf(nCells, m.owner(), m.neighbour(), cOwn, cOther);
    std::vector<label> newToOld = renumber::cuthillMcKee(cc);
    if (method == "rcm") std::reverse(newToOld.begin(), newToOld.end());
    renumber::FaceOrder fo = renumber::faceOrderOf(nCells, m.owner(), m.neighbour(), newToOld);

    // the faces' points: an internal face in its new place, reversed where it is flipped (face::flip keeps the first
    // point and reverses the rest, face.C:499-510); a boundary face where it was
    const std::size_t nFaces = m.owner().size();
    const std::size_t nInt = m.neighbour().size();
    const std::vector<label>& fv = m.faceVerts();
    const std::vector<label>& fOff = m.faceOffsets();
    std::vector<label> newVerts;
    std::vector<label> newOff;
    newVerts.reserve(fv.size());
    newOff.reserve(nFaces + 1);
    newOff.push_back(0);
    for (std::size_t f = 0; f < nFaces; ++f)
    {
        const std::size_t of = f < nInt ? static_cast<std::size_t>(fo.newToOld[f]) : f;
        const label b = fOff[of];
        const label e = fOff[of + 1];
        if (f < nInt && fo.flip[f] && e - b > 2)
        {
            newVerts.push_back(fv[static_cast<std::size_t>(b)]);
            for (label k = e - 1; k > b; --k) newVerts.push_back(fv[static_cast<std::size_t>(k)]);
        }
        else
        {
            for (label k = b; k < e; ++k) newVerts.push_back(fv[static_cast<std::size_t>(k)]);
        }
        newOff.push_back(static_cast<label>(newVerts.size()));
    }
    const std::vector<label> oldToNew = renumber::invertOrder(newToOld);
    std::vector<label> newOwner(nFaces);
    for (std::size_t f = 0; f < nFaces; ++f)
    {
        newOwner[f] = f < nInt ? fo.owner[f] : oldToNew[static_cast<std::size_t>(m.owner()[f])];
    }
    std::vector<label> identity(static_cast<std::size_t>(nCells));
    for (label c = 0; c < nCells; ++c) identity[static_cast<std::size_t>(c)] = c;
    const renumber::OrderMeasures before = renumber::measureOrder(cc, identity);
    const renumber::OrderMeasures after = renumber::measureOrder(cc, newToOld);
    std::vector<vector> points = m.points();
    std::vector<PatchInfo> patches = m.patches();
    std::vector<label> newNeighbour = std::move(fo.neighbour);
    m.assign(std::move(points), std::move(newVerts), std::move(newOff), std::move(newOwner), std::move(newNeighbour), std::move(patches), nCells);

    o.active = true;
    o.method = method;
    o.meshDir = caseOrderMeshKey(polyMeshDir);
    o.nCells = nCells;
    o.nInternalFaces = static_cast<label>(nInt);
    o.cellOldToNew = oldToNew;
    o.cellNewToOld = std::move(newToOld);
    o.faceOldToNew = renumber::invertOrder(fo.newToOld);
    o.faceNewToOld = std::move(fo.newToOld);
    o.flip = std::move(fo.flip);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("brae NOTICE: BRAE_RENUMBER=%s: %s solves the mesh in %s order (renumberMesh's, cells and internal faces), the "
                "case's files in their own: Gauss-Seidel levels %d -> %d, bandwidth %d -> %d, %.2f s. Every field is read and "
                "written in the case's order\n",
                method.c_str(),
                solver.c_str(),
                method == "cm" ? "OpenFOAM's CuthillMcKee" : "OpenFOAM's reverse CuthillMcKee",
                before.levels,
                after.levels,
                before.bandwidth,
                after.bandwidth,
                seconds);
}

} // namespace brae
