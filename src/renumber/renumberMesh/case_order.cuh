#pragma once
// The order a run holds the case's cells and internal faces in, against the order of the case's files.
//
// provenance:
//   openfoam: applications/utilities/mesh/manipulation/renumberMesh/renumberMesh.C:527-673 (reorderMesh: cells and
//             internal faces renumbered, a face whose new owner is the higher cell flipped, boundary faces and points
//             left where they were, zones renumbered and sorted), src/finiteVolume/fields/fvsPatchFields/.../
//             MapFvSurfaceField.H (an oriented surface field negated on a flipped face)
//   brae:
//     set by:  src/renumber/renumberMesh/case_renumbering.cuh (applyCaseRenumbering, at the mesh read)
//     read by: foam_field_reader.cuh (readField: a vol field's values into the run's order; readInternalScalarField),
//              read_surface_field.cuh (a surface field's internal faces), foam_field_writer.cuh (every cell and face list
//              back into the files' order), mrf_read.cuh / cell_selection.cuh / fv_patch_field.cuh (cellZones, cellSets,
//              faceZones), the drivers' pRefCell
//     tests:   tests/renumber_mapping.sh, tests/renumber_restart.sh
//
// WHAT IT IS FOR. BRAE_RENUMBER puts the mesh into a cell order brae's kernels run faster in, without touching the
// case: the files are read in the case's own order and every list is taken into the run's order as it is read, and
// back as it is written, so every file a run writes is laid out as the same run without renumbering would lay it out,
// a restart reads either, and OpenFOAM reads them as its own. Inactive (the default, BRAE_RENUMBER unset or none),
// every function here is the identity and costs a branch.
//
// THE MAPS. newToOld[i] is the file's number of the run's cell (or internal face) i: renumberMesh's cellMap and
// faceMap. Boundary faces and points keep their numbers, so a patch field, a point field and a patch's face list
// need nothing. A face is flipped when the run's owner is the file's neighbour: a flux (an oriented field: phi,
// meshPhi, their old levels) changes sign there, a value on the face (Uf) does not.
#include "cf_types.cuh"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace brae
{

struct CaseOrder
{
    bool active = false;
    std::string method = "none";
    std::string meshDir;
    label nCells = 0;
    label nInternalFaces = 0;
    std::vector<label> cellNewToOld;
    std::vector<label> cellOldToNew;
    std::vector<label> faceNewToOld;
    std::vector<label> faceOldToNew;
    std::vector<char> flip;
};

// one a process: brae's drivers hold one mesh
inline CaseOrder& caseOrder()
{
    static CaseOrder o;
    return o;
}

// BRAE_RENUMBER asks for a renumbering (set, and not `none`)
inline bool caseRenumberingRequested()
{
    const char* e = std::getenv("BRAE_RENUMBER");
    return e != nullptr && *e != '\0' && std::string(e) != "none";
}

// A driver that renumbers its mesh (applyCaseRenumbering) says so before it reads one; PrimitiveMesh::read refuses a
// requested renumbering anywhere else, so a solver that does not take it cannot run the case's order silently
inline bool& caseRenumberingTaken()
{
    static bool taken = false;
    return taken;
}

// TEST CONTROL BRAE_CONTROL_RENUMBER_WRITE_UNMAPPED=1: every list written in the run's order, the inverse map skipped,
// for the gates that must then fail (tests/renumber_mapping.sh, tests/renumber_restart.sh)
inline bool caseOrderWriteUnmapped()
{
    static const bool on = std::getenv("BRAE_CONTROL_RENUMBER_WRITE_UNMAPPED") != nullptr;
    return on;
}

inline scalar negatedOnFlip(scalar v)
{
    return -v;
}

inline vector negatedOnFlip(const vector& v)
{
    return vector{-v.x, -v.y, -v.z};
}

template<class T>
inline T negatedOnFlip(const T&)
{
    throw std::logic_error("caseOrder: an oriented field of this type is not reordered");
}

// a cell list from a file into the run's order, in place
template<class T>
inline void cellsToRunOrder(
    std::vector<T>& v,
    const std::string& what)
{
    const CaseOrder& o = caseOrder();
    if (!o.active) return;
    if (static_cast<label>(v.size()) != o.nCells)
        throw std::runtime_error("brae: BRAE_RENUMBER=" + o.method + ": " + what + " holds " + std::to_string(v.size())
                                 + " cell values for the mesh's " + std::to_string(o.nCells) + " cells");
    std::vector<T> r(v.size());
    for (std::size_t i = 0; i < r.size(); ++i) r[i] = v[static_cast<std::size_t>(o.cellNewToOld[i])];
    v.swap(r);
}

// a cell list of the run back into the files' order: `v` itself when the run is in the files' order, else `scratch`
template<class T>
inline const std::vector<T>& cellsToFileOrder(
    const std::vector<T>& v,
    std::vector<T>& scratch)
{
    const CaseOrder& o = caseOrder();
    if (!o.active || caseOrderWriteUnmapped()) return v;
    if (static_cast<label>(v.size()) != o.nCells)
        throw std::logic_error("brae: BRAE_RENUMBER=" + o.method + ": a cell list of " + std::to_string(v.size())
                               + " values written for the mesh's " + std::to_string(o.nCells) + " cells");
    scratch.resize(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) scratch[static_cast<std::size_t>(o.cellNewToOld[i])] = v[i];
    return scratch;
}

// an internal-face list from a file into the run's order, in place; `oriented`: negated on a flipped face
template<class T>
inline void facesToRunOrder(
    std::vector<T>& v,
    bool oriented,
    const std::string& what)
{
    const CaseOrder& o = caseOrder();
    if (!o.active) return;
    if (static_cast<label>(v.size()) != o.nInternalFaces)
        throw std::runtime_error("brae: BRAE_RENUMBER=" + o.method + ": " + what + " holds " + std::to_string(v.size())
                                 + " internal-face values for the mesh's " + std::to_string(o.nInternalFaces));
    std::vector<T> r(v.size());
    for (std::size_t i = 0; i < r.size(); ++i)
    {
        const T& x = v[static_cast<std::size_t>(o.faceNewToOld[i])];
        r[i] = (oriented && o.flip[i]) ? negatedOnFlip(x) : x;
    }
    v.swap(r);
}

template<class T>
inline const std::vector<T>& facesToFileOrder(
    const std::vector<T>& v,
    bool oriented,
    std::vector<T>& scratch)
{
    const CaseOrder& o = caseOrder();
    if (!o.active || caseOrderWriteUnmapped()) return v;
    if (static_cast<label>(v.size()) != o.nInternalFaces)
        throw std::logic_error("brae: BRAE_RENUMBER=" + o.method + ": an internal-face list of " + std::to_string(v.size())
                               + " values written for the mesh's " + std::to_string(o.nInternalFaces));
    scratch.resize(v.size());
    for (std::size_t i = 0; i < v.size(); ++i)
    {
        scratch[static_cast<std::size_t>(o.faceNewToOld[i])] = (oriented && o.flip[i]) ? negatedOnFlip(v[i]) : v[i];
    }
    return scratch;
}

// a cell label a file gives (a cellZone's, a cellSet's, pRefCell) as the run numbers it
inline label cellLabelToRunOrder(label fileCell)
{
    const CaseOrder& o = caseOrder();
    if (!o.active) return fileCell;
    if (fileCell < 0 || fileCell >= o.nCells)
        throw std::runtime_error("brae: BRAE_RENUMBER=" + o.method + ": cell " + std::to_string(fileCell) + " is not one of the mesh's "
                                 + std::to_string(o.nCells) + " cells");
    return o.cellOldToNew[static_cast<std::size_t>(fileCell)];
}

// a face label a file gives (a faceZone's): an internal face renumbered, a boundary face where it was
inline label faceLabelToRunOrder(label fileFace)
{
    const CaseOrder& o = caseOrder();
    if (!o.active || fileFace < 0 || fileFace >= o.nInternalFaces) return fileFace;
    return o.faceOldToNew[static_cast<std::size_t>(fileFace)];
}

inline std::string caseOrderMeshKey(const std::string& polyMeshDir)
{
    std::error_code ec;
    const std::filesystem::path p = std::filesystem::weakly_canonical(std::filesystem::path(polyMeshDir), ec);
    return ec ? std::filesystem::path(polyMeshDir).lexically_normal().string() : p.string();
}

// brae's drivers hold one mesh: a zone or set of another directory cannot be placed, and is refused rather than read
// in an order the run does not hold
inline void requireRenumberedMesh(
    const std::string& polyMeshDir,
    const std::string& what)
{
    const CaseOrder& o = caseOrder();
    if (caseOrderMeshKey(polyMeshDir) != o.meshDir)
        throw std::runtime_error("brae: BRAE_RENUMBER=" + o.method + ": " + what + " of " + polyMeshDir + " is not of the "
                                 "renumbered mesh (" + o.meshDir + "): run without BRAE_RENUMBER");
}

// a zone's or a set's cells as the run numbers them, sorted as renumberMesh sorts a renumbered cellZone
// (renumberMesh.C:623-635)
inline void cellLabelsToRunOrder(
    std::vector<label>& cells,
    const std::string& polyMeshDir)
{
    if (!caseOrder().active) return;
    requireRenumberedMesh(polyMeshDir, "a cellZone or cellSet");
    for (label& c : cells) c = cellLabelToRunOrder(c);
    std::sort(cells.begin(), cells.end());
}

// a faceZone's faces as the run numbers them, sorted as renumberMesh sorts them (renumberMesh.C:593-621, which also
// toggles a flipped face's flipMap: brae reads no flipMap, and its one reader of a faceZone, pressurePIDControlInletVelocity's
// area-weighted zone average, does not see a face's orientation)
inline void faceLabelsToRunOrder(
    std::vector<label>& faces,
    const std::string& polyMeshDir)
{
    if (!caseOrder().active) return;
    requireRenumberedMesh(polyMeshDir, "a faceZone");
    for (label& f : faces) f = faceLabelToRunOrder(f);
    std::sort(faces.begin(), faces.end());
}

} // namespace brae
