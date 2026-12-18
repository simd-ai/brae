#pragma once
// mappedPatchFieldBase's `interpolationScheme` on a nearestCell patch (OpenFOAM v2412,
// src/finiteVolume/fields/fvPatchFields/derived/mappedField/mappedPatchFieldBase.C:384-387 reads it, mandatory, under
// NEARESTCELL only; :637-683 interpolates): every scheme other than `cell` sends each face's sample point (the face point
// plus the offset, mappedPatchBase::samplePoints) to the cell holding it and evaluates interpolation<Type>::New(scheme,
// U).interpolate(point, cell) there, with facei -1 (the call's default, interpolation.H:134-140). One copy for every
// driver that carries the mapped family on U (DeviceSimpleSolver for simpleFoam, pimpleFoam and rhoSimpleFoam,
// interFoam's device loop, rhoCentralFoam's CUDA arm): the driver hands the values of U on the cells and boundary faces
// this object names (stencilCells, stencilFaces), as they stand when the condition updates, and takes each face's value.
//
// The schemes, at facei -1 (src/finiteVolume/interpolation/interpolation/...):
//   cell                   the cell's value (interpolationCell; mappedField's own branch, mappedPatchFieldBase.C:684-687)
//   cellPatchConstrained   the cell's value: patchID(-1) is -1 (interpolationCellPatchConstrained.C:53-65,
//                          polyBoundaryMesh.C:553-559)
//   cellPoint              the cell's tet holding the point, barycentric in (cell centre, three face points), the points'
//                          values volPointInterpolation's (interpolationCellPoint.C:33-52, interpolationCellPointI.H:31-58,
//                          cellPointWeight.C:37-127)
//   cellPointWallModified  cellPoint's weights, modified only for a face on a wall (cellPointWeightWallModified.C:56-76:
//                          facei >= 0), so cellPoint here
//   cellPointFace          the tet (point, next point, face centre, cell centre) of the face the projection from the cell
//                          centre picks, the face's value linearInterpolate's (interpolationCellPointFace.C:57-302,
//                          findCellPointFaceTet.H)
//   pointMVC               mean value coordinates over the cell's points (pointMVCWeight.C:37-258, pointMVCWeightI.H)
// volPointInterpolation (volPointInterpolation.C:65-256, volPointInterpolate.C:129-322): a point on no face of a real patch
// (neither empty nor coupled) takes its cells' values weighted 1/|p - C|, in pointCells order; a point on one takes the
// values of the real patch faces around it weighted 1/|p - Cf|, in the boundary's pointFaces order; the weights are
// normalised once, when made. The constraint step after it (pointConstraints::constrain: the point patch fields' evaluate,
// then corner constraints) moves nothing on patch, wall and mapped patches, so a stencil point on any other real patch
// (symmetry, wedge, a coupled patch, ...) is refused by name.
//
// Refused by name, each with why: a sample cell two faces share (the map's reverseDistribute keeps one face's point for
// both, mappedPatchFieldBase.C:647-660), a mapped face off its plane (mappedPatchBase::facePoint's FACE_DIAG_TRIS point is
// then not the face centre, mappedPatchBase.C:1804-1862), a face of a sample cell whose first point does not give a valid
// tet decomposition (polyMeshTetDecomposition::findFaceBasePts' search past it is not ported), a cellPoint sample in none
// of its cell's tets (cellPointWeight's nearest-tet fallback, :93-127, is not ported), a cellPointFace sample with no
// projected face (OpenFOAM then indexes the face list at -1, interpolationCellPointFace.C:260-262).
//
// CONTROL BRAE_CONTROL_MAPPED_INTERP_CELL=1: every scheme takes the cell's value, as `cell` does (the fail-proof of the
// interpolationScheme arms, tests/bc_rows/rows_map.py). It leaves cellPatchConstrained right, whose value at facei -1 is
// the cell's; that arm's fail-proof is CONTROL BRAE_CONTROL_MAPPED_INTERP_CPC_POINT=1: cellPatchConstrained interpolated
// as cellPoint, the point family it is named after

#include "mapped_patch_sampling.cuh"
#include "cf_types.cuh"
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {
namespace mapped {

enum class Scheme
{
    Cell,
    CellPatchConstrained,
    CellPoint,
    CellPointWallModified,
    CellPointFace,
    PointMVC
};

// interpolation<Type>::New(name, psi) (interpolationNew.C:31-50): the run-time table, a FatalError on any other name.
// `given`: whether the entry has the key, which readEntry requires under nearestCell (mappedPatchFieldBase.C:384-387)
inline Scheme interpolationSchemeOf(
    const std::string& name,
    bool given,
    const std::string& who)
{
    if (!given)
    {
        throw std::runtime_error(who + "Required entry 'interpolationScheme' missing: OpenFOAM reads it on a nearestCell "
                                 "patch (mappedPatchFieldBase.C:384-387).");
    }
    if (name == "cell")
    {
        return Scheme::Cell;
    }
    if (name == "cellPatchConstrained")
    {
        static const bool asPoint = std::getenv("BRAE_CONTROL_MAPPED_INTERP_CPC_POINT") != nullptr;
        if (asPoint)
        {
            std::printf("  *** CONTROL MODE (BRAE_CONTROL_MAPPED_INTERP_CPC_POINT): interpolationScheme "
                        "cellPatchConstrained is interpolated as cellPoint. This run is deliberately wrong. ***\n");
            return Scheme::CellPoint;
        }
        return Scheme::CellPatchConstrained;
    }
    if (name == "cellPoint")
    {
        return Scheme::CellPoint;
    }
    if (name == "cellPointWallModified")
    {
        return Scheme::CellPointWallModified;
    }
    if (name == "cellPointFace")
    {
        return Scheme::CellPointFace;
    }
    if (name == "pointMVC")
    {
        return Scheme::PointMVC;
    }
    throw std::runtime_error(who + "Unknown interpolation type `" + name + "` (interpolation<Type>::New, interpolationNew.C:"
                             "41-48); valid: cell cellPatchConstrained cellPoint cellPointFace cellPointWallModified "
                             "pointMVC.");
}

class SampleInterpolation
{
public:
    // OpenFOAM's scalars (doubleScalar.H)
    static constexpr scalar kSmall = 1.0e-15;
    static constexpr scalar kVSmall = 1.0e-300;
    static constexpr scalar kGreat = 1.0e+15;

    SampleInterpolation() = default;

    // `cells`: the cell each face of `p` samples (nearestCells), found from the same sample points
    void build(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& patches,
        const FvPatch& p,
        const PatchInfo& info,
        const std::vector<label>& cells,
        Scheme scheme,
        const std::string& who)
    {
        who_ = who;
        scheme_ = scheme;
        active_ = scheme == Scheme::CellPoint || scheme == Scheme::CellPointWallModified
               || scheme == Scheme::CellPointFace || scheme == Scheme::PointMVC;
        cells_.clear();
        facePatch_.clear();
        faceOfPatch_.clear();
        faces_.clear();
        points_.clear();
        if (!active_)
        {
            return;
        }
        const std::vector<vector> samples = samplePoints(g, p, info, false, who);
        nFaces_ = p.size;
        // reverseDistribute (mappedPatchFieldBase.C:647-660) writes each face's sample point at its cell: two faces on one
        // cell keep one point between them
        {
            std::vector<label> sorted(cells);
            std::sort(sorted.begin(), sorted.end());
            if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
            {
                throw std::runtime_error(who + "two faces sample one cell: OpenFOAM's map then keeps one face's sample point "
                                         "for both (mappedPatchFieldBase.C:647-660), which is not ported for an "
                                         "interpolationScheme other than cell. Refused.");
            }
        }
        // the face point: mappedPatchBase::facePoint's FACE_DIAG_TRIS intersection of the ray from the cell centre through
        // the face centre (mappedPatchBase.C:1804-1862), the face centre on a planar face, which samplePoints takes
        for (label i = 0; i < p.size; ++i)
        {
            const label f = p.start + i;
            const scalar magSf = std::sqrt(dot(g.Sf()[f], g.Sf()[f]));
            const vector n = scalar(1)/magSf*g.Sf()[f];
            for (label k = 0; k < m.faceSize(f); ++k)
            {
                const vector d = m.points()[static_cast<std::size_t>(m.faceVert(f, k))] - g.Cf()[f];
                if (std::fabs(dot(n, d)) > 1e-8*std::sqrt(magSf))
                {
                    throw std::runtime_error(who + "face " + std::to_string(i) + " is off its plane: its sample point is "
                                             "then mappedPatchBase::facePoint's FACE_DIAG_TRIS intersection "
                                             "(mappedPatchBase.C:1804-1862), not the face centre brae samples from. "
                                             "Refused for an interpolationScheme other than cell.");
                }
            }
        }
        // a cell's faces in primitiveMesh::calcCells' order: its owned faces ascending, then its neighboured ones
        auto cellFaces = [&](label c)
        {
            std::vector<label> out;
            for (label f = 0; f < m.nFaces(); ++f)
            {
                if (m.owner()[static_cast<std::size_t>(f)] == c)
                {
                    out.push_back(f);
                }
            }
            for (label f = 0; f < m.nInternalFaces(); ++f)
            {
                if (m.neighbour()[static_cast<std::size_t>(f)] == c)
                {
                    out.push_back(f);
                }
            }
            return out;
        };
        std::map<label, label> cellLocal;
        std::map<label, label> pointLocal;
        auto addCell = [&](label c)
        {
            auto it = cellLocal.find(c);
            if (it != cellLocal.end())
            {
                return it->second;
            }
            const label l = static_cast<label>(cells_.size());
            cells_.push_back(c);
            cellLocal[c] = l;
            return l;
        };
        auto addPoint = [&](label pt)
        {
            auto it = pointLocal.find(pt);
            if (it != pointLocal.end())
            {
                return it->second;
            }
            const label l = static_cast<label>(pointMesh_.size());
            pointMesh_.push_back(pt);
            pointLocal[pt] = l;
            return l;
        };
        pointMesh_.clear();
        faces_.resize(static_cast<std::size_t>(p.size));
        for (label i = 0; i < p.size; ++i)
        {
            const label c = cells[static_cast<std::size_t>(i)];
            const vector x = samples[static_cast<std::size_t>(i)];
            FaceRecipe& r = faces_[static_cast<std::size_t>(i)];
            r.cell = addCell(c);
            const std::vector<label> cf = cellFaces(c);
            requireFirstBasePoints(m, g, c, cf, who);
            if (scheme == Scheme::CellPoint || scheme == Scheme::CellPointWallModified)
            {
                cellPointWeights(m, g, c, cf, x, r, addPoint, who, i);
            }
            else if (scheme == Scheme::CellPointFace)
            {
                cellPointFaceWeights(m, g, c, cf, x, r, addPoint, addCell, who, i);
            }
            else
            {
                pointMVCWeights(m, g, c, cf, x, r, addPoint);
            }
        }
        pointWeights(m, g, patches, who, addCell);
    }

    bool active() const
    {
        return active_;
    }
    // the stencil faces (asHeld[j], in stencilPatches order) whose value the driver forms as OpenFOAM holds it when this
    // patch updates -- the boundary's order and a pressure corrector's assignment included (interFoam,
    // inter_mapped_cpp.cuh) -- so that a value of theirs that changes during the run is the run's own and is taken, not
    // refused; every other face keeps the refusal
    void takeFaceValuesAsHeld(const std::vector<char>& asHeld)
    {
        if (asHeld.size() != facePatch_.size())
        {
            throw std::runtime_error(who_ + "the faces taken as held do not match the interpolation's stencil.");
        }
        asHeld_ = asHeld;
    }
    // the cells whose values `values` reads, in the order it reads them
    const std::vector<label>& stencilCells() const
    {
        return cells_;
    }
    // the boundary faces whose values it reads: each one's patch index and its face within the patch
    const std::vector<label>& stencilPatches() const
    {
        return facePatch_;
    }
    const std::vector<label>& stencilPatchFaces() const
    {
        return faceOfPatch_;
    }

    // each face's interpolated value, from U on stencilCells (cellValues) and on stencilPatches/stencilPatchFaces
    // (faceValues), as they stand when the condition updates; the stencil's POINTS from pointCells and pointFaces, the same
    // lists as they stood when the pass's point field was made (nullptr: the live ones). volPointInterpolation's field is
    // cached on the mesh as "volPointInterpolate(U)" (interpolationCellPoint.C:33-48, interpolationCellPointFace.C:38-53,
    // interpolationPointMVC.C) and remade only when U's event number has moved past it (volPointInterpolate.C:418-484,
    // regIOobject.C:407-444): once in a pass that updates U's patches, at its first point-scheme patch, since both passes
    // move the number once at their start (correctBoundaryConditions, GeometricField.C:1041-1050; the fvMatrix
    // constructor's boundaryFieldRef, GeometricField.C:879-891 and fvMatrix.C:394-397) and an internal-value pair's cell
    // write (a const_cast, mappedFixedPushedInternalValueFvPatchField.C:98-111) moves nothing. The cell's own value and
    // cellPointFace's face value (psis_ = linearInterpolate(psi), made at each interpolation's construction) are live
    std::vector<vector> values(
        const std::vector<vector>& cellValues,
        const std::vector<vector>& faceValues,
        const std::vector<vector>* pointCells = nullptr,
        const std::vector<vector>* pointFaces = nullptr) const
    {
        const std::vector<vector>& pc = pointCells ? *pointCells : cellValues;
        const std::vector<vector>& pf = pointFaces ? *pointFaces : faceValues;
        if (pc.size() != cellValues.size() || pf.size() != faceValues.size())
        {
            throw std::runtime_error(who_ + "the point field's snapshot does not match the interpolation's stencil.");
        }
        static const bool control = std::getenv("BRAE_CONTROL_MAPPED_INTERP_CELL") != nullptr;
        std::vector<vector> out(static_cast<std::size_t>(nFaces_), vector{0, 0, 0});
        if (control)
        {
            for (std::size_t i = 0; i < faces_.size(); ++i)
            {
                out[i] = cellValues[static_cast<std::size_t>(faces_[i].cell)];
            }
            return out;
        }
        // the stencil's boundary faces hold one value through the run: OpenFOAM's interpolation reads each face's value
        // as it stands when this patch updates, which for a value that changes depends on whether that patch has
        // updated yet in the same sweep (the patch order of fvMatrix's updateCoeffs); that order is not ported here, so
        // a changing value is refused by name the first time it changes -- but on a face whose value the driver forms
        // as OpenFOAM holds it at this update (takeFaceValuesAsHeld)
        if (!haveFaceValues0_)
        {
            faceValues0_ = faceValues;
            haveFaceValues0_ = true;
        }
        for (std::size_t j = 0; j < 2*faceValues.size(); ++j)
        {
            const std::size_t jj = j % faceValues.size();
            if (jj < asHeld_.size() && asHeld_[jj])
            {
                continue;
            }
            const vector& a = j < faceValues.size() ? faceValues[jj] : pf[jj];
            const vector& b = faceValues0_[jj];
            if (a.x != b.x || a.y != b.y || a.z != b.z)
            {
                throw std::runtime_error(who_ + "the value of face " + std::to_string(faceOfPatch_[jj]) + " of patch "
                                         + std::to_string(facePatch_[jj]) + ", which its interpolation reads, changed "
                                         "during the run; the order of that patch's update and this one's is not "
                                         "ported for an interpolationScheme other than cell. Refused.");
            }
        }
        // volPointInterpolation at the stencil's points: the weights, normalised when made, times the values, summed in
        // pointCells (or boundary pointFaces) order from zero (volPointInterpolate.C:129-164, :226-322)
        std::vector<vector> psip(points_.size(), vector{0, 0, 0});
        for (std::size_t k = 0; k < points_.size(); ++k)
        {
            const PointRecipe& q = points_[k];
            vector v{0, 0, 0};
            for (std::size_t j = 0; j < q.src.size(); ++j)
            {
                const vector& s = q.patch ? pf[static_cast<std::size_t>(q.src[j])]
                                          : pc[static_cast<std::size_t>(q.src[j])];
                v += q.w[j]*s;
            }
            psip[k] = v;
        }
        for (std::size_t i = 0; i < faces_.size(); ++i)
        {
            const FaceRecipe& r = faces_[i];
            const vector& cellV = cellValues[static_cast<std::size_t>(r.cell)];
            if (scheme_ == Scheme::CellPoint || scheme_ == Scheme::CellPointWallModified)
            {
                // interpolationCellPointI.H:31-46: psi[cell]*w0, then each face point's value times its weight
                vector t = r.w[0]*cellV;
                t += r.w[1]*psip[static_cast<std::size_t>(r.pts[0])];
                t += r.w[2]*psip[static_cast<std::size_t>(r.pts[1])];
                t += r.w[3]*psip[static_cast<std::size_t>(r.pts[2])];
                out[i] = t;
            }
            else if (scheme_ == Scheme::CellPointFace)
            {
                const vector fv = faceValue(r, cellValues, faceValues, cellV);
                if (!r.found)
                {
                    // interpolationCellPointFace.C:229-262: the closest face's value
                    out[i] = fv;
                    continue;
                }
                // :204-226: the two points, the face's value, the cell's, each weight clipped to [0, 1]
                const vector ts[4] = {psip[static_cast<std::size_t>(r.pts[0])], psip[static_cast<std::size_t>(r.pts[1])],
                                      fv, cellV};
                vector t{0, 0, 0};
                for (int n = 0; n < 4; ++n)
                {
                    const scalar phi = std::max(scalar(0), std::min(scalar(1), r.w[static_cast<std::size_t>(n)]));
                    t += phi*ts[n];
                }
                out[i] = t;
            }
            else
            {
                // pointMVCWeightI.H:33-48: the cell's points' values times their weights, in cellPoints order
                vector t{0, 0, 0};
                for (std::size_t j = 0; j < r.pts.size(); ++j)
                {
                    t += r.w[j]*psip[static_cast<std::size_t>(r.pts[j])];
                }
                out[i] = t;
            }
        }
        return out;
    }

private:
    struct FaceRecipe
    {
        label cell = -1;
        // local point indices (cellPoint: the tet's three face points; cellPointFace: the two; pointMVC: cellPoints)
        std::vector<label> pts;
        std::vector<scalar> w;
        // cellPointFace: whether a tet was found, and its face's value: an internal face's two cells and weight, a
        // boundary face (local stencil face), or an empty one (the cell's value)
        bool found = false;
        int faceKind = 0;
        label faceOwner = -1;
        label faceNeighbour = -1;
        scalar lambda = 0;
        label faceLocal = -1;
    };
    struct PointRecipe
    {
        bool patch = false;
        std::vector<label> src;
        std::vector<scalar> w;
    };

    static vector normalised(const vector& v)
    {
        const scalar s = mag(v);
        return s < kVSmall ? vector{0, 0, 0} : vector{v.x/s, v.y/s, v.z/s};
    }

    // a face's tet triangle (tetIndices::faceTriIs, tetIndicesI.H:47-82) with the base point 0
    static void faceTri(
        const PrimitiveMesh& m,
        label f,
        label c,
        label tetPti,
        label out[3])
    {
        const label n = m.faceSize(f);
        const label facePtI = tetPti % n;
        const label faceOtherPtI = (facePtI + 1) % n;
        out[0] = m.faceVert(f, 0);
        if (m.owner()[static_cast<std::size_t>(f)] != c)
        {
            out[1] = m.faceVert(f, faceOtherPtI);
            out[2] = m.faceVert(f, facePtI);
        }
        else
        {
            out[1] = m.faceVert(f, facePtI);
            out[2] = m.faceVert(f, faceOtherPtI);
        }
    }

    // polyMeshTetDecomposition::findBasePoint / findSharedBasePoint (polyMeshTetDecomposition.C:143-231): the first base
    // point whose fan gives every tet a quality above minTetQuality (sqr(SMALL)) from both cells. Ported where the first
    // point does, by a clear margin: the quality's sign is the tet's signed volume (tetrahedronI.H mag(), quality()), so a
    // fan whose every tet holds at least 1e-8 of the cell's volume, from each side, is one the search stops at
    static void requireFirstBasePoints(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        label c,
        const std::vector<label>& cf,
        const std::string& who)
    {
        for (const label f : cf)
        {
            const label sides = f < m.nInternalFaces() ? 2 : 1;
            for (label s = 0; s < sides; ++s)
            {
                const label cc = s == 0 ? m.owner()[static_cast<std::size_t>(f)]
                                        : m.neighbour()[static_cast<std::size_t>(f)];
                const vector& a = g.C()[static_cast<std::size_t>(cc)];
                for (label tetPti = 1; tetPti < m.faceSize(f) - 1; ++tetPti)
                {
                    label tri[3];
                    faceTri(m, f, cc, tetPti, tri);
                    const vector& b = m.points()[static_cast<std::size_t>(tri[0])];
                    const vector& d1 = m.points()[static_cast<std::size_t>(tri[1])];
                    const vector& d2 = m.points()[static_cast<std::size_t>(tri[2])];
                    const scalar vol = (1.0/6.0)*dot(cross(b - a, d1 - a), d2 - a);
                    if (!(vol > 1e-8*g.V()[static_cast<std::size_t>(cc)]))
                    {
                        throw std::runtime_error(who + "face " + std::to_string(f) + " of sampled cell " + std::to_string(c)
                                                 + " has a tet from its first point holding " + std::to_string(vol)
                                                 + " of cell " + std::to_string(cc) + "'s volume: OpenFOAM's base-point "
                                                 "search (polyMeshTetDecomposition.C:143-231) is ported only where the "
                                                 "first point gives a valid decomposition. Refused.");
                    }
                }
            }
        }
    }

    // cellPointWeight::findTetrahedron (cellPointWeight.C:37-91): the cell's tets in cellTetIndices order (its faces, each
    // face's fan, polyMeshTetDecomposition.C:574-606), the first whose barycentric coordinates take the point within SMALL
    template<typename AddPoint>
    void cellPointWeights(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        label c,
        const std::vector<label>& cf,
        const vector& x,
        FaceRecipe& r,
        AddPoint&& addPoint,
        const std::string& who,
        label facei)
    {
        const scalar cellVolume = g.V()[static_cast<std::size_t>(c)];
        const vector& a = g.C()[static_cast<std::size_t>(c)];
        for (const label f : cf)
        {
            for (label tetPti = 1; tetPti < m.faceSize(f) - 1; ++tetPti)
            {
                label tri[3];
                faceTri(m, f, c, tetPti, tri);
                const vector& b = m.points()[static_cast<std::size_t>(tri[0])];
                const vector& cc = m.points()[static_cast<std::size_t>(tri[1])];
                const vector& d = m.points()[static_cast<std::size_t>(tri[2])];
                scalar bary[4];
                const scalar det = pointToBarycentric(a, b, cc, d, x, bary);
                if (std::fabs(det/cellVolume) > kSmall)
                {
                    const scalar u = bary[0];
                    const scalar v = bary[1];
                    const scalar w = bary[2];
                    if ((u + kSmall > 0) && (v + kSmall > 0) && (w + kSmall > 0) && (u + v + w < 1 + kSmall))
                    {
                        r.pts = {addPoint(tri[0]), addPoint(tri[1]), addPoint(tri[2])};
                        r.w = {bary[0], bary[1], bary[2], bary[3]};
                        return;
                    }
                }
            }
        }
        throw std::runtime_error(who + "face " + std::to_string(facei) + "'s sample point is in none of cell "
                                 + std::to_string(c) + "'s tets: cellPointWeight's nearest-tet fallback "
                                 "(cellPointWeight.C:93-127) is not ported. Refused.");
    }

    // tetrahedron::pointToBarycentric (tetrahedronI.H): (a - d, b - d, c - d) as columns, its inverse by the adjunct over
    // the determinant (TensorI.H det(), adjunct(), inv(t, det)), times (pt - d); a determinant below SMALL gives 1/4 each
    static scalar pointToBarycentric(
        const vector& a,
        const vector& b,
        const vector& c,
        const vector& d,
        const vector& pt,
        scalar bary[4])
    {
        const vector e0 = a - d;
        const vector e1 = b - d;
        const vector e2 = c - d;
        const scalar xx = e0.x, xy = e1.x, xz = e2.x;
        const scalar yx = e0.y, yy = e1.y, yz = e2.y;
        const scalar zx = e0.z, zy = e1.z, zz = e2.z;
        const scalar detT = xx*yy*zz + xy*yz*zx + xz*yx*zy - xx*yz*zy - xy*yx*zz - xz*yy*zx;
        if (std::fabs(detT) < kSmall)
        {
            bary[0] = 0.25;
            bary[1] = 0.25;
            bary[2] = 0.25;
            bary[3] = 0.25;
            return detT;
        }
        const scalar ixx = (yy*zz - zy*yz)/detT;
        const scalar ixy = (xz*zy - xy*zz)/detT;
        const scalar ixz = (xy*yz - xz*yy)/detT;
        const scalar iyx = (zx*yz - yx*zz)/detT;
        const scalar iyy = (xx*zz - xz*zx)/detT;
        const scalar iyz = (yx*xz - xx*yz)/detT;
        const scalar izx = (yx*zy - yy*zx)/detT;
        const scalar izy = (xy*zx - xx*zy)/detT;
        const scalar izz = (xx*yy - yx*xy)/detT;
        const vector q = pt - d;
        bary[0] = ixx*q.x + ixy*q.y + ixz*q.z;
        bary[1] = iyx*q.x + iyy*q.y + iyz*q.z;
        bary[2] = izx*q.x + izy*q.y + izz*q.z;
        bary[3] = 1 - bary[0] - bary[1] - bary[2];
        return detT;
    }

    // interpolationCellPointFace::findTet (findCellPointFaceTet.H:33-131), transcribed: the tets (point, next point, face
    // centre, cell centre) of face nFace in turn, the first that holds the point; a miss closer to the tet's
    // (|sum of phi - 1| below minDistance) becomes the candidate
    static bool findTet(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const vector& position,
        label nFace,
        vector tetPoints[4],
        label tetLabelCandidate[2],
        label tetPointLabels[2],
        scalar phi[4],
        scalar phiCandidate[4],
        label& closestFace,
        scalar& minDistance)
    {
        bool foundTet = false;
        const label nPts = m.faceSize(nFace);
        tetPoints[2] = g.Cf()[static_cast<std::size_t>(nFace)];
        label pointi = 0;
        while (pointi < nPts && !foundTet)
        {
            const label nextPointLabel = (pointi + 1) % nPts;
            tetPointLabels[0] = m.faceVert(nFace, pointi);
            tetPointLabels[1] = m.faceVert(nFace, nextPointLabel);
            tetPoints[0] = m.points()[static_cast<std::size_t>(tetPointLabels[0])];
            tetPoints[1] = m.points()[static_cast<std::size_t>(tetPointLabels[1])];
            bool inside = true;
            scalar dist = 0.0;
            for (label n = 0; n < 4; n++)
            {
                const label p1 = (n + 1) % 4;
                const label p2 = (n + 2) % 4;
                const label p3 = (n + 3) % 4;
                const vector referencePoint = tetPoints[p1];
                vector faceNormal = normalised(cross(tetPoints[p3] - tetPoints[p1], tetPoints[p2] - tetPoints[p1]));
                const vector v0 = tetPoints[n] - referencePoint;
                const scalar correct = dot(v0, faceNormal);
                if (correct < 0)
                {
                    faceNormal = scalar(-1)*faceNormal;
                }
                const vector v1 = position - referencePoint + kSmall*faceNormal;
                const scalar rightSide = dot(v1, faceNormal);
                inside = inside && (rightSide >= 0);
                const scalar phiLength = dot(position - referencePoint, faceNormal);
                const scalar maxLength = std::max(kVSmall, dot(tetPoints[n] - referencePoint, faceNormal));
                phi[n] = phiLength/maxLength;
                dist += phi[n];
            }
            if (!inside)
            {
                if (std::fabs(dist - 1.0) < minDistance)
                {
                    minDistance = std::fabs(dist - 1.0);
                    closestFace = nFace;
                    for (label i = 0; i < 4; i++)
                    {
                        phiCandidate[i] = phi[i];
                    }
                    tetLabelCandidate[0] = tetPointLabels[0];
                    tetLabelCandidate[1] = tetPointLabels[1];
                }
            }
            foundTet = inside;
            pointi++;
        }
        if (foundTet)
        {
            closestFace = nFace;
        }
        return foundTet;
    }

    // interpolationCellPointFace::interpolate at facei -1 (interpolationCellPointFace.C:57-262), transcribed up to the
    // values: the face the cell centre's projection through the point lands nearest on, its tet, the wider searches
    template<typename AddPoint, typename AddCell>
    void cellPointFaceWeights(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        label celli,
        const std::vector<label>& cellFaces,
        const vector& position,
        FaceRecipe& r,
        AddPoint&& addPoint,
        AddCell&& addCell,
        const std::string& who,
        label facei)
    {
        vector tetPoints[4];
        scalar phi[4] = {0, 0, 0, 0};
        scalar phiCandidate[4] = {0, 0, 0, 0};
        label tetLabelCandidate[2] = {-1, -1};
        label tetPointLabels[2] = {-1, -1};
        const vector& cellCentre = g.C()[static_cast<std::size_t>(celli)];
        const vector projection = position - cellCentre;
        tetPoints[3] = cellCentre;
        bool foundTet = false;
        label closestFace = -1;
        scalar minDistance = kGreat;
        for (const label nFace : cellFaces)
        {
            const vector normal = normalised(g.Sf()[static_cast<std::size_t>(nFace)]);
            const vector& faceCentreTmp = g.Cf()[static_cast<std::size_t>(nFace)];
            const scalar multiplierNumerator = dot(faceCentreTmp - cellCentre, normal);
            const scalar multiplierDenominator = dot(projection, normal);
            if (std::fabs(multiplierDenominator) > kSmall)
            {
                const scalar multiplier = multiplierNumerator/multiplierDenominator;
                const vector iPoint = cellCentre + multiplier*projection;
                const scalar dist = mag(position - iPoint);
                if (dist < minDistance)
                {
                    closestFace = nFace;
                    minDistance = dist;
                }
            }
        }
        minDistance = kGreat;
        if (closestFace != -1)
        {
            const label nFace = closestFace;
            foundTet = findTet(m, g, position, nFace, tetPoints, tetLabelCandidate, tetPointLabels, phi, phiCandidate,
                               closestFace, minDistance);
        }
        if (!foundTet)
        {
            if (minDistance < 1.0e-5)
            {
                foundTet = true;
                for (label i = 0; i < 4; i++)
                {
                    phi[i] = phiCandidate[i];
                }
                tetPointLabels[0] = tetLabelCandidate[0];
                tetPointLabels[1] = tetLabelCandidate[1];
            }
        }
        if (!foundTet)
        {
            minDistance = kGreat;
            std::size_t k = 0;
            while (k < cellFaces.size() && !foundTet)
            {
                const label nFace = cellFaces[k];
                foundTet = findTet(m, g, position, nFace, tetPoints, tetLabelCandidate, tetPointLabels, phi,
                                   phiCandidate, closestFace, minDistance);
                k++;
            }
        }
        if (!foundTet)
        {
            if (minDistance < 1.0e-3)
            {
                foundTet = true;
                for (label i = 0; i < 4; i++)
                {
                    phi[i] = phiCandidate[i];
                }
                tetPointLabels[0] = tetLabelCandidate[0];
                tetPointLabels[1] = tetLabelCandidate[1];
            }
        }
        if (closestFace < 0)
        {
            throw std::runtime_error(who + "face " + std::to_string(facei) + "'s sample point projects onto no face of "
                                     "cell " + std::to_string(celli) + ": OpenFOAM then reads the face list at -1 "
                                     "(interpolationCellPointFace.C:229-262). Refused.");
        }
        r.found = foundTet;
        if (foundTet)
        {
            r.pts = {addPoint(tetPointLabels[0]), addPoint(tetPointLabels[1])};
            r.w = {phi[0], phi[1], phi[2], phi[3]};
        }
        // the closest face's value: psis_ = linearInterpolate(psi) on an internal face, lambda*(P - N) + N
        // (surfaceInterpolationScheme.C:118-164); on a boundary face the patch's value, the cell's on an empty patch
        if (closestFace < m.nInternalFaces())
        {
            r.faceKind = 0;
            r.faceOwner = addCell(m.owner()[static_cast<std::size_t>(closestFace)]);
            r.faceNeighbour = addCell(m.neighbour()[static_cast<std::size_t>(closestFace)]);
            r.lambda = g.weights()[static_cast<std::size_t>(closestFace)];
        }
        else
        {
            r.faceKind = 1;
            r.faceLocal = closestFace;   // a mesh face; made a stencil face by pointWeights
        }
    }

    // pointMVCWeight's constructor at faceIndex -1 (pointMVCWeight.C:206-258) and calcWeights over the cell's faces
    // (.C:84-203), transcribed; toGlobal is cellPoints, ascending (primitiveMeshCellPoints.C, invertManyToMany)
    template<typename AddPoint>
    void pointMVCWeights(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        label c,
        const std::vector<label>& cFaces,
        const vector& position,
        FaceRecipe& r,
        AddPoint&& addPoint)
    {
        (void)g;
        std::vector<label> toGlobal;
        for (const label f : cFaces)
        {
            for (label k = 0; k < m.faceSize(f); ++k)
            {
                toGlobal.push_back(m.faceVert(f, k));
            }
        }
        std::sort(toGlobal.begin(), toGlobal.end());
        toGlobal.erase(std::unique(toGlobal.begin(), toGlobal.end()), toGlobal.end());
        std::map<label, std::size_t> toLocal;
        for (std::size_t i = 0; i < toGlobal.size(); ++i)
        {
            toLocal[toGlobal[i]] = i;
        }
        const std::size_t np = toGlobal.size();
        std::vector<scalar> weights(np, 0.0);
        std::vector<vector> uVec(np);
        std::vector<scalar> dist(np);
        for (const label pt : toGlobal)
        {
            r.pts.push_back(addPoint(pt));
        }
        bool done = false;
        for (std::size_t pid = 0; pid < np && !done; ++pid)
        {
            const vector& pt = m.points()[static_cast<std::size_t>(toGlobal[pid])];
            uVec[pid] = pt - position;
            dist[pid] = mag(uVec[pid]);
            if (dist[pid] < kSmall)
            {
                weights[pid] = 1.0;
                done = true;
            }
        }
        if (!done)
        {
            for (std::size_t pid = 0; pid < np; ++pid)
            {
                uVec[pid] = uVec[pid]/dist[pid];
            }
            mvc3D(m, cFaces, toLocal, uVec, dist, weights);
        }
        r.w = weights;
    }

    // pointMVCWeight::calcWeights for a face (pointMVCWeight.C:37-82): the 2-D weights over its vertices alone
    static void mvcFace(
        const PrimitiveMesh& m,
        label f,
        const std::map<label, std::size_t>& toLocal,
        const std::vector<vector>& u,
        const std::vector<scalar>& dist,
        std::vector<scalar>& weights)
    {
        std::fill(weights.begin(), weights.end(), 0.0);
        const label n = m.faceSize(f);
        std::vector<scalar> theta(static_cast<std::size_t>(n));
        for (label j = 0; j < n; ++j)
        {
            const label jPlus1 = (j + 1) % n;
            const scalar l = mag(u[static_cast<std::size_t>(j)] - u[static_cast<std::size_t>(jPlus1)]);
            theta[static_cast<std::size_t>(j)] = 2.0*std::asin(l/2.0);
        }
        scalar sumWeight = 0;
        for (label j = 0; j < n; ++j)
        {
            const std::size_t pid = toLocal.at(m.faceVert(f, j));
            const label jMin1 = (j + n - 1) % n;
            weights[pid] = 1.0/dist[pid]*(std::tan(theta[static_cast<std::size_t>(jMin1)]/2.0)
                                          + std::tan(theta[static_cast<std::size_t>(j)]/2.0));
            sumWeight += weights[pid];
        }
        if (sumWeight >= kSmall)
        {
            for (scalar& w : weights)
            {
                w /= sumWeight;
            }
        }
    }

    // pointMVCWeight::calcWeights over the cell (pointMVCWeight.C:84-203)
    static void mvc3D(
        const PrimitiveMesh& m,
        const std::vector<label>& cFaces,
        const std::map<label, std::size_t>& toLocal,
        const std::vector<vector>& uVec,
        const std::vector<scalar>& dist,
        std::vector<scalar>& weights)
    {
        std::vector<scalar> alpha;
        std::vector<scalar> theta;
        std::vector<vector> u;
        auto grow = [](auto& v, std::size_t j)
        {
            if (v.size() <= j)
            {
                v.resize(j + 1);
            }
        };
        for (const label facei : cFaces)
        {
            const label n = m.faceSize(facei);
            for (label j = 0; j < n; ++j)
            {
                grow(u, static_cast<std::size_t>(j));
                u[static_cast<std::size_t>(j)] = uVec[toLocal.at(m.faceVert(facei, j))];
            }
            vector v{0, 0, 0};
            for (label j = 0; j < n; ++j)
            {
                const label jPlus1 = (j + 1) % n;
                vector temp = cross(u[static_cast<std::size_t>(j)], u[static_cast<std::size_t>(jPlus1)]);
                const scalar magTemp = mag(temp);
                if (magTemp < kVSmall)
                {
                    continue;
                }
                temp = temp/magTemp;
                const scalar l = std::min(mag(u[static_cast<std::size_t>(j)] - u[static_cast<std::size_t>(jPlus1)]), 2.0);
                const scalar angle = 2.0*std::asin(l/2.0);
                v += 0.5*angle*temp;
            }
            const scalar vNorm = mag(v);
            v = v/vNorm;
            if (dot(v, u[0]) < 0)
            {
                v = scalar(-1)*v;
            }
            for (label j = 0; j < n; ++j)
            {
                const label jPlus1 = (j + 1) % n;
                const vector n0 = normalised(cross(u[static_cast<std::size_t>(j)], v));
                const vector n1 = normalised(cross(u[static_cast<std::size_t>(jPlus1)], v));
                scalar l = std::min(mag(n0 - n1), 2.0);
                grow(alpha, static_cast<std::size_t>(j));
                alpha[static_cast<std::size_t>(j)] = 2.0*std::asin(l/2.0);
                const vector temp = cross(n0, n1);
                if (dot(temp, v) < 0.0)
                {
                    alpha[static_cast<std::size_t>(j)] = -alpha[static_cast<std::size_t>(j)];
                }
                l = std::min(mag(u[static_cast<std::size_t>(j)] - v), 2.0);
                grow(theta, static_cast<std::size_t>(j));
                theta[static_cast<std::size_t>(j)] = 2.0*std::asin(l/2.0);
            }
            bool outlierFlag = false;
            for (label j = 0; j < n; ++j)
            {
                if (std::fabs(theta[static_cast<std::size_t>(j)]) < kSmall)
                {
                    outlierFlag = true;
                    const std::size_t pid = toLocal.at(m.faceVert(facei, j));
                    weights[pid] += vNorm/dist[pid];
                    break;
                }
            }
            if (outlierFlag)
            {
                continue;
            }
            scalar sum = 0.0;
            for (label j = 0; j < n; ++j)
            {
                const label jMin1 = (j + n - 1) % n;
                sum += 1.0/std::tan(theta[static_cast<std::size_t>(j)])
                     *(std::tan(alpha[static_cast<std::size_t>(j)]/2.0) + std::tan(alpha[static_cast<std::size_t>(jMin1)]/2.0));
            }
            // the point on the polygon: 2-D weights over its vertices, and calcWeights returns without the cell's
            // normalisation (.C:170-176)
            if (std::fabs(sum) < kSmall)
            {
                mvcFace(m, facei, toLocal, u, dist, weights);
                return;
            }
            for (label j = 0; j < n; ++j)
            {
                const std::size_t pid = toLocal.at(m.faceVert(facei, j));
                const label jMin1 = (j + n - 1) % n;
                weights[pid] += vNorm/sum/dist[pid]/std::sin(theta[static_cast<std::size_t>(j)])
                              *(std::tan(alpha[static_cast<std::size_t>(j)]/2.0)
                                + std::tan(alpha[static_cast<std::size_t>(jMin1)]/2.0));
            }
        }
        scalar sumWeight = 0;
        for (const scalar w : weights)
        {
            sumWeight += w;
        }
        if (std::fabs(sumWeight) < kSmall)
        {
            return;
        }
        for (scalar& w : weights)
        {
            w /= sumWeight;
        }
    }

    static bool pointSafePatchType(const std::string& t)
    {
        return t == "patch" || t == "wall" || t == "mappedPatch" || t == "mappedWall" || t == "empty";
    }

    // volPointInterpolation's weights at the stencil's points (volPointInterpolation.C:65-256): which points are patch
    // points (on a face of a patch neither empty nor coupled), their boundary faces' 1/|p - Cf| in the boundary's
    // pointFaces order (ascending boundary face), every other point's cells' 1/|p - C| in pointCells order (ascending
    // cell); each normalised by its sum. The boundary faces read become the stencil's faces
    template<typename AddCell>
    void pointWeights(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& patches,
        const std::string& who,
        AddCell&& addCell)
    {
        const label nIntF = m.nInternalFaces();
        std::vector<label> facePatch(static_cast<std::size_t>(m.nFaces() - nIntF), -1);
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            const FvPatch& pp = patches[pi];
            for (label i = 0; i < pp.size; ++i)
            {
                facePatch[static_cast<std::size_t>(pp.start + i - nIntF)] = static_cast<label>(pi);
            }
        }
        std::map<label, label> needed;
        for (std::size_t k = 0; k < pointMesh_.size(); ++k)
        {
            needed[pointMesh_[k]] = static_cast<label>(k);
        }
        std::vector<char> isPatchPoint(pointMesh_.size(), 0);
        std::vector<std::vector<label>> pFaces(pointMesh_.size());
        std::vector<std::vector<label>> pCells(pointMesh_.size());
        for (label f = 0; f < m.nFaces(); ++f)
        {
            for (label k = 0; k < m.faceSize(f); ++k)
            {
                auto it = needed.find(m.faceVert(f, k));
                if (it == needed.end())
                {
                    continue;
                }
                const std::size_t l = static_cast<std::size_t>(it->second);
                pCells[l].push_back(m.owner()[static_cast<std::size_t>(f)]);
                if (f < nIntF)
                {
                    pCells[l].push_back(m.neighbour()[static_cast<std::size_t>(f)]);
                    continue;
                }
                pFaces[l].push_back(f);
                const FvPatch& pp = patches[static_cast<std::size_t>(facePatch[static_cast<std::size_t>(f - nIntF)])];
                if (pp.type == "empty")
                {
                    continue;
                }
                if (!pointSafePatchType(pp.type))
                {
                    throw std::runtime_error(who + "a point the interpolation reads lies on patch '" + pp.name + "' ("
                                             + pp.type + "), whose point patch constrains or couples the point values "
                                             "(pointConstraints::constrain, volPointInterpolate.C:300-322); ported for "
                                             "patch, wall and mapped patches only. Refused.");
                }
                isPatchPoint[l] = 1;
            }
        }
        std::map<label, label> faceLocal;
        auto addFace = [&](label f)
        {
            auto it = faceLocal.find(f);
            if (it != faceLocal.end())
            {
                return it->second;
            }
            const label l = static_cast<label>(facePatch_.size());
            const label pi = facePatch[static_cast<std::size_t>(f - nIntF)];
            facePatch_.push_back(pi);
            faceOfPatch_.push_back(f - patches[static_cast<std::size_t>(pi)].start);
            faceLocal[f] = l;
            return l;
        };
        points_.assign(pointMesh_.size(), PointRecipe());
        for (std::size_t l = 0; l < pointMesh_.size(); ++l)
        {
            const vector& x = m.points()[static_cast<std::size_t>(pointMesh_[l])];
            PointRecipe& q = points_[l];
            q.patch = isPatchPoint[l] != 0;
            scalar sum = 0;
            if (q.patch)
            {
                std::sort(pFaces[l].begin(), pFaces[l].end());
                for (const label f : pFaces[l])
                {
                    const FvPatch& pp = patches[static_cast<std::size_t>(facePatch[static_cast<std::size_t>(f - nIntF)])];
                    if (pp.type == "empty")
                    {
                        continue;
                    }
                    const scalar w = 1.0/mag(x - g.Cf()[static_cast<std::size_t>(f)]);
                    q.src.push_back(addFace(f));
                    q.w.push_back(w);
                    sum += w;
                }
            }
            else
            {
                std::sort(pCells[l].begin(), pCells[l].end());
                pCells[l].erase(std::unique(pCells[l].begin(), pCells[l].end()), pCells[l].end());
                for (const label c : pCells[l])
                {
                    const scalar w = 1.0/mag(x - g.C()[static_cast<std::size_t>(c)]);
                    q.src.push_back(addCell(c));
                    q.w.push_back(w);
                    sum += w;
                }
            }
            for (scalar& w : q.w)
            {
                w /= sum;
            }
        }
        // cellPointFace's boundary faces: a stencil face, or the cell's value on an empty patch
        for (FaceRecipe& r : faces_)
        {
            if (scheme_ != Scheme::CellPointFace || r.faceKind != 1)
            {
                continue;
            }
            const label f = r.faceLocal;
            const FvPatch& pp = patches[static_cast<std::size_t>(facePatch[static_cast<std::size_t>(f - nIntF)])];
            if (pp.type == "empty")
            {
                r.faceKind = 2;
                r.faceLocal = -1;
            }
            else if (!pointSafePatchType(pp.type))
            {
                // a coupled or constraint patch's psis_ is not its patch value (surfaceInterpolationScheme.C:118-164
                // interpolates across a coupled patch); only the plain patch types' value is ported
                throw std::runtime_error(who + "cellPointFace's closest face to a sample lies on patch '" + pp.name
                                         + "' (" + pp.type + "), whose interpolated face value is not its patch "
                                         "value; ported for patch, wall and mapped patches only. Refused.");
            }
            else
            {
                r.faceLocal = addFace(f);
            }
        }
    }

    vector faceValue(
        const FaceRecipe& r,
        const std::vector<vector>& cellValues,
        const std::vector<vector>& faceValues,
        const vector& cellV) const
    {
        if (r.faceKind == 0)
        {
            const vector& P = cellValues[static_cast<std::size_t>(r.faceOwner)];
            const vector& N = cellValues[static_cast<std::size_t>(r.faceNeighbour)];
            return r.lambda*(P - N) + N;
        }
        if (r.faceKind == 1)
        {
            return faceValues[static_cast<std::size_t>(r.faceLocal)];
        }
        return cellV;
    }

    Scheme scheme_ = Scheme::Cell;
    bool active_ = false;
    std::vector<char> asHeld_;
    std::string who_;
    mutable std::vector<vector> faceValues0_;
    mutable bool haveFaceValues0_ = false;
    label nFaces_ = 0;
    std::vector<label> cells_;
    std::vector<label> facePatch_;
    std::vector<label> faceOfPatch_;
    std::vector<label> pointMesh_;
    std::vector<FaceRecipe> faces_;
    std::vector<PointRecipe> points_;
};

} // namespace mapped
} // namespace brae
