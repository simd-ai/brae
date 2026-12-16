#pragma once
// The projection OpenFOAM's surfaceDisplacement and surfaceSlipDisplacement point conditions share: each of a patch's
// points, set out from points0 + its displacement, projected onto the searchable surfaces of the condition's
// `geometry` dictionary -- to the nearest point, along the patch's point normals or along a fixed direction -- and
// handed back as a displacement from points0. The host reference.
//
// provenance:
//   openfoam: src/fvMotionSolver/pointPatchFields/derived/surfaceDisplacement/
//                 surfaceDisplacementPointPatchVectorField.C:52-294 (calcProjection), :324-332 (the entries read)
//             src/fvMotionSolver/pointPatchFields/derived/surfaceSlipDisplacement/
//                 surfaceSlipDisplacementPointPatchVectorField.C:53-296 (calcProjection), :324-332 (the entries read)
//             src/OpenFOAM/meshes/primitiveMesh/PrimitivePatch/PrimitivePatchMeshData.C:170-204 (calcPointNormals),
//                 :287-308 (calcFaceNormals), PrimitivePatchPointAddressing.C:63-99 (pointFaces, ascending)
//             src/OpenFOAM/meshes/meshShapes/face/faceI.H:104-109 (unitNormal), face.C:576-631 (areaNormal)
//             src/OpenFOAM/meshes/polyMesh/polyMesh.C:1263 (bounds_ = boundBox(points_) at every movePoints),
//                 src/OpenFOAM/meshes/boundBox/boundBoxI.H:205-208 (mag)
//             src/OpenFOAM/primitives/VectorSpace/VectorSpaceI.H:488-498 (normalised),
//                 Vector/VectorI.H:121-136 (normalise)
//   tests:    tests/bc_rows/rows_point.py b_surface_displacement and b_surface_slip_displacement, interFoam's two rows,
//             an arm per projectMode and one with wedgePlane each, against OpenFOAM v2412.
//
// ONE LAW, TWO COPIES IN OpenFOAM. The two calcProjection functions are the same code line for line (measured with
// diff), but for four things. Two are each condition's and not here: the frozenPointsZone (both reset a frozen point
// to points0 less the mesh's point; both refused by name, the motion path carrying no point zones) and
// surfaceSlipDisplacement's `scale` (a PatchFunction1 the displacement is multiplied by after the projection,
// :276-284; refused by name). The name the "did not project" line gives is handed in. And the wedge test:
// surfaceDisplacement's admits wedgePlane 0 to 3 (`<= vector::nComponents`, :175, :261) and writes past the vector at
// 3, which that condition refuses at construction; surfaceSlipDisplacement's admits 0 to 2 (`<`, :172, :253) and
// runs 3 as no wedge at all. So the knock-out here is for 0 to 2, each condition's own behaviour on every wedgePlane
// it runs.
//
// WHAT IT READS, all of it the mesh as it stands before this step's move: the displacement it is handed (each
// condition's patchInternalField), the motion solver's points0, and the mesh's points -- their bounding box sets the
// search radius and the ray length, and the patch's point normals are made from them.
//
// NOT PORTED, refused by name where the dictionary is read: every searchable surface but a plane
// (searchable_surfaces_cpp.cuh).
#include "cf_types.cuh"
#include "displacement_point_patch_fields_cpp.cuh"
#include "face_area_weight_ami_cpp.cuh"
#include "foam_dict.cuh"
#include "searchable_surfaces_cpp.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

class SurfaceProjection
{
public:
    enum class ProjectMode
    {
        nearest,
        pointNormal,
        fixedNormal
    };

    // the entries both dictionary constructors read alike (:324-332 in both files): `geometry`, `projectMode`,
    // `projectDirection` under fixedNormal and `wedgePlane`. typeName is the condition's, for the "did not project"
    // line; meshPoints are the patch's (pointPatch::meshPoints), faces its faces in mesh point labels in the patch's
    // order, pointFaces each local point's faces, ascending
    SurfaceProjection(
        const FoamDict& d,
        const std::string& who,
        const std::string& typeName,
        const std::string& patchName,
        const std::vector<label>& meshPoints,
        const std::vector<std::vector<label>>& faces,
        const std::vector<std::vector<label>>& pointFaces)
    :
        typeName_(typeName),
        patchName_(patchName),
        meshPoints_(meshPoints),
        faces_(faces),
        pointFaces_(pointFaces)
    {
        const FoamDict* geometry = d.subDict("geometry");
        if (!geometry)
        {
            throw std::runtime_error(who + ": no `geometry` dictionary; OpenFOAM reads it with subDict (:324).");
        }
        geometryText_ = displacementPointPatchDetail::dictText(*geometry, 12);
        surfaces_ = SearchableSurfaces::fromDict(*geometry, who);
        const std::string mode = d.wordOr("projectMode", "");
        if (mode == "nearest")
        {
            projectMode_ = ProjectMode::nearest;
        }
        else if (mode == "pointNormal")
        {
            projectMode_ = ProjectMode::pointNormal;
        }
        else if (mode == "fixedNormal")
        {
            projectMode_ = ProjectMode::fixedNormal;
        }
        else
        {
            throw std::runtime_error(who + ": `projectMode " + mode + "` is not one of nearest, pointNormal, "
                                     "fixedNormal; OpenFOAM reads it with Enum::get (:43-47, :325).");
        }
        // read under fixedNormal only, Zero otherwise (:326-331)
        if (projectMode_ == ProjectMode::fixedNormal)
        {
            projectDir_ = displacementPointPatchDetail::requiredVector(d, "projectDirection", who);
        }
        if (const std::vector<std::string>* w = d.find("wedgePlane"))
        {
            char* end = nullptr;
            const long v = (w->size() == 1) ? std::strtol(w->front().c_str(), &end, 10) : 0;
            if (w->size() != 1 || end == w->front().c_str() || *end != '\0')
            {
                throw std::runtime_error(who + ": `wedgePlane` is not a label; OpenFOAM reads it with "
                                         "getOrDefault<label> (:332).");
            }
            wedgePlane_ = static_cast<int>(v);
        }
    }

    ProjectMode projectMode() const
    {
        return projectMode_;
    }

    int wedgePlane() const
    {
        return wedgePlane_;
    }

    // write()'s geometry, projectMode, and projectDirection and wedgePlane where they differ from Zero and -1 (the same
    // four lines in both conditions' write)
    std::vector<PointPatchEntry> entries() const
    {
        std::vector<PointPatchEntry> e;
        e.push_back(textPointPatchEntry("geometry", PointPatchEntry::Kind::block, geometryText_));
        e.push_back(textPointPatchEntry("projectMode", PointPatchEntry::Kind::raw, modeName()));
        if (projectDir_.x != 0 || projectDir_.y != 0 || projectDir_.z != 0)
        {
            e.push_back(displacementPointPatchDetail::vectorEntry("projectDirection", projectDir_));
        }
        if (wedgePlane_ != -1)
        {
            e.push_back(textPointPatchEntry("wedgePlane", PointPatchEntry::Kind::raw, std::to_string(wedgePlane_)));
        }
        return e;
    }

    // calcProjection: each point's projection from points0 + displacement, as a displacement from points0; a point that
    // hits nothing keeps its displacement. points0 and points are the mesh's, all of them
    void calcProjection(
        std::vector<vector>& displacement,
        const std::vector<vector>& points0,
        const std::vector<vector>& points) const
    {
        // mesh.bounds().mag(): the box of the mesh's points as they stand (polyMesh.C:1263), corner to corner
        vector bbMin{1e300, 1e300, 1e300};
        vector bbMax{-1e300, -1e300, -1e300};
        for (const vector& p : points)
        {
            bbMin = vector{std::min(bbMin.x, p.x), std::min(bbMin.y, p.y), std::min(bbMin.z, p.z)};
            bbMax = vector{std::max(bbMax.x, p.x), std::max(bbMax.y, p.y), std::max(bbMax.z, p.z)};
        }
        const scalar projectLen = mag(bbMax - bbMin);

        vector projectVec{0, 0, 0};
        if (projectMode_ == ProjectMode::fixedNormal)
        {
            projectVec = projectLen*normalised(projectDir_);
        }

        const std::size_t n = meshPoints_.size();
        std::vector<vector> start(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            start[i] = points0[static_cast<std::size_t>(meshPoints_[i])] + displacement[i];
        }

        label nNotProjected = 0;
        if (projectMode_ == ProjectMode::nearest)
        {
            const std::vector<PointIndexHit> nearest =
                surfaces_.findNearest(start, std::vector<scalar>(n, projectLen*projectLen));
            for (std::size_t i = 0; i < n; ++i)
            {
                if (nearest[i].hit)
                {
                    displacement[i] = nearest[i].point - points0[static_cast<std::size_t>(meshPoints_[i])];
                }
                else
                {
                    ++nNotProjected;
                }
            }
        }
        else
        {
            // 1. already on a surface: within SMALL of it, from the start as it is (before the wedge knock-out)
            const std::vector<PointIndexHit> nearest =
                surfaces_.findNearest(start, std::vector<scalar>(n, SMALL_*SMALL_));

            // 2. the rays both ways along the projection vectors
            std::vector<vector> projectVecs(n, projectVec);
            if (projectMode_ == ProjectMode::pointNormal)
            {
                const std::vector<vector> pn = pointNormals(points);
                for (std::size_t i = 0; i < n; ++i)
                {
                    projectVecs[i] = projectLen*pn[i];
                }
            }

            // knock out the wedge component, 0 to 2 (see the header)
            std::vector<scalar> offset(n, 0);
            if (wedgePlane_ >= 0 && wedgePlane_ <= 2)
            {
                for (std::size_t i = 0; i < n; ++i)
                {
                    offset[i] = component(start[i], wedgePlane_);
                    component(start[i], wedgePlane_) = 0;
                    component(projectVecs[i], wedgePlane_) = 0;
                }
            }

            std::vector<vector> rightEnd(n);
            std::vector<vector> leftEnd(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                rightEnd[i] = start[i] + projectVecs[i];
                leftEnd[i] = start[i] - projectVecs[i];
            }
            const std::vector<PointIndexHit> rightHit = surfaces_.findAnyIntersection(start, rightEnd);
            const std::vector<PointIndexHit> leftHit = surfaces_.findAnyIntersection(start, leftEnd);

            // 3. nearest, else the nearer of the two hits
            for (std::size_t i = 0; i < n; ++i)
            {
                const vector& p0 = points0[static_cast<std::size_t>(meshPoints_[i])];
                if (nearest[i].hit)
                {
                    displacement[i] = nearest[i].point - p0;
                    continue;
                }
                PointIndexHit interPt;
                if (rightHit[i].hit)
                {
                    if (!leftHit[i].hit
                     || magSqr(rightHit[i].point - start[i]) < magSqr(leftHit[i].point - start[i]))
                    {
                        interPt = rightHit[i];
                    }
                    else
                    {
                        interPt = leftHit[i];
                    }
                }
                else if (leftHit[i].hit)
                {
                    interPt = leftHit[i];
                }
                if (interPt.hit)
                {
                    if (wedgePlane_ >= 0 && wedgePlane_ <= 2)
                    {
                        component(interPt.point, wedgePlane_) += offset[i];
                    }
                    displacement[i] = interPt.point - p0;
                }
                else
                {
                    ++nNotProjected;
                }
            }
        }

        if (nNotProjected > 0)
        {
            std::printf(
                "%s : on patch %s did not project %d out of %d points.\n",
                typeName_.c_str(),
                patchName_.c_str(),
                static_cast<int>(nNotProjected),
                static_cast<int>(n));
        }
    }

private:
    // doubleScalarSMALL and doubleScalarROOTVSMALL (doubleScalar.H:62, :65)
    static constexpr scalar SMALL_ = 1.0e-15;
    static constexpr scalar ROOTVSMALL_ = 1.0e-150;

    std::string modeName() const
    {
        switch (projectMode_)
        {
            case ProjectMode::nearest:
                return "nearest";
            case ProjectMode::pointNormal:
                return "pointNormal";
            case ProjectMode::fixedNormal:
                return "fixedNormal";
        }
        return "";
    }

    // Vector::normalise(ROOTVSMALL) and normalised(): zero below the tolerance, else each component over the magnitude
    static vector normalised(const vector& v)
    {
        const scalar s = mag(v);
        return s < ROOTVSMALL_ ? vector{0, 0, 0} : v/s;
    }

    // the patch's pointNormals on the mesh's points: each point's faces' unit normals summed in ascending face order,
    // then normalised (PrimitivePatchMeshData.C:170-204)
    std::vector<vector> pointNormals(const std::vector<vector>& points) const
    {
        std::vector<vector> faceUnitNormals(faces_.size());
        for (std::size_t f = 0; f < faces_.size(); ++f)
        {
            faceUnitNormals[f] = normalised(cpu::ami::faceAreaNormal(faces_[f], points));
        }
        std::vector<vector> n(meshPoints_.size(), vector{0, 0, 0});
        for (std::size_t i = 0; i < meshPoints_.size(); ++i)
        {
            for (const label f : pointFaces_[i])
            {
                n[i] = n[i] + faceUnitNormals[static_cast<std::size_t>(f)];
            }
            n[i] = normalised(n[i]);
        }
        return n;
    }

    static scalar& component(
        vector& v,
        int c)
    {
        return c == 0 ? v.x : (c == 1 ? v.y : v.z);
    }

    std::string typeName_;
    std::string patchName_;
    std::vector<label> meshPoints_;
    std::vector<std::vector<label>> faces_;
    std::vector<std::vector<label>> pointFaces_;
    std::string geometryText_;
    SearchableSurfaces surfaces_;
    ProjectMode projectMode_ = ProjectMode::nearest;
    vector projectDir_{0, 0, 0};
    int wedgePlane_ = -1;
};

} // namespace brae
