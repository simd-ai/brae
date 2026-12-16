#pragma once
// OpenFOAM's surfaceDisplacement point condition: each of the patch's points projected onto the searchable surfaces of
// its `geometry` dictionary -- to the nearest point, along the point normals or along a fixed direction -- and moved
// toward the projection by at most |velocity*deltaT| a step. The host reference.
//
// provenance:
//   openfoam: src/fvMotionSolver/pointPatchFields/derived/surfaceDisplacement/
//                 surfaceDisplacementPointPatchVectorField.C:52-294 (calcProjection), :314-343 (the dictionary
//                 constructor), :428-466 (updateCoeffs), :469-488 (write)
//             src/OpenFOAM/fields/pointPatchFields/basic/fixedValue/fixedValuePointPatchField.H:83-89 and
//                 basic/value/valuePointPatchField.C:35-58 (`value` is MUST_READ)
//             src/OpenFOAM/meshes/primitiveMesh/PrimitivePatch/PrimitivePatchMeshData.C:170-204 (calcPointNormals),
//                 :287-308 (calcFaceNormals), PrimitivePatchPointAddressing.C:63-99 (pointFaces, ascending)
//             src/OpenFOAM/meshes/meshShapes/face/faceI.H:104-109 (unitNormal), face.C:576-631 (areaNormal)
//             src/OpenFOAM/meshes/polyMesh/polyMesh.C:1263 (bounds_ = boundBox(points_) at every movePoints),
//                 src/OpenFOAM/meshes/boundBox/boundBoxI.H:205-208 (mag)
//             src/OpenFOAM/primitives/VectorSpace/VectorSpaceI.H:488-498 (normalised),
//                 Vector/VectorI.H:121-136 (normalise)
//   tests:    tests/bc_rows/rows_point.py b_surface_displacement -- interFoam's row, an arm per projectMode and one
//             with wedgePlane, against OpenFOAM v2412.
//
// WHAT IT READS AT updateCoeffs, all of it the mesh as it stands before this step's move: the point field at the
// patch's points (patchInternalField: the last curPoints', with any earlier patch's values of this update over it),
// the motion solver's points0, the mesh's points -- their bounding box sets the search radius and the ray length, and
// the patch's point normals are made from them -- and this step's deltaT. The condition keeps no state of its own: a
// restart carries it in pointDisplacement's internal field, which the motion solver reads back.
//
// NOT PORTED, refused by name: `frozenPointsZone` (the motion path carries no point zones), wedgePlane 3 (OpenFOAM's
// test admits it, :175, and then writes past the vector's three components), and every searchable surface but a plane
// (searchable_surfaces_cpp.cuh).
#include "cf_types.cuh"
#include "displacement_point_patch_fields_cpp.cuh"
#include "face_area_weight_ami_cpp.cuh"
#include "foam_dict.cuh"
#include "searchable_surfaces_cpp.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

class SurfaceDisplacementPointPatchVectorField : public DisplacementPointPatchCondition
{
public:
    enum class ProjectMode
    {
        nearest,
        pointNormal,
        fixedNormal
    };

    // the dictionary constructor (:314-343). meshPoints are the patch's (pointPatch::meshPoints), faces its faces in
    // mesh point labels in the patch's order, pointFaces each local point's faces, ascending
    SurfaceDisplacementPointPatchVectorField(
        const FoamDict& d,
        const std::string& who,
        const std::string& patchName,
        const std::vector<label>& meshPoints,
        const std::vector<std::vector<label>>& faces,
        const std::vector<std::vector<label>>& pointFaces)
    :
        who_(who),
        patchName_(patchName),
        meshPoints_(meshPoints),
        faces_(faces),
        pointFaces_(pointFaces)
    {
        // fixedValuePointPatchVectorField(p, iF, dict): `value` MUST_READ (valuePointPatchField.C:35-58)
        value_ = displacementPointPatchDetail::requiredVectorField(d, "value", who, meshPoints.size());
        velocity_ = displacementPointPatchDetail::requiredVector(d, "velocity", who);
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
        if (wedgePlane_ == 3)
        {
            throw std::runtime_error(who + ": `wedgePlane 3`. OpenFOAM's test admits 0 to vector::nComponents, 3 "
                                     "included (:175, :261), and then reads and zeroes component 3 of a vector that "
                                     "has three, writing into the next point's x; refused.");
        }
        if (d.find("frozenPointsZone"))
        {
            throw std::runtime_error(who + ": `frozenPointsZone` holds a point zone's points at points0 (:76-88, "
                                     ":122-126, :215-219). brae's displacementLaplacian carries no point zones; "
                                     "refused.");
        }
        // :335-342
        if (velocity_.x < 0 || velocity_.y < 0 || velocity_.z < 0)
        {
            throw std::runtime_error(who + ": every component of `velocity` must be positive; OpenFOAM stops "
                                     "(:335-342).");
        }
    }

    std::string type() const override
    {
        return "surfaceDisplacement";
    }

    // the generic update has neither the point field nor points0 nor deltaT; the motion solver calls the one below
    std::vector<vector> updateCoeffs(
        scalar time,
        const std::vector<vector>& localPoints) const override
    {
        (void)time;
        (void)localPoints;
        throw std::runtime_error(who_ + ": updateCoeffs needs the motion solver's point field, points0 and deltaT.");
    }

    // updateCoeffs (:428-466): the projection from points0, its offset from the current displacement clipped to
    // |velocity*deltaT|, added to it. currentDisplacement is the point field at the patch's points as it stands,
    // points0 and points the mesh's (all of them), deltaT this step's
    std::vector<vector> updateCoeffs(
        const std::vector<vector>& currentDisplacement,
        const std::vector<vector>& points0,
        const std::vector<vector>& points,
        scalar deltaT) const
    {
        std::vector<vector> displacement(currentDisplacement);
        // BRAE_CONTROL_SURFACE_DISPLACEMENT_NO_PROJECTION=1: calcProjection skipped, the displacement left where it is,
        // as a port that never projected would; every arm of the row interFoam/surfaceDisplacement goes red
        static const bool noProjection = std::getenv("BRAE_CONTROL_SURFACE_DISPLACEMENT_NO_PROJECTION") != nullptr;
        if (!noProjection)
        {
            calcProjection(displacement, points0, points);
        }
        // BRAE_CONTROL_SURFACE_DISPLACEMENT_NO_CLIP=1: the offset taken whole, the velocity limit ignored; the paddle
        // reaches the surface in one step and every arm of the row goes red
        static const bool noClip = std::getenv("BRAE_CONTROL_SURFACE_DISPLACEMENT_NO_CLIP") != nullptr;
        const vector clipVelocity = velocity_*deltaT;
        const scalar magClip = mag(clipVelocity);
        std::vector<vector> out(displacement.size());
        for (std::size_t i = 0; i < displacement.size(); ++i)
        {
            vector d = displacement[i] - currentDisplacement[i];
            const scalar magD = mag(d);
            if (magD > ROOTVSMALL_ && !noClip)
            {
                d = d/magD;
                d = d*std::min(magD, magClip);
            }
            out[i] = currentDisplacement[i] + d;
        }
        return out;
    }

    // fixedValuePointPatchField::write (type, value), then velocity, geometry, projectMode, and projectDirection and
    // wedgePlane where they differ from Zero and -1 (:469-488)
    std::vector<PointPatchEntry> entries() const override
    {
        std::vector<PointPatchEntry> e;
        e.push_back(displacementPointPatchDetail::vectorEntry("velocity", velocity_));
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

    bool valueFirst() const override
    {
        return true;
    }

    // the `value` the dictionary constructor read: the patch's values before the first update
    const std::vector<vector>& startValue() const
    {
        return value_;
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

    // calcProjection (:52-294): each point's projection from points0 + displacement, as a displacement from points0;
    // a point that hits nothing keeps its displacement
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

            // knock out the wedge component (0 to 2; 3 is refused at construction)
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
                "surfaceDisplacement : on patch %s did not project %d out of %d points.\n",
                patchName_.c_str(),
                static_cast<int>(nNotProjected),
                static_cast<int>(n));
        }
    }

    static scalar& component(
        vector& v,
        int c)
    {
        return c == 0 ? v.x : (c == 1 ? v.y : v.z);
    }

    std::string who_;
    std::string patchName_;
    std::vector<label> meshPoints_;
    std::vector<std::vector<label>> faces_;
    std::vector<std::vector<label>> pointFaces_;
    std::vector<vector> value_;
    vector velocity_{0, 0, 0};
    std::string geometryText_;
    SearchableSurfaces surfaces_;
    ProjectMode projectMode_ = ProjectMode::nearest;
    vector projectDir_{0, 0, 0};
    int wedgePlane_ = -1;
};

} // namespace brae
