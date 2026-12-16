#pragma once
// OpenFOAM's surfaceDisplacement point condition: each of the patch's points projected onto the searchable surfaces of
// its `geometry` dictionary -- to the nearest point, along the point normals or along a fixed direction -- and moved
// toward the projection by at most |velocity*deltaT| a step. The host reference.
//
// provenance:
//   openfoam: src/fvMotionSolver/pointPatchFields/derived/surfaceDisplacement/
//                 surfaceDisplacementPointPatchVectorField.C:52-294 (calcProjection, surface_projection_cpp.cuh),
//                 :314-343 (the dictionary constructor), :428-466 (updateCoeffs), :469-488 (write)
//             src/OpenFOAM/fields/pointPatchFields/basic/fixedValue/fixedValuePointPatchField.H:83-89 and
//                 basic/value/valuePointPatchField.C:35-58 (`value` is MUST_READ)
//   tests:    tests/bc_rows/rows_point.py b_surface_displacement -- interFoam's row, an arm per projectMode and one
//             with wedgePlane, against OpenFOAM v2412.
//
// WHAT IT READS AT updateCoeffs, all of it the mesh as it stands before this step's move: the point field at the
// patch's points (patchInternalField: the last curPoints', with any earlier patch's values of this update over it),
// the motion solver's points0, the mesh's points (surface_projection_cpp.cuh) and this step's deltaT. The condition
// keeps no state of its own: a restart carries it in pointDisplacement's internal field, which the motion solver reads
// back.
//
// THE PROJECTION IS surfaceSlipDisplacement's TOO (surface_projection_cpp.cuh): OpenFOAM's two calcProjection functions
// are one law in two copies. What is this condition's own is here: `value` and `velocity`, the clip, the wedge test
// that admits 3 (refused below) and the frozen zone's citations.
//
// NOT PORTED, refused by name: `frozenPointsZone` (the motion path carries no point zones), wedgePlane 3 (OpenFOAM's
// test admits it, :175, and then writes past the vector's three components), and every searchable surface but a plane
// (searchable_surfaces_cpp.cuh).
#include "cf_types.cuh"
#include "displacement_point_patch_fields_cpp.cuh"
#include "foam_dict.cuh"
#include "surface_projection_cpp.cuh"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

class SurfaceDisplacementPointPatchVectorField : public DisplacementPointPatchCondition
{
public:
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
        // fixedValuePointPatchVectorField(p, iF, dict): `value` MUST_READ (valuePointPatchField.C:35-58)
        value_(displacementPointPatchDetail::requiredVectorField(d, "value", who, meshPoints.size())),
        velocity_(displacementPointPatchDetail::requiredVector(d, "velocity", who)),
        projection_(d, who, "surfaceDisplacement", patchName, meshPoints, faces, pointFaces)
    {
        if (projection_.wedgePlane() == 3)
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
            projection_.calcProjection(displacement, points0, points);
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
        for (const PointPatchEntry& p : projection_.entries())
        {
            e.push_back(p);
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
    // doubleScalarROOTVSMALL (doubleScalar.H:65)
    static constexpr scalar ROOTVSMALL_ = 1.0e-150;

    std::string who_;
    std::vector<vector> value_;
    vector velocity_{0, 0, 0};
    SurfaceProjection projection_;
};

} // namespace brae
