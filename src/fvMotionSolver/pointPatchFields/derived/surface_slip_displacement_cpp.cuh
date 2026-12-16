#pragma once
// OpenFOAM's surfaceSlipDisplacement point condition: each of the patch's points, as the point field holds it,
// projected onto the searchable surfaces of its `geometry` dictionary -- to the nearest point, along the point normals
// or along a fixed direction -- and the projection written into the point field. The host reference.
//
// provenance:
//   openfoam: src/fvMotionSolver/pointPatchFields/derived/surfaceSlipDisplacement/
//                 surfaceSlipDisplacementPointPatchVectorField.H:74-76 (a pointPatchVectorField, not fixedValue),
//                 .C:53-296 (calcProjection, surface_projection_cpp.cuh), :315-344 (the dictionary constructor),
//                 :441-472 (updateCoeffs), :475-501 (write)
//             src/fvMotionSolver/fvPatchFields/derived/surfaceSlipDisplacement/surfaceSlipDisplacementFvPatchField.H
//                 (the cell field's own: a slip, and `value` written)
//             src/fvMotionSolver/fvMotionSolvers/fvMotionSolver/fvMotionSolverTemplates.C:36-67
//                 (cellMotionBoundaryTypes: not fixedValue, so the cell field takes this type's own name)
//             src/OpenFOAM/fields/pointPatchFields/pointPatchField/pointPatchField.C:295-310 (updateCoeffs sets
//                 updated; evaluate updates only when not updated)
//   tests:    tests/bc_rows/rows_point.py b_surface_slip_displacement -- interFoam's row, an arm per projectMode and
//             one with wedgePlane, against OpenFOAM v2412.
//
// WHERE THE PROJECTION GOES. updateCoeffs projects patchInternalField() -- the point field at the patch's points:
// the last curPoints', with every earlier patch's values of this update over it -- and writes the result into the
// point field (setInInternalField, :467). displacementLaplacian calls it in solve() (:345), before the cell field's
// patches are updated (:349), so a later cellMotion patch's face average reads the projected values at the points it
// shares with this patch -- and an earlier one's too, as the projection writes over their values. curPoints then
// interpolates the cells to the points (the patch's own from its slip face values) and evaluates the point patches:
// this one was updated in solve() and is not updated again (pointPatchField.C:300-310), so the interpolated values
// stay. MEASURED with OpenFOAM v2412 on the row's tank: the floor's points never leave y = 0, and the paddle's and the
// outlet's cellMotion values take the projection from their corners (U 9.0e-02 from a plain slip, the nearest arm).
//
// The condition keeps no state of its own: a restart carries it in pointDisplacement's internal field and in the cell
// field's slip, which the motion solver reads back.
//
// NOT PORTED, refused by name: `frozenPointsZone` (the motion path carries no point zones), `scale` (a PatchFunction1
// the displacement is multiplied by after the projection, :276-284), and every searchable surface but a plane
// (searchable_surfaces_cpp.cuh).
#include "cf_types.cuh"
#include "displacement_point_patch_fields_cpp.cuh"
#include "foam_dict.cuh"
#include "surface_projection_cpp.cuh"
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

class SurfaceSlipDisplacementPointPatchVectorField
{
public:
    // the dictionary constructor (:313-344): no `value` (pointPatchVectorField(p, iF, dict) reads none). meshPoints
    // are the patch's (pointPatch::meshPoints), faces its faces in mesh point labels in the patch's order, pointFaces
    // each local point's faces, ascending
    SurfaceSlipDisplacementPointPatchVectorField(
        const FoamDict& d,
        const std::string& who,
        const std::string& patchName,
        const std::vector<label>& meshPoints,
        const std::vector<std::vector<label>>& faces,
        const std::vector<std::vector<label>>& pointFaces)
    :
        projection_(d, who, "surfaceSlipDisplacement", patchName, meshPoints, faces, pointFaces)
    {
        if (d.find("frozenPointsZone"))
        {
            throw std::runtime_error(who + ": `frozenPointsZone` holds a point zone's points at points0 (:79-89, "
                                     ":119-123, :207-211). brae's displacementLaplacian carries no point zones; "
                                     "refused.");
        }
        if (d.find("scale"))
        {
            throw std::runtime_error(who + ": `scale`, a PatchFunction1 of the time the projected displacement is "
                                     "multiplied by (:334-343, :276-284). brae reads no PatchFunction1 here; "
                                     "refused.");
        }
    }

    // updateCoeffs (:441-472): the projection of the point field at the patch's points, from points0, which the
    // motion solver writes into the point field. currentDisplacement is that field at the patch's points as it
    // stands, points0 and points the mesh's (all of them)
    std::vector<vector> updateCoeffs(
        const std::vector<vector>& currentDisplacement,
        const std::vector<vector>& points0,
        const std::vector<vector>& points) const
    {
        std::vector<vector> displacement(currentDisplacement);
        // BRAE_CONTROL_SURFACE_SLIP_NO_PROJECTION=1: calcProjection skipped, the point field left as it stands, as a
        // port that slid the cells and never projected would; every arm of the row interFoam/surfaceSlipDisplacement
        // goes red
        static const bool noProjection = std::getenv("BRAE_CONTROL_SURFACE_SLIP_NO_PROJECTION") != nullptr;
        if (!noProjection)
        {
            projection_.calcProjection(displacement, points0, points);
        }
        return displacement;
    }

    // pointPatchField::write (type), then geometry, projectMode, and projectDirection and wedgePlane where they differ
    // from Zero and -1 (:475-501); no value
    std::vector<PointPatchEntry> entries() const
    {
        return projection_.entries();
    }

private:
    SurfaceProjection projection_;
};

} // namespace brae
