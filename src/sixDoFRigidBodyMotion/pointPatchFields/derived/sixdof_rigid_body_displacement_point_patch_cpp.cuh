#pragma once
// The two point conditions that carry a sixDoF body inside a displacement motion solver's pointDisplacement: the patch
// IS the body, and its points move with it while the Laplace equation spreads the motion into the mesh.
//
// provenance:
//   openfoam: src/sixDoFRigidBodyMotion/pointPatchFields/derived/sixDoFRigidBodyDisplacement/
//                 sixDoFRigidBodyDisplacementPointPatchVectorField.C:66-101 (dictionary constructor), :171-253
//                 (updateCoeffs), :256-279 (write)
//             src/sixDoFRigidBodyMotion/pointPatchFields/derived/uncoupledSixDoFRigidBodyDisplacement/
//                 uncoupledSixDoFRigidBodyDisplacementPointPatchVectorField.C:58-80, :145-189, :192-202
//
// The body is the gated library (sixdof_rigid_body_motion_cpp.cuh), built from the patch's OWN dictionary for both the
// coefficients and the state (motion_(dict, dict, time)) -- so a restart reads what write() wrote, the corrected inertia
// included, and adds the parallel-axis term a second time (sixDoFRigidBodyMotion.C:143-156 on IO.C:61's output;
// measured in tests/sixdof_motion_vs_openfoam.sh: 0.17 of the straight run's state on the A arm). It is ported as
// OpenFOAM behaves.
//
// THE ORDER OF ONE updateCoeffs, as OpenFOAM runs it:
//   - the gravity lookup, once (lookupGravity_ -1 -> 0 or 1; -2 when the dictionary gives `g`, which is fatal if the run
//     registers g too, :180-200);
//   - the state roll once per time index (:206-213);
//   - coupled: a forces function object on THIS patch about the body's current centre of rotation (:215-224), then
//     ramp*(F + m g) and ramp*(M + m (momentArm ^ g)) (:240-247); uncoupled: gravity*mass and a zero moment, gravity the
//     registry's or zero (:166-184);
//   - the displacement transform(initialPoints) - initialPoints (:249-252).
// `value` is mandatory: fixedValuePointPatchField's dictionary constructor reads it before the condition's own body runs
// (valuePointPatchField.C:55), so the `!dict.found("value")` branch at :89-92 is never reached. MEASURED (OpenFOAM v2412,
// floatingObject with the entry removed, both conditions): "Required entry 'value' : missing for patch floatingObject".
//
// `rho rho` in a solver with no density field stops at the first updateCoeffs: "Could not find rho:rho in database"
// (forces.C:178; measured on wingMotion2D_pimpleFoam).
#include "cf_types.cuh"
#include "displacement_point_patch_fields_cpp.cuh"
#include "foam_dict.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "primitive_mesh.cuh"
#include "rigid_body_mesh_motion_cpp.cuh"
#include "sixdof_rigid_body_motion_cpp.cuh"
#include <memory>
#include <string>
#include <vector>

namespace brae {

class SixDoFRigidBodyDisplacementPointPatch : public DisplacementPointPatchCondition
{
public:
    // `coupled`: sixDoFRigidBodyDisplacement (the fluid load) or uncoupledSixDoFRigidBodyDisplacement (gravity alone).
    // localPoints are the patch's points on the start mesh (pointPatch::localPoints), the initial points unless the
    // dictionary carries its own. `registryG` is the g the solver registers on Time, or null when it registers none
    // (interFoam: meshObjects::gravity; pimpleFoam and rhoCentralFoam: none). `densityField` says whether the solver
    // has a `rho` field for `rho rho` to name.
    SixDoFRigidBodyDisplacementPointPatch(
        bool                       coupled,
        const FoamDict&            dict,
        const std::string&         who,
        scalar                     startTime,
        const std::string&         caseDir,
        const std::vector<vector>& localPoints,
        const vector*              registryG,
        bool                       densityField);

    std::string type() const override
    {
        return coupled_ ? "sixDoFRigidBodyDisplacement" : "uncoupledSixDoFRigidBodyDisplacement";
    }

    // the time-only form does not apply: the body needs the time index, the steps and the load
    std::vector<vector> updateCoeffs(
        scalar                     time,
        const std::vector<vector>& localPoints) const override;

    // write()'s entries after `type`, the value last
    std::vector<PointPatchEntry> entries() const override;

    bool coupled() const
    {
        return coupled_;
    }

    // the one updateCoeffs of a solve: the displacement of each of the patch's points. `patchIndex` is this patch's
    // index in `patches`; `load` the fluid's (null for the uncoupled condition, which reads none)
    std::vector<vector> updateBody(
        label                       timeIndex,
        scalar                      time,
        scalar                      deltaT,
        scalar                      deltaT0,
        const BodyLoad*             load,
        const PrimitiveMesh&        m,
        const FvGeometry&           g,
        const std::vector<FvPatch>& patches,
        label                       patchIndex);

    const sixDoF::Motion& motion() const
    {
        return *motion_;
    }
    // the force and moment the last update was handed
    const vector& lastForce() const
    {
        return lastForce_;
    }
    const vector& lastMoment() const
    {
        return lastMoment_;
    }

private:
    bool                            coupled_ = true;
    std::string                     who_;
    std::unique_ptr<sixDoF::Motion> motion_;
    std::vector<vector>             initialPoints_;
    std::string                     rhoName_ = "rho";
    scalar                          rhoInf_ = 1;
    // -2 the dictionary's g, 0 none registered, 1 the registry's (OpenFOAM's lookupGravity_ after the first update;
    // the lookup's outcome is fixed at construction here, the registry being the solver's)
    int                             lookupGravity_ = -1;
    vector                          g_{0, 0, 0};
    vector                          lastForce_{0, 0, 0};
    vector                          lastMoment_{0, 0, 0};
    label                           curTimeIndex_ = -1;
    bool                            haveTimeIndex_ = false;
};

}   // namespace brae
