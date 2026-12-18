// OpenFOAM's sixDoFRigidBodyMotionSolver: one body driven by the fluid's force and moment on its patches, and the
// mesh that blends between moving with it and standing still.
//
// OF v2412: src/sixDoFRigidBodyMotion/sixDoFRigidBodyMotionSolver/sixDoFRigidBodyMotionSolver.C:55-150 (constructor),
//           :189-295 (solve), :298-320 (writeObject)
//
// The body is the gated library (sixdof_rigid_body_motion_cpp.cuh); the point-patch distance, the cosine scale, the
// point constraints and the fluid force are the pieces rigidBodyMeshMotion already uses (point_patch_dist_cpp.cuh,
// point_constraints_cpp.cuh, forces.cuh). What is new here is the assembly, in OpenFOAM's order:
//   - the state comes from <startTime>/uniform/sixDoFRigidBodyMotionState when that file is there with a FoamFile
//     header of class dictionary, otherwise from the coefficients themselves (.C:62-85); the coefficients
//     (mass, inertia, constraints, restraints, solver) always come from the dictionary, so the parallel-axis term
//     is added once on a restart -- unlike the point patch, which reads its own written entries;
//   - the state roll (motion.newTime) is guarded by the time index, so the correctors of a moveMeshOuterCorrectors
//     step iterate from the same start-of-step state (.C:202-209);
//   - g is the case's constant/g when the run registers one, otherwise the coefficients' `g`, otherwise zero
//     (.C:211-220);
//   - the force and moment are taken about the body's CURRENT centre of rotation (`CofR`, .C:244), with the density
//     the coefficients name (`rho`, default rho; `rhoInf` reads the reference density, .C:110-114);
//   - the displacement is measured from points0 and then constrained (.C:286-294).
//
// The library's process-static first update (sixDoFRigidBodyMotion.C:286) holds here as it does in OpenFOAM: the
// first solve of a run is not relaxed, including the first after a restart.
//
// NOT PORTED, refused by name where the dictionary is read: `cOfGdisplacement` other than none (it writes the
// centre of rotation's movement into a registered field for another model), a `patches` entry that is a regular
// expression (matched literally here), and a body with no patch.
#pragma once

#include "cf_types.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "point_constraints_cpp.cuh"
#include "primitive_mesh.cuh"
#include "rigid_body_mesh_motion_cpp.cuh"
#include "sixdof_rigid_body_motion_cpp.cuh"
#include <memory>
#include <string>
#include <vector>

namespace brae {

// Time's deltaT0, which the symplectic solver reads: Time keeps deltaTSave_ (the last step's deltaT) and deltaT0_, starts
// both at controlDict's deltaT or the start time's uniform/time `deltaT` (Time.C:196-197, :295-298), and moves them at
// every new time index (Time.C:1059-1060). A body updated once or more per time index keeps its own copy.
struct SixDoFStepClock
{
    scalar deltaTSave = 0;
    scalar deltaT0 = 0;
    label  timeIndex = -1;
    bool   started = false;

    static SixDoFStepClock fromCase(
        const std::string& caseDir,
        const std::string& startDir);

    // at a solve of time index `index` whose step is deltaT: Time::operator++'s bookkeeping, once per index
    void advance(
        label  index,
        scalar deltaT);
};

class SixDoFMeshMotion
{
public:
    // From the case's dictionaries: constant/dynamicMeshDict's sixDoFRigidBodyMotionCoeffs (the dictionary itself
    // when it has none: motionSolver::coeffDict is optionalSubDict), constant/g when the solver registers gravity on
    // Time (`solverHasG`: interFoam's meshObjects::gravity, readGravitationalAcceleration.H; pimpleFoam and
    // rhoCentralFoam register none), and the start time's uniform/sixDoFRigidBodyMotionState and pointDisplacement.
    static std::unique_ptr<SixDoFMeshMotion> New(
        const std::string& caseDir,
        const std::string& startDir,
        bool               solverHasG);

    // the point-patch distance and the scale, ONCE, on points0 (.C:116-149). points0 is constant/polyMesh/points
    // (points0MotionSolver::points0IO, points0MotionSolver.C:42-76): `startPoints` (the mesh's) on a start from
    // the unmoved mesh, the file read again on a restart whose mesh instance is a time directory
    void attach(
        const PrimitiveMesh&        m,
        const FvGeometry&           g,
        const std::vector<FvPatch>& patches,
        const std::vector<vector>&  startPoints);

    // motionSolver::newPoints(): solve() at this instant, then curPoints() = points0 + pointDisplacement. Called
    // once per outer corrector under moveMeshOuterCorrectors. The previous time-step the symplectic solver reads is
    // Time's deltaT0, kept here from the time index: the last step's deltaT, and on a run's first step the deltaT
    // Time started with -- controlDict's, or the start time's uniform/time on a restart (Time.C:1059-1060,
    // TimeIO.C readDict/setTime)
    std::vector<vector> newPoints(
        scalar                      time,
        scalar                      deltaT,
        label                       timeIndex,
        const PrimitiveMesh&        m,
        const FvGeometry&           g,
        const std::vector<FvPatch>& patches,
        const BodyLoad&             load);

    const sixDoF::Motion& motion() const
    {
        return *motion_;
    }
    // `test yes`: the body moves under gravity alone and reads no load (.C:225-233)
    bool testMode() const
    {
        return test_;
    }
    const PointConstraints& pointConstraints() const
    {
        return pointConstraints_;
    }
    const std::vector<vector>& pointDisplacement() const
    {
        return pointDisplacement_;
    }
    const std::vector<scalar>& scale() const
    {
        return scale_;
    }
    // the force and moment the last update was handed (fluid plus gravity), for a trace
    const vector& lastForce() const
    {
        return lastForce_;
    }
    const vector& lastMoment() const
    {
        return lastMoment_;
    }
    // uniform/sixDoFRigidBodyMotionState's body (writeObject, .C:298-320), at `precision`
    std::string stateText(int precision) const
    {
        return motion_->writeStateText(precision);
    }

private:
    std::unique_ptr<sixDoF::Motion> motion_;
    std::vector<std::string>        patchNames_;
    std::vector<label>              bodyPatches_;
    scalar                          innerDistance_ = 0;
    scalar                          outerDistance_ = 0;
    bool                            test_ = false;
    std::string                     rhoName_ = "rho";
    scalar                          rhoInf_ = 1;
    vector                          g_{0, 0, 0};
    std::string                     pointDisplacementPath_;
    // constant/polyMesh when the start's points are a time directory's, empty when they are the mesh's own
    std::string                     points0Dir_;
    std::vector<scalar>             scale_;
    std::vector<vector>             points0_;
    std::vector<vector>             pointDisplacement_;
    PointConstraints                pointConstraints_;
    vector                          lastForce_{0, 0, 0};
    vector                          lastMoment_{0, 0, 0};
    SixDoFStepClock                 clock_;
    label                           curTimeIndex_ = -1;
    bool                            haveTimeIndex_ = false;
    bool                            attached_ = false;
};

}   // namespace brae
