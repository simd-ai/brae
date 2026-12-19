#pragma once
// pimpleFoam's solved mesh motions through the shared ports of OpenFOAM's solvers, behind a translation unit of their own:
// the ports' volPointInterpolation and the driver's older one carry the same class name.
//   velocityComponentLaplacian  fvMotionSolver/fvMotionSolvers/componentVelocity/laplacian
//   velocityLaplacian           fvMotionSolver/fvMotionSolvers/velocity/laplacian
//   sixDoFRigidBodyMotion       sixDoFRigidBodyMotion/sixDoFRigidBodyMotionSolver (a body the fluid moves, the mesh blended)
//   displacementLaplacian       fvMotionSolver/fvMotionSolvers/displacement/laplacian, with its point conditions -- among
//                               them sixDoFRigidBodyDisplacement and uncoupledSixDoFRigidBodyDisplacement
// pimpleFoam registers neither g on Time nor a `rho` field (pimpleFoam.C, createFields.H), so a body takes the coefficients'
// own `g` (sixDoFRigidBodyMotionSolver.C:211-220) and needs `rho rhoInf` (forces.C:348-353: p is kinematic).
#include "cf_types.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "primitive_mesh.cuh"
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace brae {

// The fluid's load on a body's patches, from the device: forces.C's twelve sums a patch (pressure force, viscous force and
// their moments about CofR), the patches in the order given, with p scaled by rhoP and the stress by rhoV
using PimpleBodySums = std::function<std::vector<double>(
    const std::vector<label>& patches,
    const vector&             CofR,
    scalar                    pRef,
    scalar                    rhoP,
    scalar                    rhoV)>;

class PimpleVclMotion
{
public:
    // OpenFOAM's constructor: constant/dynamicMeshDict's velocityComponentLaplacianCoeffs (or its top level), the start
    // directory's pointMotionU<c> (MUST_READ) and cellMotionU<c> (READ_IF_PRESENT), fvSolution's entry for cellMotionU<c>
    // and fvSchemes' laplacian; then the mesh as it stands
    PimpleVclMotion(
        const std::string& caseDir,
        const std::string& startDir,
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& patches);
    ~PimpleVclMotion();

    // motionSolver::newPoints() at `time` (the step's new time) with `deltaT`, on the mesh before the move;
    // finalIteration selects cellMotionU<c>Final (cellDisplacementFinal), as on PIMPLE's last outer corrector.
    // `timeIndex` rolls a body's state once per time index; `sums` is the body's load (needsBodyLoad)
    std::vector<vector> newPoints(
        scalar time,
        scalar deltaT,
        bool finalIteration,
        long timeIndex,
        const PimpleBodySums& sums,
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& patches);

    // a body the fluid moves: sixDoFRigidBodyMotion outside `test`, or a sixDoFRigidBodyDisplacement point condition
    bool needsBodyLoad() const;
    // a displacement solver, whose mesh moves from points0 (sixDoFRigidBodyMotion, displacementLaplacian)
    bool displacementForm() const;

    // its AUTO_WRITE fields at a write time, as OpenFOAM writes them: cellMotionU<c> and pointMotionU<c> (or pointMotionU
    // and cellMotionU), pointDisplacement and cellDisplacement, uniform/sixDoFRigidBodyMotionState, in <out>
    void writeFields(
        const std::string& out,
        const std::string& timeName,
        int prec,
        const std::vector<FvPatch>& patches) const;

    // sixDoFRigidBodyMotion's motionScale, written into the start time at the solver's construction
    // (sixDoFRigidBodyMotionSolver.C:116-149); nothing for the other solvers
    void writeConstructionFields(
        const std::string& startOut,
        const std::string& timeName,
        int prec,
        const std::vector<FvPatch>& patches) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace brae
