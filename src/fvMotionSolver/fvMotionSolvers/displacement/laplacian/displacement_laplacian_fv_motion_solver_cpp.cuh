#pragma once
// OpenFOAM's displacementLaplacian motion solver with the inverseDistance diffusivity: the point
// displacement a mesh takes from its point boundary conditions, by way of a Laplace equation for the
// displacement of the cell centres. The host reference.
//
// provenance:
//   openfoam: src/fvMotionSolver/fvMotionSolvers/displacement/laplacian/
//                 displacementLaplacianFvMotionSolver.C:45-120 (constructor), :199-282 (curPoints),
//                 :285-318 (solve)
//             src/dynamicMesh/motionSolvers/motionSolver/motionSolver.C:200-204 (newPoints)
//             src/dynamicMesh/motionSolvers/displacement/displacement/displacementMotionSolver.C
//             src/fvMotionSolver/fvMotionSolvers/fvMotionSolver/fvMotionSolverTemplates.C
//                 (cellMotionBoundaryTypes)
//             src/fvMotionSolver/fvPatchFields/derived/cellMotion/cellMotionFvPatchField.C (updateCoeffs)
//             src/fvMotionSolver/motionDiffusivity/inverseDistance/inverseDistanceDiffusivity.C:70-86
//             src/finiteVolume/fvMesh/wallDist/wallDist/wallDist.C, patchDistMethods/meshWave/
//                 meshWavePatchDistMethod.C:78-110 (y and its boundary values)
//             src/fvMotionSolver/motionInterpolation/motionInterpolation/motionInterpolation.C:104-129
//             src/finiteVolume/interpolation/volPointInterpolation/volPointInterpolate.C:346-368
//                 (interpolate), pointConstraintsTemplates.C:130-156 (constrain)
//             src/OpenFOAM/fields/pointPatchFields/basic/value/valuePointPatchField.C (updateCoeffs and
//                 evaluate both write the patch's values into the point field)
//             src/finiteVolume/fvMatrices/fvMatrix/fvMatrixSolve.C (solveSegregated)
//             src/finiteVolume/finiteVolume/laplacianSchemes/gaussLaplacianScheme/gaussLaplacianSchemes.C
//   tests:    tests/test_displacement_laplacian_vs_openfoam.cu and
//             tests/displacement_laplacian_vs_openfoam.sh (the motion solve against OpenFOAM's),
//             with tests/interfoam_moving_vs_openfoam.sh running it inside the solver.
//
// ONE newPoints(), IN OpenFOAM's ORDER, all of it on the mesh as it stands BEFORE the move:
//   1. the diffusivity: 1/interpolate(y), y the meshWave distance to the named patches. y's boundary
//      value is the wave's own on those patches and the next cell's on every other (zeroGradient);
//   2. the point boundary conditions' updateCoeffs, in patch order, each writing its values straight
//      into the point field -- so a point two patches share takes the later patch's value. surfaceSlipDisplacement
//      writes its projection there too, though it fixes no value;
//   3. the cell boundary conditions' updateCoeffs: on every patch whose point condition fixes a value,
//      cellMotion, the face average of THAT point field; surfaceSlipDisplacement's cell patch is a slip, which keeps
//      the value its last evaluate left;
//   4. laplacian(diffusivity, cellDisplacement) with the case's `Gauss linear corrected`, solved one
//      component at a time from the last step's solution, the empty direction skipped;
//   5. the cell displacement to the points: cells to interior points, boundary faces to patch points,
//      then the point boundary conditions evaluated again in patch order (surfaceSlipDisplacement, updated in
//      step 2, is not updated again: pointPatchField.C:300-310);
//   6. points0 + pointDisplacement, then the 2-D correction.
//
// NOT PORTED, refused by name where the dictionaries are read: every diffusivity but inverseDistance;
// `interpolation`, `frozenPointsZone`, a cellZone or cellSet, a pointLocation field; point conditions other
// than fixedValue, zeroGradient, empty, waveMaker, the prescribed ones (displacement_point_patch_fields_cpp.cuh),
// uniformInterpolatedDisplacement, surfaceDisplacement (surface_displacement_cpp.cuh) and surfaceSlipDisplacement
// (surface_slip_displacement_cpp.cuh); a solver for
// cellDisplacement other than GAMG; and any scheme on the equation's path other than Gauss linear corrected,
// Gauss linear and linear.
#include "solver_norm.cuh"   // SolverNorm
#include "cf_types.cuh"
#include "foam_dict.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "fvc.cuh"
#include "patch_wave_cpp.cuh"
#include "gamg_solver_cpp.cuh"
#include "primitive_mesh.cuh"
#include "two_d_point_corrector_cpp.cuh"
#include "vol_point_interpolation_cpp.cuh"
#include "displacement_point_patch_fields_cpp.cuh"
#include "sixdof_rigid_body_displacement_point_patch_cpp.cuh"
#include "sixdof_rigid_body_motion_solver_cpp.cuh"
#include "surface_displacement_cpp.cuh"
#include "surface_slip_displacement_cpp.cuh"
#include "wave_maker_point_patch_vector_field_cpp.cuh"
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace brae {

// THE EQUATION'S INTERIOR ELSEWHERE. When the solver holds one of these it hands it the patches, the face
// diffusivity on the internal faces, cellDisplacement and its boundary values patch by patch (an empty patch's
// entry is left empty: fvc::gaussGrad never reads it), and takes back fvm::laplacian's upper (= lower) and its
// diag before the patches' diagonal, and laplacianNonOrthSource's per-cell sum, which it subtracts from the
// source itself. The patches' coefficients stay here (fvm::laplacianBoundaryCoeffs). The device loop's is
// deviceDisplacementAssembly (device_displacement_laplacian_assembly.cuh), the host assembly to the bit.
using DisplacementAssemblyRunner = std::function<void(
    const std::vector<FvPatch>&,
    const std::vector<scalar>&,
    const std::vector<vector>&,
    const std::vector<std::vector<vector>>&,
    std::vector<scalar>&,
    std::vector<scalar>&,
    std::vector<vector>&)>;

// what one solve of the displacement equation did, per component x, y, z. A component the mesh does not
// solve -- the empty direction of a 2-D mesh -- is not solved.
struct DisplacementSolveRecord
{
    bool solved[3] = {false, false, false};
    SolverPerformance perf[3];
};

class DisplacementLaplacianFvMotionSolver
{
public:
    // the constructor, from the dictionaries alone: `coeffs` is displacementLaplacianCoeffs, and the
    // rest is the start time's pointDisplacement, fvSolution, fvSchemes and constant/g. What the SOLVER registers, which
    // a sixDoF body's point condition looks up: `gravityRegistered`, g on Time (interFoam's meshObjects::gravity), and
    // `densityField`, a `rho` field for `rho rho` to name (interFoam and rhoCentralFoam; pimpleFoam has none)
    static std::unique_ptr<DisplacementLaplacianFvMotionSolver> New(
        const FoamDict& coeffs,
        const std::string& caseDir,
        const std::string& startDir,
        bool gravityRegistered,
        bool densityField);

    // the mesh as it stands: points0, each point patch's points, the 2-D corrector
    // the wall-distance wave of the inverseDistance diffusivity run elsewhere (PatchWaveRunner): the device loop
    // hands in its GPU wave. Empty runs the host wave.
    void setPatchWaveRunner(PatchWaveRunner runner)
    {
        waveRunner_ = std::move(runner);
    }
    // the equation's interior assembled elsewhere (DisplacementAssemblyRunner): the device loop hands in its
    // GPU assembly. Empty assembles on the host.
    void setAssemblyRunner(DisplacementAssemblyRunner runner)
    {
        assemblyRunner_ = std::move(runner);
    }
    void attach(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& patches);

    // motionSolver::newPoints(): solve() at `time`, then curPoints(). deltaT is the step's (Time::deltaTValue,
    // which surfaceDisplacement's velocity limit reads). finalIteration selects the cellDisplacementFinal entry,
    // as fvMatrix::solverDict() does under PIMPLE's last iteration.
    // `timeIndex` and `load` reach a sixDoF body's point condition: its state rolls once per time index, and the
    // coupled one integrates the fluid's force on its patch (null where no condition needs it)
    std::vector<vector> newPoints(
        scalar time,
        scalar deltaT,
        bool finalIteration,
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& patches,
        GamgAgglomerationCache& agglomeration,
        label timeIndex,
        const BodyLoad* load);

    // a sixDoFRigidBodyDisplacement patch: the solve needs the fluid's load
    bool needsBodyLoad() const;

    const std::vector<vector>& pointDisplacement() const
    {
        return pointDisplacement_;
    }
    const std::vector<vector>& cellDisplacement() const
    {
        return cellDisplacement_;
    }
    // per patch, per face; empty patches carry nothing
    const std::vector<std::vector<vector>>& cellDisplacementBoundary() const
    {
        return cellDisplacementBoundary_;
    }
    // the wall distance the last solve's diffusivity came from
    // `diffusivity inverseDistance (<patches>)`: the names, groups or patterns it lists
    const std::vector<std::string>& diffusivityPatches() const
    {
        return diffusivityPatches_;
    }
    const std::vector<scalar>& y() const
    {
        return y_;
    }
    const DisplacementSolveRecord& lastSolve() const
    {
        return lastSolve_;
    }

public:
    DisplacementLaplacianFvMotionSolver() = default;

    enum class PointPatchType
    {
        fixedValue,
        zeroGradient,
        empty,
        waveMaker,
        // a fixedValue-derived condition computed from the time and the patch's points
        // (displacement_point_patch_fields_cpp.cuh): oscillatingDisplacement, angularOscillatingDisplacement,
        // waveDisplacement, timeVaryingUniformFixedValue, zeroFixedValue, solidBodyMotionDisplacement; and
        // uniformInterpolatedDisplacement and surfaceDisplacement, which read more of the motion's state
        prescribed,
        // surfaceSlipDisplacement: a pointPatchField that writes its projection into the point field and fixes no
        // value, so its cell patch is not cellMotion but a slip (cellMotionBoundaryTypes)
        surfaceSlip
    };

    struct PointPatch
    {
        std::string name;
        PointPatchType type = PointPatchType::zeroGradient;
        // meshPoints(), and the fixed values per point where the type fixes them
        std::vector<label> meshPoints;
        std::vector<vector> value;
        std::unique_ptr<WaveMakerPointPatchVectorField> waveMaker;
        std::unique_ptr<DisplacementPointPatchCondition> prescribed;
        std::unique_ptr<SurfaceSlipDisplacementPointPatchVectorField> surfaceSlip;
        // the dictionary entry, kept until attach() has the patch's points
        const FoamDict* dict = nullptr;
        // cellMotionBoundaryTypes: fixedValue and what derives from it give the cell field cellMotion
        bool fixesValue() const
        {
            return type == PointPatchType::fixedValue || type == PointPatchType::waveMaker
                || type == PointPatchType::prescribed;
        }
    };
    // the point patches, in the mesh's patch order: what the writer echoes into pointDisplacement and
    // which cellDisplacement patches are cellMotion
    const std::vector<PointPatch>& pointPatches() const
    {
        return pointPatches_;
    }

private:

    void diffusivityCorrect(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& patches);
    // fvm::laplacian(diffusivity, cellDisplacement) under Gauss linear corrected, whole, on the host: the
    // matrix, and the non-orthogonal correction taken off its source
    FvMatrix<vector> assembleOnHost(
        const GeometricField<vector>& D,
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& patches) const;
    // throws, naming the first entry, unless `got` is `host` byte for byte
    void sameAssembly(
        const FvMatrix<vector>& got,
        const FvMatrix<vector>& host) const;
    void solve(
        scalar time,
        scalar deltaT,
        bool finalIteration,
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& patches,
        GamgAgglomerationCache& agglomeration);
    std::vector<vector> curPoints(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& patches);

    std::string caseDir_;
    // a restart's: cellDisplacement in the start directory, and constant/polyMesh where points0 is read from
    std::string cellDisplacementPath_;
    std::string points0Dir_;
    FoamDict pointDisplacementDict_;
    std::vector<std::string> diffusivityPatches_;
    GamgControls controls_;
    GamgControls controlsFinal_;
    SolverNorm norm_, normFinal_;   // the two entries' `norm`, refused at the solve that takes the entry
    vector g_{0, 0, 0};
    scalar startTime_ = 0;
    bool gravityRegistered_ = false;
    bool densityField_ = false;
    // a sixDoF body's: Time's deltaT0, and what the current newPoints hands its updateCoeffs
    SixDoFStepClock bodyClock_;
    label bodyTimeIndex_ = -1;
    const BodyLoad* bodyLoad_ = nullptr;

    std::vector<vector> points0_;
    std::vector<vector> pointDisplacement_;
    std::vector<PointPatch> pointPatches_;
    std::vector<vector> cellDisplacement_;
    std::vector<std::vector<vector>> cellDisplacementBoundary_;
    std::vector<std::vector<label>> pointCells_;
    // primitiveMesh::cells() for the diffusivity's wall-distance wave, built with the addressing in attach()
    std::vector<std::vector<label>> meshCells_;
    // ...and primitiveMesh::pointFaces() for its near-wall correction
    std::vector<std::vector<label>> meshPointFaces_;
    // the wave run elsewhere (patch_wave_cpp.cuh), when the driver hands one in: the device loop's GPU wave
    PatchWaveRunner waveRunner_;
    // ...and the equation's interior assembled elsewhere, likewise
    DisplacementAssemblyRunner assemblyRunner_;
    std::vector<label> diffusivityPatchIDs_;
    std::vector<scalar> y_;
    SurfaceScalarField faceDiffusivity_;
    TwoDPointCorrector twoDCorrector_;
    VolPointInterpolation interpolation_;
    DisplacementSolveRecord lastSolve_;
    bool attached_ = false;
};

} // namespace brae
