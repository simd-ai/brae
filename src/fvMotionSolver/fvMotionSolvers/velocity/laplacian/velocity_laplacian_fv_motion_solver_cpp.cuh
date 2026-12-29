#pragma once
// OpenFOAM's velocityLaplacian motion solver: the point velocity from a Laplace equation for the cell-centre velocity, the
// points moved by deltaT times it. The vector form of velocityComponentLaplacian; the host reference.
//
// provenance:
//   openfoam: src/fvMotionSolver/fvMotionSolvers/velocity/laplacian/velocityLaplacianFvMotionSolver.C (constructor:
//                 cellMotionU READ_IF_PRESENT with the boundary types cellMotionBoundaryTypes gives, `interpolation`,
//                 `diffusivity`; curPoints; solve)
//             src/dynamicMesh/motionSolvers/velocity/velocityMotionSolver.C (the MUST_READ point field pointMotionU)
//             src/dynamicMesh/motionSolvers/motionSolver/motionSolver.C (newPoints = solve(); curPoints();
//                 twoDCorrectPoints)
//             src/finiteVolume/fvMatrices/fvMatrix/fvMatrixSolve.C (solveSegregated: one solve per component the mesh
//                 solves for, on the matrix all three share, named <field><component>)
//             src/fvMotionSolver/fvMotionSolvers/fvMotionSolver/fvMotionSolverTemplates.C (cellMotionBoundaryTypes)
//             src/fvMotionSolver/fvPatchFields/derived/cellMotion/cellMotionFvPatchField.C (the face average of the
//                 point field)
//             src/fvMotionSolver/motionDiffusivity/uniform, directional/directionalDiffusivity.C
//   tests:    tests/bc_rows/rows_point.py -- oscillatingVelocity and angularOscillatingVelocity on pimpleFoam and
//             rhoCentralFoam, against OpenFOAM v2412.
//
// ONE newPoints(), IN OpenFOAM's ORDER, on the mesh as it stands BEFORE the move:
//   1. movePoints(points): the interpolation's weights for the mesh as it stands;
//   2. the diffusivity: 1 (uniform), or n & cmptMultiply(D, n) on every face (directional);
//   3. pointMotionU's boundary updateCoeffs, patch by patch, at the step's time with its deltaT;
//   4. fvm::laplacian(1*diffusivity, cellMotionU) with the case's `laplacian(diffusivity,cellMotionU)`, solved per
//      component the mesh solves for with the fvSolution entry for cellMotionU (PCG, DIC);
//   5. curPoints: volPointInterpolation, the fixed point patches' values written back in patch order, points +
//      deltaT*pointMotionU, then twoDCorrectPoints.
//
// NOT PORTED, refused by name where the dictionaries are read: a diffusivity other than uniform and directional;
// `interpolation`; a cellZone or cellSet; a solver for cellMotionU other than PCG with DIC; a laplacian scheme other than
// Gauss linear uncorrected, limited 0 and orthogonal; coupled patches; point conditions other than fixedValue (uniform),
// oscillatingVelocity, angularOscillatingVelocity, timeVaryingUniformFixedValue, zeroFixedValue, zeroGradient and empty
// (slip, symmetry and wedge constrain a vector by its patch's normal, which is not ported here).
#include "cf_types.cuh"
#include "foam_dict.cuh"
#include "solver_norm.cuh"   // SolverNorm
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "fvc.cuh"   // SurfaceScalarField
#include "pcg.cuh"
#include "primitive_mesh.cuh"
#include "two_d_point_corrector_cpp.cuh"
#include "velocity_point_patch_fields_cpp.cuh"
#include "vol_point_interpolation_cpp.cuh"
#include <memory>
#include <string>
#include <vector>

namespace brae {

class VelocityLaplacianFvMotionSolver
{
public:
    // the constructor, from the dictionaries alone: `coeffs` is velocityLaplacianCoeffs (or the top level), the rest the
    // start time's pointMotionU (MUST_READ) and cellMotionU (READ_IF_PRESENT), fvSolution and fvSchemes
    static std::unique_ptr<VelocityLaplacianFvMotionSolver> New(
        const FoamDict& coeffs,
        const std::string& caseDir,
        const std::string& startDir);

    // the mesh as it stands: each point patch's points and condition, the cell field's patches, the 2-D corrector
    void attach(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& patches);

    // motionSolver::newPoints(): solve() at `time` with `deltaT`, then curPoints(). finalIteration selects the
    // cellMotionUFinal entry (fvMatrix::solverDict, as PIMPLE's last outer corrector sets it)
    std::vector<vector> newPoints(
        scalar time,
        scalar deltaT,
        bool finalIteration,
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& patches);

    // the last solve of each component, for the solver's log lines; `solved` false where the mesh does not solve it
    const SolverPerformance& lastSolve(int cmpt) const
    {
        return lastSolve_[cmpt];
    }
    bool solvedComponent(int cmpt) const
    {
        return solved_[cmpt];
    }

    enum class PointPatchType
    {
        fixedValue,
        prescribed,
        zeroGradient,
        empty
    };

    struct PointPatch
    {
        std::string name;
        std::string typeName;   // as written back
        PointPatchType type = PointPatchType::zeroGradient;
        std::vector<label> meshPoints;
        std::vector<vector> value;   // the fixing patches' values, point by point
        // a prescribed condition (shared: the solver's point patches are copied by value)
        std::shared_ptr<VelocityPointPatchCondition> condition;
        bool fixesValue() const
        {
            return type == PointPatchType::fixedValue || type == PointPatchType::prescribed;
        }
    };

    // the fields as the writer echoes them (AUTO_WRITE): pointMotionU and cellMotionU with their patches
    const std::vector<PointPatch>& pointPatches() const
    {
        return pointPatches_;
    }
    const std::vector<vector>& pointMotionU() const
    {
        return pointMotionU_;
    }
    const std::vector<vector>& cellMotionU() const
    {
        return cellMotionU_;
    }
    const std::vector<std::vector<vector>>& cellMotionUBoundary() const
    {
        return cellMotionUBoundary_;
    }
    const std::vector<std::string>& cellMotionUTypes() const
    {
        return cellMotionUTypes_;
    }

private:
    VelocityLaplacianFvMotionSolver() = default;

    void diffusivityCorrect(
        const FvGeometry& g,
        const std::vector<FvPatch>& patches);

    void solve(
        scalar time,
        scalar deltaT,
        bool finalIteration,
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& patches);

    std::vector<vector> curPoints(
        scalar deltaT,
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& patches);

    std::string caseDir_;
    std::string startDir_;
    scalar startTime_ = 0;
    bool directional_ = false;
    vector diffusivityVector_{1, 1, 1};

    struct PcgEntry
    {
        scalar tolerance = 0;
        scalar relTol = 0;
        int maxIter = 0;
        int minIter = 0;
        SolverNorm norm;   // its `norm`, refused at the solve that takes the entry
    };
    PcgEntry entry_;
    PcgEntry entryFinal_;
    // why a final-iteration solve cannot run, empty when it can: OpenFOAM looks the Final entry up only when it solves
    // on it
    std::string finalRefusal_;
    bool orthogonal_ = false;

    std::vector<PointPatch> pointPatches_;
    std::vector<vector> pointMotionU_;
    std::vector<vector> cellMotionU_;
    std::vector<std::vector<vector>> cellMotionUBoundary_;
    std::vector<std::string> cellMotionUTypes_;
    std::vector<std::vector<label>> pointCells_;
    SurfaceScalarField faceDiffusivity_;
    TwoDPointCorrector twoDCorrector_;
    VolPointInterpolation interpolation_;
    SolverPerformance lastSolve_[3];
    bool solved_[3] = {false, false, false};
    bool attached_ = false;
};

} // namespace brae
