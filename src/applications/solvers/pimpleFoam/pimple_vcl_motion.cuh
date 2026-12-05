#pragma once
// pimpleFoam's velocityComponentLaplacian motion through the shared port of OpenFOAM's solver
// (fvMotionSolver/fvMotionSolvers/componentVelocity/laplacian, VelocityComponentLaplacianFvMotionSolver), behind a
// translation unit of its own: the port's volPointInterpolation and the driver's older one carry the same class name.
#include "cf_types.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "primitive_mesh.cuh"
#include <memory>
#include <string>
#include <vector>

namespace brae {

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
    // finalIteration selects cellMotionU<c>Final, as on PIMPLE's last outer corrector
    std::vector<vector> newPoints(
        scalar time,
        scalar deltaT,
        bool finalIteration,
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& patches);

    // its AUTO_WRITE fields at a write time, as OpenFOAM writes them: cellMotionU<c> and pointMotionU<c> in <out>
    void writeFields(
        const std::string& out,
        const std::string& timeName,
        int prec,
        const std::vector<FvPatch>& patches) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace brae
