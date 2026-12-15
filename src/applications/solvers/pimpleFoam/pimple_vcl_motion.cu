#include "pimple_vcl_motion.cuh"
#include "foam_dict.cuh"
#include "moving_mesh_write_cpp.cuh"
#include "velocity_component_laplacian_fv_motion_solver_cpp.cuh"
#include "velocity_laplacian_fv_motion_solver_cpp.cuh"
#include "velocity_motion_write_cpp.cuh"

namespace brae {

struct PimpleVclMotion::Impl
{
    std::unique_ptr<VelocityComponentLaplacianFvMotionSolver> solver;
    // ...or velocityLaplacian's, the vector form
    std::unique_ptr<VelocityLaplacianFvMotionSolver> vectorSolver;
};

PimpleVclMotion::PimpleVclMotion(
    const std::string& caseDir,
    const std::string& startDir,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
    : impl_(std::make_unique<Impl>())
{
    const FoamDict dmd = readDict(caseDir + "/constant/dynamicMeshDict");
    // motionSolver::New: getCompat<word>("motionSolver", {{"solver", -1666}})
    std::string name = dmd.wordOr("motionSolver", "");
    if (name.empty())
    {
        name = dmd.wordOr("solver", "");
    }
    if (name == "velocityLaplacian")
    {
        impl_->vectorSolver = VelocityLaplacianFvMotionSolver::New(*dmd.optionalSubDict("velocityLaplacianCoeffs"),
                                                                    caseDir,
                                                                    startDir);
        impl_->vectorSolver->attach(m, g, patches);
        return;
    }
    impl_->solver = VelocityComponentLaplacianFvMotionSolver::New(*dmd.optionalSubDict("velocityComponentLaplacianCoeffs"),
                                                                  caseDir,
                                                                  startDir);
    impl_->solver->attach(m, g, patches);
}

PimpleVclMotion::~PimpleVclMotion() = default;

std::vector<vector> PimpleVclMotion::newPoints(
    scalar time,
    scalar deltaT,
    bool finalIteration,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    if (impl_->vectorSolver)
    {
        return impl_->vectorSolver->newPoints(time, deltaT, finalIteration, m, g, patches);
    }
    return impl_->solver->newPoints(time, deltaT, finalIteration, m, g, patches);
}

void PimpleVclMotion::writeFields(
    const std::string& out,
    const std::string& timeName,
    int prec,
    const std::vector<FvPatch>& patches) const
{
    if (impl_->vectorSolver)
    {
        writeVelocityMotion(out, timeName, prec, patches, *impl_->vectorSolver);
        return;
    }
    writeVelocityComponentMotion(out, timeName, prec, patches, *impl_->solver);
}

} // namespace brae
