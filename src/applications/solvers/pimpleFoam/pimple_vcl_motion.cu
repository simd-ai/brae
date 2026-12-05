#include "pimple_vcl_motion.cuh"
#include "foam_dict.cuh"
#include "moving_mesh_write_cpp.cuh"
#include "velocity_component_laplacian_fv_motion_solver_cpp.cuh"

namespace brae {

struct PimpleVclMotion::Impl
{
    std::unique_ptr<VelocityComponentLaplacianFvMotionSolver> solver;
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
    return impl_->solver->newPoints(time, deltaT, finalIteration, m, g, patches);
}

void PimpleVclMotion::writeFields(
    const std::string& out,
    const std::string& timeName,
    int prec,
    const std::vector<FvPatch>& patches) const
{
    writeVelocityComponentMotion(out, timeName, prec, patches, *impl_->solver);
}

} // namespace brae
