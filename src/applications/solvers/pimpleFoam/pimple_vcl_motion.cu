#include "pimple_vcl_motion.cuh"
#include "displacement_laplacian_fv_motion_solver_cpp.cuh"
#include "foam_dict.cuh"
#include "gamg_solver_cpp.cuh"
#include "moving_mesh_write_cpp.cuh"
#include "rigid_body_mesh_motion_cpp.cuh"
#include "sixdof_rigid_body_displacement_point_patch_cpp.cuh"
#include "sixdof_rigid_body_motion_solver_cpp.cuh"
#include "velocity_component_laplacian_fv_motion_solver_cpp.cuh"
#include "velocity_laplacian_fv_motion_solver_cpp.cuh"
#include "velocity_motion_write_cpp.cuh"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace brae {

struct PimpleVclMotion::Impl
{
    std::unique_ptr<VelocityComponentLaplacianFvMotionSolver> solver;
    // ...or velocityLaplacian's, the vector form
    std::unique_ptr<VelocityLaplacianFvMotionSolver> vectorSolver;
    // ...or a displacement solver: a sixDoF body, or displacementLaplacian with its point conditions
    std::unique_ptr<SixDoFMeshMotion> sixDoF;
    std::unique_ptr<DisplacementLaplacianFvMotionSolver> displacement;
    // the displacement equation's GAMG hierarchy: pimpleFoam solves no other GAMG on the host (its pressure is the
    // device's AMG-PCG), so the hierarchy is this solver's alone
    GamgAgglomerationCache agglomeration;
    // the start time's pointDisplacement `dimensions` (MUST_READ, displacementMotionSolver.C:50-61)
    std::string dimensions = "[0 1 0 0 0 0 0]";
};

namespace {

const char* const WHO = "brae pimpleFoam motion: ";

// FoamFile with OpenFOAM's arch line, which foam_time_compare.py holds as part of the header
void foamHeader(
    std::ostream&      os,
    const char*        cls,
    const std::string& location,
    const std::string& object)
{
    os << "FoamFile\n{\n    version     2.0;\n    format      ascii;\n    arch        \"LSB;label=32;scalar=64\";\n"
       << "    class       " << cls << ";\n    location    \"" << location << "\";\n    object      " << object
       << ";\n}\n\n";
}

const char* const FOOTER = "\n\n// ************************************************************************* //\n";

// Field<vector>::writeEntry under an indent: `uniform (x y z)` when every entry is equal, else the list
void vectorEntry(
    std::ostream&              os,
    int                        indent,
    const std::string&         key,
    const std::vector<vector>& v)
{
    os << std::string(static_cast<std::size_t>(indent), ' ') << key
       << std::string(key.size() < 15 ? 16 - key.size() : 1, ' ');
    if (v.empty())
    {
        os << "List<vector> 0();\n";
        return;
    }
    bool same = true;
    for (const vector& x : v)
    {
        same = same && x.x == v.front().x && x.y == v.front().y && x.z == v.front().z;
    }
    if (same)
    {
        os << "uniform (" << v.front().x << ' ' << v.front().y << ' ' << v.front().z << ");\n";
        return;
    }
    os << "nonuniform List<vector> \n" << v.size() << "\n(\n";
    for (const vector& x : v)
    {
        os << '(' << x.x << ' ' << x.y << ' ' << x.z << ")\n";
    }
    os << ")\n;\n";
}

void wordEntry(
    std::ostream&      os,
    int                indent,
    const std::string& key,
    const std::string& word)
{
    os << std::string(static_cast<std::size_t>(indent), ' ') << key
       << std::string(key.size() < 15 ? 16 - key.size() : 1, ' ') << word << ";\n";
}

// a point condition's own entries (PointPatchEntry), in the order its write() gives them
void pointPatchEntries(
    std::ostream&                          os,
    const std::vector<PointPatchEntry>&    entries,
    const DisplacementPointPatchCondition* condition,
    int                                    prec)
{
    for (const PointPatchEntry& e : entries)
    {
        switch (e.kind)
        {
            case PointPatchEntry::Kind::scalarValue:
            {
                std::ostringstream v;
                v << std::setprecision(prec) << e.s;
                wordEntry(os, 8, e.keyword, v.str());
                break;
            }
            case PointPatchEntry::Kind::vectorValue:
            {
                std::ostringstream v;
                v << std::setprecision(prec) << '(' << e.v.x << ' ' << e.v.y << ' ' << e.v.z << ')';
                wordEntry(os, 8, e.keyword, v.str());
                break;
            }
            case PointPatchEntry::Kind::vectorList:
            {
                vectorEntry(os, 8, e.keyword, e.list);
                break;
            }
            case PointPatchEntry::Kind::quotedText:
            {
                wordEntry(os, 8, e.keyword, "\"" + e.text + "\"");
                break;
            }
            case PointPatchEntry::Kind::raw:
            {
                wordEntry(os, 8, e.keyword, e.text);
                break;
            }
            case PointPatchEntry::Kind::block:
            {
                os << "        " << e.keyword << "\n        {\n" << e.text << "        }\n";
                break;
            }
            case PointPatchEntry::Kind::motionText:
            {
                // sixDoFRigidBodyMotion::write at the run's precision, two levels in
                const auto* six = dynamic_cast<const SixDoFRigidBodyDisplacementPointPatch*>(condition);
                if (!six)
                {
                    throw std::runtime_error(std::string(WHO) + "a body's entries from a condition without a body");
                }
                os << six->motion().writeText(prec, 2);
                break;
            }
        }
    }
}

}   // namespace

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
    if (name == "sixDoFRigidBodyMotion" || name == "displacementLaplacian")
    {
        // the start's pointDisplacement `dimensions`, which a write echoes
        std::ifstream in(startDir + "/pointDisplacement");
        std::stringstream text;
        text << in.rdbuf();
        const std::string body = text.str();
        std::smatch dims;
        if (std::regex_search(body, dims, std::regex("dimensions\\s+(\\[[^\\]]*\\])")))
        {
            impl_->dimensions = dims[1];
        }
    }
    // pimpleFoam registers no g on Time and no `rho` field (createFields.H)
    if (name == "sixDoFRigidBodyMotion")
    {
        impl_->sixDoF = SixDoFMeshMotion::New(caseDir, startDir, /*solverHasG=*/false);
        // points0 is constant/polyMesh/points: the mesh's own on a start from it, read again where a restart's mesh
        // instance is a time directory (SixDoFMeshMotion::attach)
        impl_->sixDoF->attach(m, g, patches, m.points());
        return;
    }
    if (name == "displacementLaplacian")
    {
        impl_->displacement = DisplacementLaplacianFvMotionSolver::New(*dmd.optionalSubDict("displacementLaplacianCoeffs"),
                                                                       caseDir,
                                                                       startDir,
                                                                       /*gravityRegistered=*/false,
                                                                       /*densityField=*/false);
        impl_->displacement->attach(m, g, patches);
        return;
    }
    if (name != "velocityComponentLaplacian")
    {
        throw std::runtime_error(std::string(WHO) + "constant/dynamicMeshDict asks for `motionSolver " + name + "`, which "
                                 "this path does not run.");
    }
    impl_->solver = VelocityComponentLaplacianFvMotionSolver::New(*dmd.optionalSubDict("velocityComponentLaplacianCoeffs"),
                                                                  caseDir,
                                                                  startDir);
    impl_->solver->attach(m, g, patches);
}

PimpleVclMotion::~PimpleVclMotion() = default;

bool PimpleVclMotion::needsBodyLoad() const
{
    return (impl_->sixDoF && !impl_->sixDoF->testMode()) || (impl_->displacement && impl_->displacement->needsBodyLoad());
}

bool PimpleVclMotion::displacementForm() const
{
    return impl_->sixDoF || impl_->displacement;
}

std::vector<vector> PimpleVclMotion::newPoints(
    scalar time,
    scalar deltaT,
    bool finalIteration,
    long timeIndex,
    const PimpleBodySums& sums,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    if (impl_->vectorSolver)
    {
        return impl_->vectorSolver->newPoints(time, deltaT, finalIteration, m, g, patches);
    }
    if (impl_->sixDoF || impl_->displacement)
    {
        // forces::calcForcesMoments on the device, about the body's centre of rotation: p is kinematic, so the pressure
        // force takes rhoInf (forces.C:340-359) and so does the stress (forces::rho(patchi) with `rho rhoInf`)
        BodyLoad load;
        load.kinematicPressure = true;
        if (needsBodyLoad())
        {
            if (!sums)
            {
                throw std::logic_error(std::string(WHO) + "a body the fluid moves, handed no load");
            }
            load.deviceSums = [&](const std::vector<label>& bodyPatches,
                                  const vector&             CofR,
                                  scalar                    pRef,
                                  scalar                    rhoRefP,
                                  scalar                    rhoViscous) -> ForceResult
            {
                const std::vector<double> s = sums(bodyPatches, CofR, pRef, rhoRefP, rhoViscous);
                // forces.C addToPatchFields: the patches' sums added in the set's order
                ForceResult r;
                for (std::size_t q = 0; q < bodyPatches.size(); ++q)
                {
                    const double* o = s.data() + 12*q;
                    r.pressure = r.pressure + vector{o[0], o[1], o[2]};
                    r.viscous = r.viscous + vector{o[3], o[4], o[5]};
                    r.momentP = r.momentP + vector{o[6], o[7], o[8]};
                    r.momentV = r.momentV + vector{o[9], o[10], o[11]};
                }
                return r;
            };
        }
        if (impl_->sixDoF)
        {
            return impl_->sixDoF->newPoints(time, deltaT, static_cast<label>(timeIndex), m, g, patches, load);
        }
        return impl_->displacement->newPoints(time, deltaT, finalIteration, m, g, patches, impl_->agglomeration,
                                              static_cast<label>(timeIndex), &load);
    }
    return impl_->solver->newPoints(time, deltaT, finalIteration, m, g, patches);
}

void PimpleVclMotion::writeConstructionFields(
    const std::string& startOut,
    const std::string& timeName,
    int prec,
    const std::vector<FvPatch>& patches) const
{
    if (!impl_->sixDoF)
    {
        return;
    }
    // motionScale: a pointScalarField made with the default `calculated` patch type, which a constraint patch turns into
    // its own (pointPatchField::New), dimensionless, its internal field the cosine blend built on points0
    // (sixDoFRigidBodyMotionSolver.C:116-149)
    std::ofstream os(startOut + "/motionScale");
    os << std::setprecision(prec);
    foamHeader(os, "pointScalarField", timeName, "motionScale");
    os << "dimensions      [0 0 0 0 0 0 0];\n\n";
    movingMeshWrite::list(os, "internalField   ", impl_->sixDoF->scale());
    os << "\nboundaryField\n{\n";
    for (const FvPatch& p : patches)
    {
        const bool constraint = p.type == "empty" || p.type == "symmetryPlane" || p.type == "symmetry"
                                || p.type == "wedge";
        os << "    " << p.name << "\n    {\n";
        wordEntry(os, 8, "type", constraint ? p.type : std::string("calculated"));
        os << "    }\n";
    }
    os << "}\n" << FOOTER;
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
    if (impl_->sixDoF)
    {
        // pointDisplacement: transform(points0, scale) - points0 after constrainDisplacement
        // (sixDoFRigidBodyMotionSolver.C:286-294); its patches as their pointPatchFields write: fixedValue its stored
        // value, calculated and the constraint types their type alone (calculatedPointPatchField.H:50-59)
        const SixDoFMeshMotion& sb = *impl_->sixDoF;
        const auto& pcs = sb.pointConstraints().patchConstraints();
        if (pcs.size() != patches.size())
        {
            throw std::runtime_error(std::string(WHO) + "the point patches do not follow the mesh's patches");
        }
        {
            std::ofstream os(out + "/pointDisplacement");
            os << std::setprecision(prec);
            foamHeader(os, "pointVectorField", timeName, "pointDisplacement");
            os << "dimensions      " << impl_->dimensions << ";\n\n";
            vectorEntry(os, 0, "internalField", sb.pointDisplacement());
            os << "\nboundaryField\n{\n";
            using Kind = PointPatchConstraint::Kind;
            for (const PointPatchConstraint& c : pcs)
            {
                os << "    " << c.name << "\n    {\n";
                if (c.kind == Kind::fixedValue)
                {
                    wordEntry(os, 8, "type", "fixedValue");
                    vectorEntry(os, 8, "value", std::vector<vector>(c.meshPoints.size(), c.value));
                }
                else
                {
                    const char* t = c.kind == Kind::symmetryPlane ? "symmetryPlane"
                                  : c.kind == Kind::empty ? "empty" : "calculated";
                    wordEntry(os, 8, "type", t);
                }
                os << "    }\n";
            }
            os << "}\n" << FOOTER;
        }
        // uniform/sixDoFRigidBodyMotionState: writeObject writes motion_.state(), the step's solved state, into an
        // IOdictionary (sixDoFRigidBodyMotionSolver.C:298-320; sixDoFRigidBodyMotionStateIO.C:33-41)
        std::filesystem::create_directories(out + "/uniform");
        std::ofstream ob(out + "/uniform/sixDoFRigidBodyMotionState");
        foamHeader(ob, "dictionary", timeName + "/uniform", "sixDoFRigidBodyMotionState");
        ob << sb.stateText(prec);
        ob << "\n// ************************************************************************* //\n";
        return;
    }
    if (impl_->displacement)
    {
        // pointDisplacement (displacementMotionSolver.C:50-61), the total displacement from points0; its patches as
        // pointPatchFields write: fixedValue its value, zeroGradient and empty their type, a prescribed condition its
        // type, its own entries and the value (after them, or first where fixedValuePointPatchField::write comes
        // first). cellDisplacement (displacementLaplacianFvMotionSolver.C:71-84): a value-fixing point patch makes its
        // patch cellMotion with a value (cellMotionFvPatchField.C:126-131), the others keep their type.
        const DisplacementLaplacianFvMotionSolver& dm = *impl_->displacement;
        const auto& pps = dm.pointPatches();
        if (pps.size() != patches.size())
        {
            throw std::runtime_error(std::string(WHO) + "the point patches do not follow the mesh's patches");
        }
        using PT = DisplacementLaplacianFvMotionSolver::PointPatchType;
        {
            std::ofstream os(out + "/pointDisplacement");
            os << std::setprecision(prec);
            foamHeader(os, "pointVectorField", timeName, "pointDisplacement");
            os << "dimensions      " << impl_->dimensions << ";\n\n";
            vectorEntry(os, 0, "internalField", dm.pointDisplacement());
            os << "\nboundaryField\n{\n";
            for (std::size_t pi = 0; pi < pps.size(); ++pi)
            {
                const auto& pp = pps[pi];
                os << "    " << pp.name << "\n    {\n";
                if (pp.type == PT::fixedValue)
                {
                    wordEntry(os, 8, "type", "fixedValue");
                    vectorEntry(os, 8, "value", pp.value);
                }
                else if (pp.type == PT::zeroGradient || pp.type == PT::empty)
                {
                    wordEntry(os, 8, "type", pp.type == PT::empty ? "empty" : "zeroGradient");
                }
                else if (pp.type == PT::prescribed && pp.prescribed)
                {
                    const DisplacementPointPatchCondition* c = pp.prescribed.get();
                    wordEntry(os, 8, "type", c->type());
                    if (c->valueFirst())
                    {
                        vectorEntry(os, 8, "value", pp.value);
                    }
                    pointPatchEntries(os, c->entries(), c, prec);
                    if (!c->valueFirst())
                    {
                        vectorEntry(os, 8, "value", pp.value);
                    }
                }
                else
                {
                    // waveMaker and surfaceSlipDisplacement are interFoam's (their writers are its own)
                    throw std::runtime_error(std::string(WHO) + "pointDisplacement's patch `" + pp.name + "`: its "
                                             "condition's write is not ported for pimpleFoam (waveMaker and "
                                             "surfaceSlipDisplacement are written by interFoam alone). Refused at "
                                             "the write rather than written without its entries.");
                }
                os << "    }\n";
            }
            os << "}\n" << FOOTER;
        }
        std::ofstream oc(out + "/cellDisplacement");
        oc << std::setprecision(prec);
        foamHeader(oc, "volVectorField", timeName, "cellDisplacement");
        oc << "dimensions      [0 1 0 0 0 0 0];\n\n";
        vectorEntry(oc, 0, "internalField", dm.cellDisplacement());
        oc << "\nboundaryField\n{\n";
        const auto& cb = dm.cellDisplacementBoundary();
        for (std::size_t pi = 0; pi < pps.size(); ++pi)
        {
            const auto& pp = pps[pi];
            oc << "    " << pp.name << "\n    {\n";
            if (pp.fixesValue())
            {
                if (pi >= cb.size())
                {
                    throw std::runtime_error(std::string(WHO) + "cellDisplacement: no cellMotion value for `" + pp.name
                                             + "`");
                }
                wordEntry(oc, 8, "type", "cellMotion");
                vectorEntry(oc, 8, "value", cb[pi]);
            }
            else
            {
                wordEntry(oc, 8, "type", pp.type == PT::empty ? "empty" : "zeroGradient");
            }
            oc << "    }\n";
        }
        oc << "}\n" << FOOTER;
        return;
    }
    writeVelocityComponentMotion(out, timeName, prec, patches, *impl_->solver);
}

} // namespace brae
