#include "sixdof_rigid_body_motion_solver_cpp.cuh"

#include "foam_dict.cuh"
#include "foam_token_reader.cuh"
#include "forces.cuh"
#include "mesh_edges_cpp.cuh"
#include "point_patch_dist_cpp.cuh"
#include "time_instances.cuh"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <regex>
#include <stdexcept>

namespace brae {

namespace {

const char* const WHO = "brae sixDoFRigidBodyMotion: ";

// IOobject::typeHeaderOk<IOdictionary>(true): the file there, plain or .gz, opening with a FoamFile header whose
// class is `dictionary` (IOobjectReadHeader.C:104-125, 218-232)
bool dictionaryHeaderOk(const std::string& path)
{
    if (!std::filesystem::exists(path) && !std::filesystem::exists(path + ".gz"))
    {
        return false;
    }
    const std::vector<char> raw = gzSlurp(path);
    const std::string text(raw.begin(), raw.end());
    static const std::regex header(R"(^\s*(?:/\*[\s\S]*?\*/\s*)?FoamFile\s*\{([^}]*)\})");
    std::smatch m;
    if (!std::regex_search(text, m, header))
    {
        return false;
    }
    static const std::regex classEntry(R"((?:^|[\s;])class\s+dictionary\s*;)");
    const std::string body = m[1].str();
    return std::regex_search(body, classEntry);
}

}   // namespace


SixDoFStepClock SixDoFStepClock::fromCase(
    const std::string& caseDir,
    const std::string& startDir)
{
    SixDoFStepClock c;
    const FoamDict controlDict = readDict(caseDir + "/system/controlDict");
    const std::vector<scalar> dt = controlDict.scalarListOr("deltaT", {});
    if (dt.size() == 1)
    {
        c.deltaTSave = dt[0];
    }
    // Time.C:291-300: the start time's own deltaT only under adjustTimeStep. Its deltaT0 (:302) is replaced by
    // deltaTSave_ at the first operator++, before any solve, so it is not kept here
    const std::string timePath = startDir + "/uniform/time";
    if (controlDict.switchOr("adjustTimeStep", false)
        && (std::filesystem::exists(timePath) || std::filesystem::exists(timePath + ".gz")))
    {
        const std::vector<scalar> rdt = readDict(timePath).scalarListOr("deltaT", {});
        if (rdt.size() == 1)
        {
            c.deltaTSave = rdt[0];
        }
    }
    c.deltaT0 = c.deltaTSave;
    return c;
}


void SixDoFStepClock::advance(
    label  index,
    scalar deltaT)
{
    if (started && index == timeIndex)
    {
        return;
    }
    deltaT0 = deltaTSave;
    deltaTSave = deltaT;
    timeIndex = index;
    started = true;
}


std::unique_ptr<SixDoFMeshMotion> SixDoFMeshMotion::New(
    const std::string& caseDir,
    const std::string& startDir,
    bool               solverHasG)
{
    std::unique_ptr<SixDoFMeshMotion> s(new SixDoFMeshMotion);
    const FoamDict dm = readDict(caseDir + "/constant/dynamicMeshDict");
    // motionSolver::coeffDict(): optionalSubDict(typeName + "Coeffs")
    const FoamDict& coeffs = *dm.optionalSubDict("sixDoFRigidBodyMotionCoeffs");

    // .C:62-85: the state from <startTime>/uniform/sixDoFRigidBodyMotionState when its header is a dictionary's,
    // otherwise from the coefficients; the coefficients themselves every time
    // the start time, as the motion's clock starts (Time::value at construction): the start directory's name, 0
    // for constant
    scalar startTime = 0;
    {
        const std::string base = std::filesystem::path(startDir).filename().string();
        if (base != "constant")
        {
            startTime = foamReadScalar(base);
        }
    }
    const std::string statePath = startDir + "/uniform/sixDoFRigidBodyMotionState";
    const bool stateFromFile = dictionaryHeaderOk(statePath);
    if (stateFromFile)
    {
        const FoamDict stateDict = readDict(statePath);
        s->motion_ = std::make_unique<sixDoF::Motion>(coeffs, stateDict, startTime, caseDir, WHO);
    }
    else
    {
        s->motion_ = std::make_unique<sixDoF::Motion>(coeffs, coeffs, startTime, caseDir, WHO);
    }

    // .C:86-90 and :110-114
    s->patchNames_ = coeffs.wordListOr("patches", {});
    if (!coeffs.found("patches") || s->patchNames_.empty())
    {
        throw std::runtime_error(std::string(WHO) + "sixDoFRigidBodyMotionCoeffs has no `patches`; OpenFOAM reads "
                                 "them with a mandatory lookup.");
    }
    for (const std::string& p : s->patchNames_)
    {
        if (p.find_first_of(".*+?[]|()^$\\\"") != std::string::npos)
        {
            throw std::runtime_error(std::string(WHO) + "the patch entry `" + p + "` is a regular expression; "
                                     "brae matches patches by their literal names.");
        }
    }
    {
        const std::vector<scalar> di = coeffs.scalarListOr("innerDistance", {});
        const std::vector<scalar> dO = coeffs.scalarListOr("outerDistance", {});
        if (di.size() != 1 || dO.size() != 1)
        {
            throw std::runtime_error(std::string(WHO) + "innerDistance and outerDistance are mandatory scalars.");
        }
        s->innerDistance_ = di[0];
        s->outerDistance_ = dO[0];
    }
    s->test_ = coeffs.switchOr("test", false);
    s->rhoName_ = coeffs.wordOr("rho", "rho");
    if (s->rhoName_ == "rhoInf")
    {
        const std::vector<scalar> r = coeffs.scalarListOr("rhoInf", {});
        if (r.size() != 1)
        {
            throw std::runtime_error(std::string(WHO) + "`rho rhoInf` needs `rhoInf`; OpenFOAM reads it with "
                                     "readEntry.");
        }
        s->rhoInf_ = r[0];
    }
    else if (s->rhoName_ != "rho")
    {
        throw std::runtime_error(std::string(WHO) + "`rho " + s->rhoName_ + "` names a density field brae does not "
                                 "carry beside the solver's own; `rho` and `rho rhoInf` are ported.");
    }
    const std::string cOfG = coeffs.wordOr("cOfGdisplacement", "none");
    if (cOfG != "none")
    {
        throw std::runtime_error(std::string(WHO) + "`cOfGdisplacement " + cOfG + "` is not ported: it adds the "
                                 "centre of rotation's movement to a registered field another model reads "
                                 "(sixDoFRigidBodyMotionSolver.C:265-283).");
    }

    // .C:211-220: the registry's g when the solver registers one, otherwise the coefficients' (readIfPresent),
    // otherwise zero
    if (solverHasG)
    {
        const std::string gPath = caseDir + "/constant/g";
        if (!std::filesystem::exists(gPath))
        {
            throw std::runtime_error(std::string(WHO) + "the solver registers g and the case has no constant/g.");
        }
        const std::vector<scalar> gv = readDict(gPath).scalarListOr("value", {});
        if (gv.size() != 3)
        {
            throw std::runtime_error(std::string(WHO) + "constant/g needs `value (gx gy gz);`.");
        }
        s->g_ = vector{gv[0], gv[1], gv[2]};
    }
    else if (coeffs.found("g"))
    {
        const std::vector<scalar> gv = coeffs.scalarListOr("g", {});
        if (gv.size() != 3)
        {
            throw std::runtime_error(std::string(WHO) + "`g` in the coefficients is not a vector.");
        }
        s->g_ = vector{gv[0], gv[1], gv[2]};
    }

    s->clock_ = SixDoFStepClock::fromCase(caseDir, startDir);

    // displacementMotionSolver.C:50-61 reads pointDisplacement MUST_READ: its point patch types are the
    // constraint that ends every solve
    s->pointDisplacementPath_ = startDir + "/pointDisplacement";
    if (!std::filesystem::exists(s->pointDisplacementPath_)
        && !std::filesystem::exists(s->pointDisplacementPath_ + ".gz"))
    {
        throw std::runtime_error(std::string(WHO) + "the start time has no pointDisplacement; OpenFOAM reads it "
                                 "MUST_READ (displacementMotionSolver.C:57).");
    }
    if (cpu::timePaths::meshInstancesForStartDir(caseDir, startDir).points != "constant")
    {
        s->points0Dir_ = caseDir + "/constant/polyMesh";
    }
    return s;
}


void SixDoFMeshMotion::attach(
    const PrimitiveMesh&        m,
    const FvGeometry&           g,
    const std::vector<FvPatch>& patches,
    const std::vector<vector>&  startPoints)
{
    points0_ = points0Dir_.empty() ? startPoints : PrimitiveMesh::readPointsAt(points0Dir_);
    if (points0_.size() != startPoints.size())
    {
        throw std::runtime_error(std::string(WHO) + points0Dir_ + "/points holds " + std::to_string(points0_.size())
                                 + " points for the start mesh's " + std::to_string(startPoints.size()) + ".");
    }
    bodyPatches_.clear();
    for (const std::string& want : patchNames_)
    {
        bool found = false;
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            if (patches[pi].name != want) continue;
            bodyPatches_.push_back(static_cast<label>(pi));
            found = true;
        }
        if (!found)
        {
            throw std::runtime_error(std::string(WHO) + "the body names `" + want + "`, which the mesh has no "
                                     "patch for.");
        }
    }
    // .C:116-149, ONCE, on points0 (pointPatchDist(pMesh, patchSet_, points0()), .C:121) -- not on the mesh as it
    // stands, which a restart of a moved mesh has moved: the same cosine blend rigidBodyMeshMotion builds
    const MeshEdges e = buildMeshEdges(m);
    const PointPatchDist pd = pointPatchDist(m, e, patches, bodyPatches_, points0_);
    scale_ = rigidBodyMeshMotionScale(pd.distance, innerDistance_, outerDistance_);
    pointDisplacement_.assign(points0_.size(), vector{0, 0, 0});
    // an empty patch (a 2-D mesh) is constrained by twoDPointCorrector, built from the geometry (pointConstraints.C:419-423)
    pointConstraints_ = PointConstraints::build(pointDisplacementPath_, m, patches, g.Sf(), &g);
    attached_ = true;
}


std::vector<vector> SixDoFMeshMotion::newPoints(
    scalar                      time,
    scalar                      deltaT,
    label                       timeIndex,
    const PrimitiveMesh&        m,
    const FvGeometry&           g,
    const std::vector<FvPatch>& patches,
    const BodyLoad&             load)
{
    if (!attached_)
    {
        throw std::runtime_error(std::string(WHO) + "newPoints() before attach().");
    }
    if (m.nPoints() != static_cast<label>(points0_.size()))
    {
        throw std::runtime_error(std::string(WHO) + "the number of points in the mesh has changed "
                                 "(sixDoFRigidBodyMotionSolver.C:193-200).");
    }

    // .C:202-209: the state roll, once per time index. Time's deltaT0 moves with the index (Time.C:1059-1060)
    clock_.advance(timeIndex, deltaT);
    bool firstIter = false;
    if (!haveTimeIndex_ || curTimeIndex_ != timeIndex)
    {
        motion_->setTime(time);
        motion_->newTime();
        curTimeIndex_ = timeIndex;
        haveTimeIndex_ = true;
        firstIter = true;
    }

    // .C:223 `ramp` is 1
    const scalar ramp = 1.0;
    const scalar mass = motion_->mass();
    if (test_)
    {
        // .C:225-233
        lastForce_ = ramp*(mass*g_);
        lastMoment_ = ramp*(mass*cross(motion_->momentArm(), g_));
    }
    else
    {
        if (!load.deviceSums && (!load.U || !load.p || !load.rho || !load.nuEff))
        {
            throw std::runtime_error(std::string(WHO) + "the mesh motion was asked to move without the fluid load.");
        }
        // .C:238-247: a forces function object about the body's current centre of rotation. `rho rhoInf` takes
        // the reference density in place of the field (forces::rho)
        std::vector<std::vector<scalar>> rhoInfB;
        const std::vector<std::vector<scalar>>* rhoB = load.rho;
        if (load.kinematicPressure && rhoName_ != "rhoInf")
        {
            throw std::runtime_error(std::string("brae sixDoF: ") + "Dynamic pressure is expected but kinematic is "
                                     "provided (forces.C:348-353): a kinematic p needs `rho rhoInf`.");
        }
        if (rhoName_ == "rhoInf" && !load.compressibleStress && !load.deviceSums)
        {
            rhoInfB.resize(load.rho->size());
            for (std::size_t pi = 0; pi < load.rho->size(); ++pi)
            {
                rhoInfB[pi].assign((*load.rho)[pi].size(), rhoInf_);
            }
            rhoB = &rhoInfB;
        }
        const scalar rhoRefP = load.kinematicPressure ? rhoInf_ : scalar(1);
        const ForceResult fr = load.deviceSums
            ? load.deviceSums(bodyPatches_,
                              motion_->centreOfRotation(),
                              scalar(0),
                              rhoRefP,
                              rhoName_ == "rhoInf" && !load.compressibleStress ? rhoInf_ : scalar(0))
            : bodyForces(*load.U, *load.p, *rhoB, *load.nuEff, m, g, patches, bodyPatches_,
                         motion_->centreOfRotation(), scalar(0), rhoRefP);
        // .C:251-262
        lastForce_ = ramp*(fr.total() + mass*g_);
        lastMoment_ = ramp*(fr.moment() + mass*cross(motion_->momentArm(), g_));
        // the trace below, split as forces' own log splits it (forces.C:512-514): pressure and viscous
        if (std::getenv("BRAE_TRACE_BODY_LOAD") != nullptr)
        {
            std::printf("  [sixDoF load] index %d pressure (%.17g %.17g %.17g) viscous (%.17g %.17g %.17g)\n",
                        static_cast<int>(timeIndex), static_cast<double>(fr.pressure.x),
                        static_cast<double>(fr.pressure.y), static_cast<double>(fr.pressure.z),
                        static_cast<double>(fr.viscous.x), static_cast<double>(fr.viscous.y),
                        static_cast<double>(fr.viscous.z));
        }
    }
    // Instrument: BRAE_TRACE_BODY_LOAD=1 prints the force and moment handed to every update (gravity included) and the
    // state before it, so a run can be held against OpenFOAM's at the first corrector that differs. One getenv per update.
    static const bool traceLoad = std::getenv("BRAE_TRACE_BODY_LOAD") != nullptr;
    if (traceLoad)
    {
        const vector& v = motion_->state().v;
        std::printf("  [sixDoF load] index %d t %.17g first %d F (%.17g %.17g %.17g) M (%.17g %.17g %.17g) "
                    "v0 (%.17g %.17g %.17g) deltaT0 %.17g\n",
                    static_cast<int>(timeIndex), static_cast<double>(time), firstIter ? 1 : 0,
                    static_cast<double>(lastForce_.x), static_cast<double>(lastForce_.y),
                    static_cast<double>(lastForce_.z), static_cast<double>(lastMoment_.x),
                    static_cast<double>(lastMoment_.y), static_cast<double>(lastMoment_.z),
                    static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z),
                    static_cast<double>(clock_.deltaT0));
    }
    // CONTROLS of tests/interfoam_sixdof_vs_openfoam.sh and its pimpleFoam and rhoCentralFoam siblings, each a run that
    // is deliberately wrong: BRAE_CONTROL_SIXDOF_FROZEN=1 never updates the body (it stays where it started, its mesh
    // with it), BRAE_CONTROL_SIXDOF_NO_MOMENT=1 hands it the force without the moment
    static const bool frozenBody = std::getenv("BRAE_CONTROL_SIXDOF_FROZEN") != nullptr;
    static const bool noMoment = std::getenv("BRAE_CONTROL_SIXDOF_NO_MOMENT") != nullptr;
    static bool saidControl = false;
    if ((frozenBody || noMoment) && !saidControl)
    {
        saidControl = true;
        std::printf("  *** CONTROL MODE: the sixDoF body %s. This run is deliberately wrong. ***\n",
                    frozenBody ? "is never updated" : "is handed no moment");
    }
    if (noMoment)
    {
        lastMoment_ = vector{0, 0, 0};
    }
    if (!frozenBody)
    {
        motion_->update(firstIter, lastForce_, lastMoment_, deltaT, clock_.deltaT0);
    }

    // .C:286-294: from points0, then constrained
    const std::vector<vector> moved = motion_->transform(points0_, scale_);
    for (std::size_t i = 0; i < points0_.size(); ++i)
    {
        pointDisplacement_[i] = moved[i] - points0_[i];
    }
    pointConstraints_.constrainDisplacement(pointDisplacement_, &m.points());

    // curPoints() = points0 + pointDisplacement (.C:166-186; every cell moves)
    std::vector<vector> curPoints(points0_.size());
    for (std::size_t i = 0; i < points0_.size(); ++i)
    {
        curPoints[i] = points0_[i] + pointDisplacement_[i];
    }
    return curPoints;
}

}   // namespace brae
