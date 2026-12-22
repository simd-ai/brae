#include "sixdof_rigid_body_displacement_point_patch_cpp.cuh"

#include "forces.cuh"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace brae {

SixDoFRigidBodyDisplacementPointPatch::SixDoFRigidBodyDisplacementPointPatch(
    bool                       coupled,
    const FoamDict&            dict,
    const std::string&         who,
    scalar                     startTime,
    const std::string&         caseDir,
    const std::vector<vector>& localPoints,
    const vector*              registryG,
    bool                       densityField)
    : coupled_(coupled),
      who_(who)
{
    // fixedValuePointPatchField's dictionary constructor reads `value` MUST_READ before the condition's body
    // (valuePointPatchField.C:55): OpenFOAM's own words, measured with the entry removed
    if (!dict.found("value"))
    {
        throw std::runtime_error(who_ + ": Required entry 'value' : missing (valuePointPatchField.C:55; OpenFOAM stops "
                                 "here, before the condition's own updateCoeffs at :89-92 can run).");
    }
    // motion_(dict, dict, db().time()): the coefficients and the state from the same dictionary
    motion_ = std::make_unique<sixDoF::Motion>(dict, dict, startTime, caseDir, who_);
    if (coupled_)
    {
        // :73-83
        rhoName_ = dict.wordOr("rho", "rho");
        if (rhoName_ == "rhoInf")
        {
            const std::vector<scalar> r = dict.scalarListOr("rhoInf", {});
            if (r.size() != 1)
            {
                throw std::runtime_error(who_ + ": `rho rhoInf` needs `rhoInf`; OpenFOAM reads it with readEntry.");
            }
            rhoInf_ = r[0];
        }
        else if (!densityField)
        {
            // forces::initialise at the first updateCoeffs (forces.C:178)
            throw std::runtime_error(who_ + ": `rho " + rhoName_ + "`: Could not find rho:" + rhoName_ + " in database "
                                     "(forces.C:178; the solver has no density field -- `rho rhoInf` names a constant "
                                     "one).");
        }
        else if (rhoName_ != "rho")
        {
            throw std::runtime_error(who_ + ": `rho " + rhoName_ + "` names a density field brae does not carry beside "
                                     "the solver's own `rho`.");
        }
        if (dict.found("g"))
        {
            const std::vector<scalar> gv = dict.scalarListOr("g", {});
            if (gv.size() != 3)
            {
                throw std::runtime_error(who_ + ": `g` is not a vector.");
            }
            g_ = vector{gv[0], gv[1], gv[2]};
            lookupGravity_ = -2;
        }
        // :180-200, at the first updateCoeffs in OpenFOAM and at the start here: the registry does not change
        if (registryG)
        {
            if (lookupGravity_ == -2)
            {
                throw std::runtime_error(who_ + ": Specifying the value of g in this boundary condition when g is "
                                         "available from the database is considered a fatal error to avoid the "
                                         "possibility of inconsistency (sixDoFRigidBodyDisplacementPointPatchVectorField"
                                         ".C:186-193).");
            }
            lookupGravity_ = 1;
            g_ = *registryG;
        }
        else if (lookupGravity_ != -2)
        {
            lookupGravity_ = 0;
        }
    }
    else if (registryG)
    {
        // uncoupled :166-176: the registry's gravity, or zero
        g_ = *registryG;
    }
    // :94-101
    if (dict.found("initialPoints"))
    {
        const std::vector<scalar> c = dict.scalarListOr("initialPoints", {});
        const std::vector<std::string>* t = dict.find("initialPoints");
        const bool uniform = t && !t->empty() && t->front() == "uniform";
        if (uniform && c.size() == 3)
        {
            initialPoints_.assign(localPoints.size(), vector{c[0], c[1], c[2]});
        }
        else if (!uniform && c.size() == 3*localPoints.size() + 1 && static_cast<std::size_t>(c[0]) == localPoints.size())
        {
            initialPoints_.resize(localPoints.size());
            for (std::size_t i = 0; i < localPoints.size(); ++i)
            {
                initialPoints_[i] = vector{c[1 + 3*i], c[2 + 3*i], c[3 + 3*i]};
            }
        }
        else
        {
            throw std::runtime_error(who_ + ": `initialPoints` is not a field of the patch's "
                                     + std::to_string(localPoints.size()) + " points.");
        }
    }
    else
    {
        initialPoints_ = localPoints;
    }
}


std::vector<vector> SixDoFRigidBodyDisplacementPointPatch::updateCoeffs(
    scalar,
    const std::vector<vector>&) const
{
    throw std::runtime_error(who_ + ": the body's update needs the time index, the steps and the load (updateBody).");
}


std::vector<vector> SixDoFRigidBodyDisplacementPointPatch::updateBody(
    label                       timeIndex,
    scalar                      time,
    scalar                      deltaT,
    scalar                      deltaT0,
    const BodyLoad*             load,
    const PrimitiveMesh&        m,
    const FvGeometry&           g,
    const std::vector<FvPatch>& patches,
    label                       patchIndex)
{
    // the state roll, once per time index (:206-213; uncoupled :157-163)
    bool firstIter = false;
    if (!haveTimeIndex_ || curTimeIndex_ != timeIndex)
    {
        motion_->setTime(time);
        motion_->newTime();
        curTimeIndex_ = timeIndex;
        haveTimeIndex_ = true;
        firstIter = true;
    }
    const scalar mass = motion_->mass();
    if (coupled_)
    {
        if (!load || (!load->deviceSums && (!load->U || !load->p || !load->rho || !load->nuEff)))
        {
            throw std::runtime_error(who_ + ": the body was asked to move without the fluid load on its patch.");
        }
        // :215-224: forces on this patch alone, about the current centre of rotation; `rho rhoInf` takes the reference
        // density where the field would stand (forces::rho)
        std::vector<std::vector<scalar>> rhoInfB;
        const std::vector<std::vector<scalar>>* rhoB = load->rho;
        if (load->kinematicPressure && rhoName_ != "rhoInf")
        {
            throw std::runtime_error(who_ + ": Dynamic pressure is expected but kinematic is provided (forces.C:348-353): "
                                     "a kinematic p needs `rho rhoInf`.");
        }
        if (rhoName_ == "rhoInf" && !load->compressibleStress && !load->deviceSums)
        {
            rhoInfB.resize(load->rho->size());
            for (std::size_t pi = 0; pi < load->rho->size(); ++pi)
            {
                rhoInfB[pi].assign((*load->rho)[pi].size(), rhoInf_);
            }
            rhoB = &rhoInfB;
        }
        const scalar rhoRefP = load->kinematicPressure ? rhoInf_ : scalar(1);
        const ForceResult fr = load->deviceSums
            ? load->deviceSums({patchIndex},
                               motion_->centreOfRotation(),
                               scalar(0),
                               rhoRefP,
                               rhoName_ == "rhoInf" && !load->compressibleStress ? rhoInf_ : scalar(0))
            : bodyForces(*load->U, *load->p, *rhoB, *load->nuEff, m, g, patches, {patchIndex},
                         motion_->centreOfRotation(), scalar(0), rhoRefP);
        // :236-247, ramp 1
        const scalar ramp = 1.0;
        lastForce_ = ramp*(fr.total() + mass*g_);
        lastMoment_ = ramp*(fr.moment() + mass*cross(motion_->momentArm(), g_));
    }
    else
    {
        // :176-184: gravity*mass, and no moment
        lastForce_ = g_*mass;
        lastMoment_ = vector{0, 0, 0};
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
        motion_->update(firstIter, lastForce_, lastMoment_, deltaT, deltaT0);
    }

    // :249-252
    const std::vector<vector> moved = motion_->transform(initialPoints_);
    std::vector<vector> displacement(initialPoints_.size());
    for (std::size_t i = 0; i < initialPoints_.size(); ++i)
    {
        displacement[i] = moved[i] - initialPoints_[i];
    }
    return displacement;
}


std::vector<PointPatchEntry> SixDoFRigidBodyDisplacementPointPatch::entries() const
{
    // :256-279 (uncoupled :192-202): rho, rhoInf, g, the motion, initialPoints; the value follows
    std::vector<PointPatchEntry> e;
    if (coupled_)
    {
        e.push_back(textPointPatchEntry("rho", PointPatchEntry::Kind::raw, rhoName_));
        if (rhoName_ == "rhoInf")
        {
            e.push_back(displacementPointPatchDetail::scalarEntry("rhoInf", rhoInf_));
        }
        if (lookupGravity_ == 0 || lookupGravity_ == -2)
        {
            e.push_back(displacementPointPatchDetail::vectorEntry("g", g_));
        }
    }
    // the motion's own text at the writer's precision, two levels in (sixDoFRigidBodyMotionIO.C:54-114)
    e.push_back(makePointPatchEntry("", PointPatchEntry::Kind::motionText, 0, vector{0, 0, 0}, {}, ""));
    e.push_back(listPointPatchEntry("initialPoints", initialPoints_));
    return e;
}

}   // namespace brae
