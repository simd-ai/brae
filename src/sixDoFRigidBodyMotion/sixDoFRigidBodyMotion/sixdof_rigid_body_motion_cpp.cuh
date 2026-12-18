#pragma once
// OpenFOAM's sixDoFRigidBodyMotion library: one rigid body's state (centre of rotation, orientation, velocity,
// acceleration, angular momentum, torque), its three integrators, its constraints and its restraints, and the
// transforms that carry the body's initial points to where the body is now. The host reference.
//
// provenance (src/sixDoFRigidBodyMotion/, OpenFOAM v2412):
//   sixDoFRigidBodyMotion/sixDoFRigidBodyMotion.C:35-71 (applyRestraints), :98-160 (constructor), :196-277
//       (addRestraints, addConstraints), :280-307 (updateAcceleration), :310-332 (updateConstraints), :335-355
//       (update), :358-367 (status), :370-426 (transform, with and without a scale)
//   sixDoFRigidBodyMotion/sixDoFRigidBodyMotionI.H:31-106 (rotationTensorX/Y/Z, rotate), :244-315 (centreOfMass,
//       momentArm, omega, velocity, transform)
//   sixDoFRigidBodyMotion/sixDoFRigidBodyMotionIO.C:54-114 (write)
//   sixDoFRigidBodyMotion/sixDoFRigidBodyMotionState.C:44-62, sixDoFRigidBodyMotionStateIO.C:33-52
//   sixDoFSolvers/symplectic/symplectic.C:64-97, sixDoFSolvers/Newmark/Newmark.C:46-118,
//       sixDoFSolvers/CrankNicolson/CrankNicolson.C:46-97, sixDoFSolvers/sixDoFSolver/sixDoFSolverNew.C:33-57
//   sixDoFRigidBodyMotion/constraints/{axis,line,orientation,plane,point}/*.C
//   sixDoFRigidBodyMotion/restraints/{linearAxialAngularSpring,linearSpring,sphericalAngularSpring,
//       tabulatedAxialAngularSpring,linearDamper,sphericalAngularDamper,linearSpringDamper,softWall}/*.C
//   brae:
//     reference: this header
//     tests:     tests/sixdof_motion_vs_openfoam.sh, against tools/dumpSixDoFMotion (OpenFOAM's own library driven
//                by a prescribed force and moment history)
//
// THE ARITHMETIC IS OPENFOAM'S, TERM BY TERM. Every product is written in the order OpenFOAM's expression evaluates
// it -- `aDamp()*0.5*deltaT0*a0()` is ((aDamp*0.5)*deltaT0)*a0, `Q() & initialQ_.T() & p` is (Q & Q0^T) & p -- because
// the integrators carry the rounding of every step into the next one.
//
// SIX THINGS THAT ARE NOT WHAT THEY LOOK LIKE, each ported as OpenFOAM has it:
//
//   THE FIRST RELAXATION IS SKIPPED ONCE PER PROCESS, not once per body: updateAcceleration's `static bool first`
//   (sixDoFRigidBodyMotion.C:286) is a function-static, so the first update of the FIRST body in the run is not
//   relaxed and every later one is -- including the first update after a restart, which is unrelaxed in the restarted
//   run and relaxed in a straight one. Measured with OpenFOAM's own library (tests/sixdof_motion_vs_openfoam.sh, arm
//   B, accelerationRelaxation 0.7): the motion solver's restart half way leaves the straight run by 3.4e-03 of the
//   largest state value over the remaining 20 steps; with no relaxation (arm A) by exactly 0.
//
//   A DAMPER'S MOMENT ARM IS THE ORIGIN. linearDamper and sphericalAngularDamper never set restraintPosition, which
//   applyRestraints initialises to Zero (.C:52), so the force is applied at (0 0 0) and adds (0 - centreOfRotation)
//   ^ force to the torque. softWall adds restraintPosition ^ force as its own moment AND the arm term on top.
//
//   THE WRITTEN momentOfInertia IS THE CORRECTED ONE. A centre of rotation away from the centre of mass adds the
//   parallel-axis term in the constructor (.C:143-156) and write() emits the sum (IO.C:61); the point patch reads
//   its own written entries on a restart, so the term is added a second time there. The motion solver reads its
//   coefficients from the dictionary every time and does not. Measured on wingMotion2D's own coefficients (arm A):
//   the point patch's restart half way leaves the straight run by 0.17 of the largest state value.
//
//   THE POINT PATCH CANNOT ALWAYS RESTART FROM WHAT IT WROTE. linearSpringDamper::write (linearSpringDamper.C:176-188)
//   leaves out the anchor, which read() requires; and a reference orientation written at 6 digits misses sqrt(3) by
//   more than ROOTSMALL (measured 6.1e-07 > 3e-08), which every restraint carrying one refuses
//   (sphericalAngularSpring.C:130-135). OpenFOAM stops on both; so does brae, naming the entry.
//
//   A plane CONSTRAINT'S NORMAL IS NOT NORMALISED (sixDoFRigidBodyMotionPlaneConstraint.C:99-115), and
//   pointConstraint::constraintTransformation returns I - sqr(n): a normal (0 0 2) gives diag(1, 1, -3), which
//   multiplies the normal velocity by -3 at every update.
//
//   A LIMIT ON THE axis CONSTRAINT EXISTS ONLY WITH thetaUnits. maxClockwiseTheta and maxCounterclockwiseTheta are
//   read inside `if (found("thetaUnits"))` (sixDoFRigidBodyMotionAxisConstraint.C:256-309); without it they are
//   ignored and the axis is a plain axis.
//
// NOT CARRIED, refused by name where the dictionary is read: a Function1 for the axis limits or for linearSpringDamper's
// anchor other than a constant or an inline table (brae's Function1 and VectorFunction1 carry those), an
// interpolationTable whose readerType is not openFoam (interpolation_table_cpp.cuh). The library itself is complete:
// every solver, constraint and restraint OpenFOAM v2412 builds (Make/files) is here.
#include "cf_types.cuh"
#include "foam_dict.cuh"
#include "function1.cuh"
#include "interpolation_table_cpp.cuh"
#include "point_constraint_cpp.cuh"
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace brae {

class VectorFunction1;

namespace sixDoF {

// DiagTensor<scalar>: the body-frame moment of inertia
struct DiagTensor
{
    scalar xx = 0;
    scalar yy = 0;
    scalar zz = 0;
};

// sixDoFRigidBodyMotionState (sixDoFRigidBodyMotionState.H:63-91)
struct MotionState
{
    vector centreOfRotation{0, 0, 0};
    tensor Q{1, 0, 0, 0, 1, 0, 0, 0, 1};
    vector v{0, 0, 0};
    vector a{0, 0, 0};
    vector pi{0, 0, 0};
    vector tau{0, 0, 0};
};

// sixDoFRigidBodyMotionState(const dictionary&) (State.C:44-62): every entry optional; centreOfRotation falls back to
// centreOfMass, then to zero
MotionState readMotionState(
    const FoamDict&    dict,
    const std::string& who);

class Motion;

enum class ConstraintType
{
    axis,
    line,
    orientation,
    plane,
    point
};

// One sixDoFRigidBodyMotionConstraint, its type's members side by side
struct Constraint
{
    std::string    name;
    ConstraintType type = ConstraintType::orientation;
    // axis: the unit axis; the limits exist only when the dictionary gave thetaUnits (axis.C:256-309)
    vector         axis{0, 0, 0};
    bool           limited = false;
    bool           degrees = false;
    Function1      maxCWTheta;
    Function1      maxCCWTheta;
    // the limits' entries as the dictionary gave them, for write (Function1::writeData)
    std::vector<std::string> maxCWThetaTokens;
    std::vector<std::string> maxCCWThetaTokens;
    tensor         refQ{1, 0, 0, 0, 1, 0, 0, 0, 1};
    // line, plane, point: the centre of rotation they impose, default the initial centre of mass
    vector         centreOfRotation{0, 0, 0};
    // line: the unit direction; plane: the normal AS READ (plane.C:112 does not normalise it)
    vector         direction{0, 0, 0};
    vector         normal{0, 0, 0};

    // setCentreOfRotation (constraint .H:146-147 base, line/plane/point override)
    void setCentreOfRotation(vector& CofR) const;
    void constrainTranslation(PointConstraint& pc) const;
    void constrainRotation(
        PointConstraint& pc,
        const Motion&    motion) const;
};

enum class RestraintType
{
    linearAxialAngularSpring,
    linearSpring,
    sphericalAngularSpring,
    tabulatedAxialAngularSpring,
    linearDamper,
    sphericalAngularDamper,
    linearSpringDamper,
    softWall
};

// One sixDoFRigidBodyMotionRestraint, its type's members side by side
struct Restraint
{
    std::string   name;
    RestraintType type = RestraintType::linearDamper;
    tensor        refQ{1, 0, 0, 0, 1, 0, 0, 0, 1};
    vector        axis{0, 0, 0};
    scalar        stiffness = 0;
    scalar        damping = 0;
    vector        anchor{0, 0, 0};
    vector        refAttachmentPt{0, 0, 0};
    scalar        restLength = 0;
    scalar        coeff = 0;
    // tabulatedAxialAngularSpring: the moment against the angle, and the table's dictionary for write
    std::shared_ptr<InterpolationTable<scalar>> moment;
    bool          convertToDegrees = false;
    FoamDict      momentDict;
    // linearSpringDamper: the anchor is a Function1<vector> of time, built at the first restrain()
    // (linearSpringDamper.C:82-93); the force is relaxed against the previous call's (mutable, .H:87)
    std::shared_ptr<VectorFunction1> anchorFunction;
    scalar        psi = 0;
    scalar        wn = 0;
    scalar        numberOfChains = 0;
    scalar        frelax = 0;
    mutable vector oldRestraintForce{0, 0, 0};
    // softWall
    vector        wallNormal{0, 0, 0};
    scalar        C = 0;

    // restrain(motion, position, force, moment): position, force and moment are in/out as OpenFOAM's are -- a
    // restraint that does not set one leaves what the caller put there
    void restrain(
        const Motion& motion,
        vector&       restraintPosition,
        vector&       restraintForce,
        vector&       restraintMoment) const;
};

enum class SolverType
{
    symplectic,
    Newmark,
    CrankNicolson
};

// sixDoFSolver::New(dict.subDict("solver"), body) (sixDoFSolverNew.C:33-57) and the three constructors
struct Solver
{
    SolverType type = SolverType::symplectic;
    // Newmark.C:53-61: beta = max(0.25*sqr(gamma + 0.5), the entry) -- the entry is a floor
    scalar     gamma = 0.5;
    scalar     beta = 0.25;
    // CrankNicolson.C:53-54
    scalar     aoc = 0.5;
    scalar     voc = 0.5;
    // sixDoFSolver::write is `os << dict_` (sixDoFSolver.C:53-56): the dictionary as given
    FoamDict   dict;
};

// OpenFOAM's Ostream entry formatting, for write(): the keyword padded to column 16 (Ostream.C:67-93), a scalar at
// the stream's precision, a vector, tensor or diagTensor as `(a b c)`
std::string formatScalar(
    scalar s,
    int    precision);
std::string formatVector(
    const vector& v,
    int           precision);
std::string formatTensor(
    const tensor& t,
    int           precision);

class Motion
{
public:
    // sixDoFRigidBodyMotion(dict, stateDict, time) (sixDoFRigidBodyMotion.C:98-160). `time` is the time value the
    // constraints and restraints read through motion().time() (the axis limits, linearSpringDamper's anchor); the
    // caller sets it with setTime before every update. caseDir resolves the tabulated spring's file.
    Motion(
        const FoamDict&    dict,
        const FoamDict&    stateDict,
        scalar             time,
        const std::string& caseDir,
        const std::string& who);

    // motion().time().timeOutputValue()
    void setTime(scalar t)
    {
        time_ = t;
    }
    scalar time() const
    {
        return time_;
    }

    // newTime (I.H:284-287): store the state at the start of the time-step
    void newTime()
    {
        motionState0_ = motionState_;
    }

    // update (sixDoFRigidBodyMotion.C:335-355): the solver, then the status block when report is on
    void update(
        bool          firstIter,
        const vector& fGlobal,
        const vector& tauGlobal,
        scalar        deltaT,
        scalar        deltaT0);

    scalar mass() const
    {
        return mass_;
    }
    const DiagTensor& momentOfInertia() const
    {
        return momentOfInertia_;
    }
    const MotionState& state() const
    {
        return motionState_;
    }
    const MotionState& state0() const
    {
        return motionState0_;
    }
    const vector& centreOfRotation() const
    {
        return motionState_.centreOfRotation;
    }
    const vector& initialCentreOfMass() const
    {
        return initialCentreOfMass_;
    }
    const vector& initialCentreOfRotation() const
    {
        return initialCentreOfRotation_;
    }
    const tensor& initialQ() const
    {
        return initialQ_;
    }
    const tensor& orientation() const
    {
        return motionState_.Q;
    }
    const vector& v() const
    {
        return motionState_.v;
    }
    bool report() const
    {
        return report_;
    }
    bool updateConstraintsFlag() const
    {
        return updateConstraints_;
    }
    const tensor& tConstraints() const
    {
        return tConstraints_;
    }
    const tensor& rConstraints() const
    {
        return rConstraints_;
    }
    const std::vector<Constraint>& constraints() const
    {
        return constraints_;
    }
    const std::vector<Restraint>& restraints() const
    {
        return restraints_;
    }
    const Solver& solver() const
    {
        return solver_;
    }

    // I.H:244-253: transform(initialCentreOfMass), and its arm from the centre of rotation
    vector centreOfMass() const;
    vector momentArm() const;
    // I.H:263-266: Q & (inv(momentOfInertia) & pi)
    vector omega() const;
    // I.H:296-302: (omega ^ (pt - centreOfRotation)) + v
    vector velocity(const vector& pt) const;
    // I.H:305-315 and .C:370-380: centreOfRotation + ((Q & initialQ^T) & (p - initialCentreOfRotation))
    vector transform(const vector& initialPoint) const;
    std::vector<vector> transform(const std::vector<vector>& initialPoints) const;
    // .C:383-426: whole where scale > 1 - SMALL, the septernion slerp where SMALL < scale <= 1 - SMALL, untouched below
    std::vector<vector> transform(
        const std::vector<vector>& initialPoints,
        const std::vector<scalar>& scale) const;

    // write(Ostream&) (IO.C:54-114) as text: every line indented by `indentLevel` levels of four spaces, the numbers at
    // `precision` -- what the point patch's write() emits between its own entries
    std::string writeText(
        int precision,
        int indentLevel) const;
    // sixDoFRigidBodyMotionState::write(dictionary&) (StateIO.C:33-41), as the motion solver's
    // uniform/sixDoFRigidBodyMotionState carries it (sixDoFRigidBodyMotionSolver.C:298-320): the six entries
    // added to a dictionary, which writes each as a primitive entry -- a spaced list `( x y z )` -- followed by
    // a blank line. The body between the file's header divider and its end divider, at `precision`
    std::string writeStateText(int precision) const;
    // status() (.C:358-367)
    std::string statusText(int precision) const;

private:
    void addRestraints(
        const FoamDict&    dict,
        const std::string& caseDir);
    void addConstraints(const FoamDict& dict);
    void applyRestraints();
    void updateAcceleration(
        const vector& fGlobal,
        const vector& tauGlobal);
    void updateConstraints();
    // I.H:73-106: the five-rotation split of the angular update, returning (Q, pi)
    std::pair<tensor, vector> rotate(
        const tensor& Q0,
        const vector& pi0,
        scalar        deltaT) const;
    void solveSymplectic(
        const vector& fGlobal,
        const vector& tauGlobal,
        scalar        deltaT,
        scalar        deltaT0);
    void solveNewmark(
        const vector& fGlobal,
        const vector& tauGlobal,
        scalar        deltaT);
    void solveCrankNicolson(
        const vector& fGlobal,
        const vector& tauGlobal,
        scalar        deltaT);

    std::string             who_;
    scalar                  time_ = 0;
    MotionState             motionState_;
    MotionState             motionState0_;
    std::vector<Restraint>  restraints_;
    std::vector<Constraint> constraints_;
    tensor                  tConstraints_{1, 0, 0, 0, 1, 0, 0, 0, 1};
    tensor                  rConstraints_{1, 0, 0, 0, 1, 0, 0, 0, 1};
    vector                  initialCentreOfMass_{0, 0, 0};
    vector                  initialCentreOfRotation_{0, 0, 0};
    tensor                  initialQ_{1, 0, 0, 0, 1, 0, 0, 0, 1};
    scalar                  mass_ = 0;
    DiagTensor              momentOfInertia_;
    scalar                  aRelax_ = 1;
    scalar                  aDamp_ = 1;
    bool                    report_ = false;
    bool                    updateConstraints_ = false;
    Solver                  solver_;
};

} // namespace sixDoF
} // namespace brae
