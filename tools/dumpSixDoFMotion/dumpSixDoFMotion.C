/*---------------------------------------------------------------------------*\
    brae instrument, not an OpenFOAM application.

    OpenFOAM's own sixDoFRigidBodyMotion -- the body state, the three
    integrators (symplectic, Newmark, CrankNicolson), every constraint and
    every restraint the library builds -- driven by a prescribed force and
    moment history, with no fluid and no mesh in the loop.

    Nothing here re-implements the library: the motion is constructed by the
    library's own constructor from the dictionary given, update() is the
    library's, and the state is read back through the public state() accessor.
    The utility only chooses the force, the time-step and what to print.

    The force handed to update() is formed exactly as the callers form it
    (ramp is 1.0 in all three):
      -mode coupled    sixDoFRigidBodyDisplacementPointPatchVectorField.C:239-246
                       F + mass*g, M + mass*(momentArm ^ g), and
                       sixDoFRigidBodyMotionSolver.C:252-263 (the same form)
      -mode uncoupled  uncoupledSixDoFRigidBodyDisplacementPointPatchVectorField.C
                       :177-184: gravity*mass and a zero moment; the history's
                       force and moment are not read
      -mode test       sixDoFRigidBodyMotionSolver.C:225-234: mass*g and
                       mass*(momentArm ^ g)
    and the motion state is rolled with newTime() once per time index, as all
    three do (patch .C:207-212, solver .C:203-209).

    ONE MOTION PER PROCESS. sixDoFRigidBodyMotion::updateAcceleration keeps a
    function-static `first` (sixDoFRigidBodyMotion.C:286): the first call in
    the PROCESS is not relaxed, whichever body makes it. A second motion in the
    same process would see first == false.

    Prints, at setprecision(17) and prefixed [brae]:
      update     step corr t deltaT deltaT0 and the force and moment handed in
      state      centreOfRotation, Q (9), v, a, pi, tau after the update
      derived    omega, centreOfMass, momentArm
      transform  transform(p) for every probe point, then transform(points,
                 scale) for the same points with their scales (the slerp path)
      restraint  name, position, force, moment of a SEPARATE copy of each
                 restraint evaluated at the updated state (the library's own
                 copies are private)
      inertia    mass and the momentOfInertia after the parallel-axis correction
    and, with report on, the library's own status() and restraint lines; the
    constraint tensors appear as the library prints them (Info, same precision).

    -writeAt <step> writes, after that step's last corrector, what the two
    callers write: <time>/uniform/sixDoFRigidBodyMotionState through an
    IOdictionary exactly as sixDoFRigidBodyMotionSolver::writeObject does
    (.C:298-320), and <time>/sixDoFPatchEntries, motion.write(os) as the point
    patch's write() emits it (patch .C:273), both at the case's writePrecision.

    History file: one line per corrector, `corr deltaT Fx Fy Fz Mx My Mz`;
    corr 0 starts a new time-step (its deltaT is the step's), '#' comments.
    Probe file: one line per point, `x y z scale`.

    usage: dumpSixDoFMotion -case <dir> -dict <file> [-subDict <name>]
               [-stateDict <file>] -history <file> [-points <file>]
               [-g '(x y z)'] [-mode coupled|uncoupled|test]
               [-startTime <t> -startIndex <i>] [-writeAt <step>]
\*---------------------------------------------------------------------------*/

#include "argList.H"
#include "Time.H"
#include "IFstream.H"
#include "OFstream.H"
#include "IOdictionary.H"
#include "IOmanip.H"
#include "sixDoFRigidBodyMotion.H"
#include "sixDoFRigidBodyMotionRestraint.H"

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace Foam;

namespace
{

struct load
{
    label corr;
    scalar deltaT;
    vector F;
    vector M;
};


std::vector<load> readHistory(const fileName& path)
{
    std::ifstream in(path);
    if (!in.good())
    {
        FatalErrorInFunction << "cannot read history " << path << exit(FatalError);
    }
    std::vector<load> h;
    std::string line;
    while (std::getline(in, line))
    {
        const auto hash = line.find('#');
        if (hash != std::string::npos)
        {
            line.erase(hash);
        }
        std::istringstream is(line);
        load l;
        double c = 0;
        if (!(is >> c))
        {
            continue;
        }
        l.corr = label(c);
        is >> l.deltaT
           >> l.F.x() >> l.F.y() >> l.F.z()
           >> l.M.x() >> l.M.y() >> l.M.z();
        if (is.fail())
        {
            FatalErrorInFunction << "bad history line: " << line.c_str() << exit(FatalError);
        }
        h.push_back(l);
    }
    return h;
}


void readProbes(const fileName& path, pointField& pts, scalarField& scale)
{
    std::ifstream in(path);
    if (!in.good())
    {
        FatalErrorInFunction << "cannot read probes " << path << exit(FatalError);
    }
    DynamicList<point> p;
    DynamicList<scalar> s;
    std::string line;
    while (std::getline(in, line))
    {
        std::istringstream is(line);
        point x;
        scalar w;
        if (is >> x.x() >> x.y() >> x.z() >> w)
        {
            p.append(x);
            s.append(w);
        }
    }
    pts = p;
    scale = s;
}


void put(const vector& v)
{
    Info<< ' ' << v.x() << ' ' << v.y() << ' ' << v.z();
}


void put(const tensor& t)
{
    for (direction i = 0; i < tensor::nComponents; ++i)
    {
        Info<< ' ' << t[i];
    }
}


// A dictionary file, read whole; with -subDict, one of its sub-dictionaries.
dictionary readDict(const fileName& path, const word& sub)
{
    IFstream is(path);
    if (!is.good())
    {
        FatalErrorInFunction << "cannot read " << path << exit(FatalError);
    }
    dictionary d(is);
    if (!sub.empty())
    {
        return d.subDict(sub);
    }
    return d;
}

}   // namespace


int main(int argc, char *argv[])
{
    argList::addNote
    (
        "OpenFOAM's own sixDoFRigidBodyMotion driven by a prescribed force"
        " and moment history"
    );
    argList::noParallel();
    argList::addOption("dict", "file", "the motion's coefficient dictionary");
    argList::addOption("subDict", "name", "use this sub-dictionary of -dict");
    argList::addOption
    (
        "stateDict",
        "file",
        "the state dictionary (default: -dict, as the point patch reads it)"
    );
    argList::addOption("history", "file", "per-corrector deltaT, force and moment");
    argList::addOption("points", "file", "probe points `x y z scale`");
    argList::addOption("g", "vector", "gravity, added as the callers add it");
    argList::addOption("mode", "word", "coupled (default), uncoupled or test");
    argList::addOption("startTime", "scalar", "the time to start from (restart)");
    argList::addOption("startIndex", "label", "the time index to start from");
    argList::addOption("writeAt", "label", "write the state after this step");

    #include "setRootCase.H"
    #include "createTime.H"

    // Every number the library prints from here on, its own Info lines
    // included, at 17 significant digits.
    Info<< setprecision(17);

    const word sub = args.getOrDefault<word>("subDict", word::null);
    const dictionary dict(readDict(args.get<fileName>("dict"), sub));
    const dictionary stateDict
    (
        args.found("stateDict")
      ? readDict(args.get<fileName>("stateDict"), word::null)
      : dict
    );

    const word mode = args.getOrDefault<word>("mode", "coupled");
    if (mode != "coupled" && mode != "uncoupled" && mode != "test")
    {
        FatalErrorInFunction << "unknown -mode " << mode << exit(FatalError);
    }
    const vector g = args.getOrDefault<vector>("g", Zero);
    const label writeAt = args.getOrDefault<label>("writeAt", -1);

    if (args.found("startTime"))
    {
        runTime.setTime
        (
            args.get<scalar>("startTime"),
            args.getOrDefault<label>("startIndex", 0)
        );
    }

    sixDoFRigidBodyMotion motion(dict, stateDict, runTime);

    Info<< "[brae] inertia " << motion.mass();
    const diagTensor& I0 = motion.momentOfInertia();
    Info<< ' ' << I0.xx() << ' ' << I0.yy() << ' ' << I0.zz() << endl;

    // Separate copies of the restraints, for per-restraint witnesses
    PtrList<sixDoFRigidBodyMotionRestraint> restraints;
    if (dict.found("restraints"))
    {
        const dictionary& rd = dict.subDict("restraints");
        for (const entry& e : rd)
        {
            if (e.isDict())
            {
                restraints.append
                (
                    sixDoFRigidBodyMotionRestraint::New(e.keyword(), e.dict())
                );
            }
        }
    }

    pointField probes;
    scalarField probeScale;
    if (args.found("points"))
    {
        readProbes(args.get<fileName>("points"), probes, probeScale);
    }

    const std::vector<load> history = readHistory(args.get<fileName>("history"));

    auto writeState = [&]()
    {
        // sixDoFRigidBodyMotionSolver::writeObject (.C:298-320)
        IOdictionary stateOut
        (
            IOobject
            (
                "sixDoFRigidBodyMotionState",
                runTime.timeName(),
                "uniform",
                runTime,
                IOobject::NO_READ,
                IOobject::NO_WRITE,
                IOobject::NO_REGISTER
            )
        );
        motion.state().write(stateOut);
        stateOut.regIOobject::writeObject
        (
            IOstreamOption(runTime.writeFormat()),
            true
        );

        // the point patch's write() (patch .C:273)
        mkDir(runTime.timePath());
        OFstream os(runTime.timePath()/"sixDoFPatchEntries");
        motion.write(os);

        Info<< "[brae] wrote " << runTime.timeName() << " index "
            << runTime.timeIndex() << endl;
    };

    label stepI = 0;
    for (std::size_t k = 0; k < history.size(); ++k)
    {
        const load& l = history[k];
        if (l.corr == 0)
        {
            runTime.setDeltaT(l.deltaT);
            ++runTime;
            motion.newTime();
            ++stepI;
        }
        const bool firstIter = (l.corr == 0);

        vector F;
        vector M;
        if (mode == "uncoupled")
        {
            F = g*motion.mass();
            M = Zero;
        }
        else if (mode == "test")
        {
            F = 1.0*(motion.mass()*g);
            M = 1.0*(motion.mass()*(motion.momentArm() ^ g));
        }
        else
        {
            const scalar ramp = 1.0;
            F = ramp*(l.F + motion.mass()*g);
            M = ramp*(l.M + motion.mass()*(motion.momentArm() ^ g));
        }

        Info<< "[brae] update " << stepI << ' ' << l.corr << ' '
            << runTime.value() << ' ' << runTime.deltaTValue() << ' '
            << runTime.deltaT0Value();
        put(F);
        put(M);
        Info<< endl;

        motion.update
        (
            firstIter,
            F,
            M,
            runTime.deltaTValue(),
            runTime.deltaT0Value()
        );

        const sixDoFRigidBodyMotionState& s = motion.state();
        Info<< "[brae] state " << stepI << ' ' << l.corr;
        put(s.centreOfRotation());
        put(s.Q());
        put(s.v());
        put(s.a());
        put(s.pi());
        put(s.tau());
        Info<< endl;

        Info<< "[brae] derived " << stepI << ' ' << l.corr;
        put(motion.omega());
        put(motion.centreOfMass());
        put(motion.momentArm());
        Info<< endl;

        if (probes.size())
        {
            Info<< "[brae] transform " << stepI << ' ' << l.corr;
            forAll(probes, i)
            {
                put(motion.transform(probes[i]));
            }
            Info<< endl;

            const tmp<pointField> ts = motion.transform(probes, probeScale);
            Info<< "[brae] transformScaled " << stepI << ' ' << l.corr;
            forAll(ts(), i)
            {
                put(ts()[i]);
            }
            Info<< endl;
        }

        forAll(restraints, ri)
        {
            point rP(Zero);
            vector rF(Zero);
            vector rM(Zero);
            restraints[ri].restrain(motion, rP, rF, rM);
            Info<< "[brae] restraint " << stepI << ' ' << l.corr << ' '
                << restraints[ri].name();
            put(rP);
            put(rF);
            put(rM);
            Info<< endl;
        }

        const bool lastCorr =
            (k + 1 == history.size()) || (history[k + 1].corr == 0);
        if (lastCorr && stepI == writeAt)
        {
            writeState();
        }
    }

    Info<< "[brae] write-begin" << endl;
    motion.write(Info);
    Info<< "[brae] write-end" << endl;

    Info<< "[brae] status-begin" << endl;
    motion.status();
    Info<< "[brae] status-end" << endl;

    Info<< "[brae] end" << endl;
    return 0;
}


// ************************************************************************* //
