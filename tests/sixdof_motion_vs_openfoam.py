#!/usr/bin/env python3
"""brae's sixDoFRigidBodyMotion library against OpenFOAM v2412's own, arm by arm.

Run by tests/sixdof_motion_vs_openfoam.sh, which sources OpenFOAM and names the brae test binary. Each arm is a motion
dictionary, a prescribed force and moment history (one line per corrector) and a set of probe points; OpenFOAM's own
library runs it through tools/dumpSixDoFMotion, brae's runs it through test_sixdof_motion_vs_openfoam, which compares
every quantity at every corrector. Every arm also runs CONTROLS -- the same arm with one input removed, which must MISS
the oracle -- and the restart arms restart OpenFOAM and brae from the files OpenFOAM wrote half way.

WHAT THE ARMS COVER (OpenFOAM v2412's Make/files, every entry):
  solvers      symplectic (A, B, G, I), Newmark with gamma/beta (C; beta below the clamp) and defaults (E), Crank-
               Nicolson with aoc/voc (D) and defaults (F)
  constraints  axis plain (A, D, I), axis with limits in degrees, a constant and a table, a reference orientation and
               updateConstraints (E), line with and without a centre of rotation (A, G, I), orientation (J), plane
               with a unit normal (E), with a normal of length 2 (K) and two planes making a line (C), point with a
               pivot (F), the combinations line+plane and axis+axis (I)
  restraints   linearSpring (A, B, G), linearAxialAngularSpring (A; F in its near-axis branch), sphericalAngularSpring
               (B), tabulatedAxialAngularSpring in degrees from a file (D), linearDamper and sphericalAngularDamper (C,
               the origin moment arm live), linearSpringDamper with a tabulated anchor (D), softWall in contact (C)
  state        a non-zero initial orientation, velocity, acceleration, angular momentum and torque, initialOrientation
               and initialCentreOfMass different from the current, a centreOfRotation away from the centreOfMass (B),
               the parallel-axis correction (A, F, I)
  relaxation   accelerationRelaxation 0.7 and accelerationDamping 0.9 (B), the once-per-process unrelaxed first update
  callers      the coupled point patch's and the motion solver's load (F + m g, M + m (arm ^ g)), the uncoupled
               patch's (G: m g, no moment)
  transforms   transform(p), and transform(points, scale) at scales 0, 1e-16, 0.3, 0.7, 1 - 1e-16, 1
  write        write() and status() at 17 digits on every arm; the patch's entries and the motion solver's state
               file as OpenFOAM wrote them, at writePrecision 17 (A) and 6 (B)
  restart      the point patch's (dict = state = its written entries) and the motion solver's (coefficients + the
               uniform state) restarts at half way: A both; B the motion solver's, and its patch restart, which
               OpenFOAM cannot do from 6 digits (the reference orientation); D's patch restart, which OpenFOAM cannot
               do at all (the chain's anchor is not written)
"""
import math
import os
import shutil
import subprocess
import sys

BIN = sys.argv[1]
W = sys.argv[2]
TOL = os.environ.get('TOL', '1e-13')
rc = 0


def rx(a):
    c, s = math.cos(a), math.sin(a)
    return [1, 0, 0, 0, c, -s, 0, s, c]


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return [c, 0, s, 0, 1, 0, -s, 0, c]


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return [c, -s, 0, s, c, 0, 0, 0, 1]


def mul(a, b):
    return [sum(a[3*i + k]*b[3*k + j] for k in range(3)) for i in range(3) for j in range(3)]


def t(v):
    return '(' + ' '.join('%.17g' % x for x in v) + ')'


CONTROL = """FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
application dumpSixDoFMotion;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 100;
deltaT {dt};
writeControl timeStep;
writeInterval 1;
writeFormat ascii;
writePrecision {prec};
timePrecision 12;
"""


def history(nSteps, nCorr, dt, f, m):
    """one line per corrector: corr deltaT F M; dt(step) and f/m(step, corr) are callables"""
    lines = []
    for s in range(1, nSteps + 1):
        for c in range(nCorr):
            F = f(s, c)
            M = m(s, c)
            lines.append('%d %.17g %s %s' % (c, dt(s), ' '.join('%.17g' % x for x in F),
                                              ' '.join('%.17g' % x for x in M)))
    return '\n'.join(lines) + '\n'


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        fh.write(text)


def run(cmd, log):
    with open(log, 'w') as fh:
        return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode


def oracle(case, dictFile, hist, extra, log):
    cmd = ['dumpSixDoFMotion', '-case', case, '-dict', dictFile, '-history', hist] + extra
    r = run(cmd, log)
    ok = r == 0 and '[brae] end' in open(log).read()
    return ok


def echo(log):
    """the brae log without the status() blocks a `report on` arm prints at every update"""
    skip = 0
    for line in open(log):
        if line.startswith('6-DoF rigid body motion'):
            skip = 5
            continue
        if skip:
            skip -= 1
            continue
        sys.stdout.write(line)


def brae(case, dictFile, hist, oracleLog, extra, log):
    cmd = [BIN, '-case', case, '-dict', dictFile, '-history', hist, '-oracle', oracleLog, '-tol', TOL] + extra
    r = run(cmd, log)
    echo(log)
    return r


def states(log):
    out = []
    for line in open(log):
        if line.startswith('[brae] state '):
            # the values after `[brae] state <step> <corr>`
            out.append([float(x) for x in line.replace('(', ' ').replace(')', ' ').split()[4:]])
    return out


ARMS = []


def arm(name, dictText, hist, points, g=None, mode=None, prec=17, dt0=2e-3, writeAt=None, controls=(),
        files=None, restart=None):
    ARMS.append(dict(name=name, dictText=dictText, hist=hist, points=points, g=g, mode=mode, prec=prec, dt0=dt0,
                     writeAt=writeAt, controls=controls, files=files or {}, restart=restart))


PROBES_WIDE = """0.3 0.1 0.125 1
1.2 0.5 0.125 0.7
-0.4 0.3 0.125 0.3
0.9 -0.6 0.125 1e-16
0.2 -0.3 0.4 0
0.6 0.05 0.2 0.9999999999999999
"""

# ---- A: wingMotion2D_pimpleFoam's own coefficients, as shipped ----------------------------------------------------
TUT = os.environ['TUT']
wing = open(os.path.join(TUT, 'incompressible/pimpleFoam/RAS/wingMotion/wingMotion2D_pimpleFoam/constant/'
                         'dynamicMeshDict')).read()
arm('A_wing', wing,
    history(60, 3, lambda s: 1e-3 if s <= 20 else 2.5e-3,
            lambda s, c: (15*math.sin(0.3*s) + 0.2*c, 260*math.cos(0.2*s) - 0.5*c, 0),
            lambda s, c: (0, 0, 40*math.sin(0.25*s) + 0.1*c)),
    PROBES_WIDE, g='(0 -9.81 0)', prec=17, dt0=2.5e-3, writeAt=40,
    controls=['drop:restraints/axialSpring', 'drop:constraints/zAxis', 'noMoment', 'drop:constraints/yLine'],
    restart=dict(step=40, dt=2.5e-3, patch=True, solver=True))

# ---- B: a free body in 3-D, every state entry non-zero, relaxation and damping ------------------------------------
Q = mul(rz(0.2), rx(0.1))
Q0 = ry(0.15)
B = """
centreOfMass        (0.1 -0.2 0.3);
initialCentreOfMass (0.15 -0.25 0.32);
centreOfRotation    (0.12 -0.18 0.31);
mass                3.5;
momentOfInertia     (0.4 0.7 0.9);
orientation         %s;
initialOrientation  %s;
velocity            (0.3 -0.2 0.1);
acceleration        (0.5 0.4 -0.3);
angularMomentum     (0.2 -0.1 0.3);
torque              (0.05 0.02 -0.04);
accelerationRelaxation 0.7;
accelerationDamping 0.9;
report              on;
solver
{
    type symplectic;
}
restraints
{
    spring1
    {
        sixDoFRigidBodyMotionRestraint linearSpring;
        anchor          (0 0 0.5);
        refAttachmentPt (0.15 -0.25 0.4);
        stiffness       50;
        damping         0.8;
        restLength      0.2;
    }
    ang1
    {
        sixDoFRigidBodyMotionRestraint sphericalAngularSpring;
        referenceOrientation %s;
        stiffness       2;
        damping         0.1;
    }
}
""" % (t(Q), t(Q0), t(rx(0.3)))
arm('B_free3d', B,
    history(40, 3, lambda s: 2e-3,
            lambda s, c: (2*math.sin(0.4*s), -1.5*math.cos(0.3*s) + 0.05*c, 3*math.sin(0.2*s + 1)),
            lambda s, c: (0.3*math.cos(0.5*s), 0.2*math.sin(0.35*s) - 0.01*c, -0.25*math.cos(0.15*s))),
    PROBES_WIDE, g='(0 0 -9.81)', prec=6, dt0=2e-3, writeAt=20,
    controls=['set:accelerationRelaxation=1', 'set:accelerationDamping=1', 'drop:restraints/ang1',
              'drop:restraints/spring1', 'noForce', 'drop:initialOrientation'],
    restart=dict(step=20, dt=2e-3, patch=True, solver=True, patchFails='referenceOrientation'))

# ---- C: Newmark below the beta clamp, the dampers far from the origin, softWall in contact, two planes ------------
C = """
centreOfMass        (1.5 0.2 -0.4);
mass                2;
momentOfInertia     (0.3 0.25 0.2);
angularMomentum     (0.05 -0.02 0.03);
solver
{
    type    Newmark;
    gamma   0.6;
    beta    0.2;
}
restraints
{
    linearDamper1
    {
        sixDoFRigidBodyMotionRestraint linearDamper;
        coeff           3;
    }
    angularDamper1
    {
        sixDoFRigidBodyMotionRestraint sphericalAngularDamper;
        coeff           0.4;
    }
    wall
    {
        sixDoFRigidBodyMotionRestraint softWall;
        anchor          (1.5 0.2 -0.5);
        refAttachmentPt (1.5 0.2 -0.6);
        wallNormal      (0 0 2);
        psi             0.7;
        C               0.2;
    }
}
constraints
{
    pa
    {
        sixDoFRigidBodyMotionConstraint plane;
        normal          (0 0 1);
    }
    pb
    {
        sixDoFRigidBodyMotionConstraint plane;
        normal          (1 1 0);
    }
}
"""
arm('C_newmark_dampers', C,
    history(40, 2, lambda s: 2e-3,
            lambda s, c: (4*math.sin(0.3*s), -3*math.cos(0.25*s), 1 + 0.1*c),
            lambda s, c: (0.2*math.sin(0.4*s), 0.15*math.cos(0.3*s), -0.1*math.sin(0.2*s))),
    PROBES_WIDE, g='(0 0 -9.81)', prec=17,
    controls=['drop:restraints/linearDamper1', 'drop:restraints/angularDamper1', 'drop:restraints/wall',
              'drop:constraints/pb'])

# ---- D: Crank-Nicolson off its defaults, a chain with a tabulated anchor, a tabulated spring ----------------------
# The body starts turning clockwise and the moment turns it back, so the tabulated spring sees both signs of theta:
# the table is not odd, and without the clockwise start the sign (tabulatedAxialAngularSpring.C:128) went unwitnessed
D = """
centreOfMass        (0 0 0);
mass                4;
momentOfInertia     (0.3 0.3 0.5);
angularMomentum     (0 0 -0.02);
updateConstraints   on;
solver
{
    type    CrankNicolson;
    aoc     0.6;
    voc     0.4;
}
restraints
{
    chain
    {
        sixDoFRigidBodyMotionRestraint linearSpringDamper;
        anchor          table ((0 (0 0 -1)) (0.1 (0 0.02 -1.05)));
        refAttachmentPt (0 0 -0.1);
        psi             0.8;
        wn              6;
        restLength      0.85;
        numberOfChains  2;
        frelax          0.6;
    }
    tab
    {
        sixDoFRigidBodyMotionRestraint tabulatedAxialAngularSpring;
        axis            (0 0 1);
        file            "$FOAM_CASE/constant/moment.dat";
        outOfBounds     clamp;
        angleFormat     degrees;
        damping         0.05;
    }
}
constraints
{
    zAxis
    {
        sixDoFRigidBodyMotionConstraint axis;
        axis            (0 0 1);
    }
}
"""
arm('D_cn_chain_tab', D,
    history(50, 3, lambda s: 2e-3,
            lambda s, c: (0.5*math.sin(0.3*s), 0.3*math.cos(0.2*s), -2 + 0.4*math.sin(0.5*s) + 0.01*c),
            lambda s, c: (0, 0, 1.5*math.sin(0.12*s) + 0.02*c)),
    PROBES_WIDE, g='(0 0 -9.81)', prec=17, writeAt=25,
    controls=['drop:restraints/chain', 'drop:restraints/tab', 'drop:constraints/zAxis'],
    files={'constant/moment.dat': '(\n    (-30 4)\n    (-10 1.2)\n    (0 0)\n    (10 -1.1)\n    (30 -3.5)\n)\n'},
    restart=dict(step=25, dt=2e-3, patch=True, solver=False, patchFails='anchor'))

# ---- E: the axis constraint's limits, a plane with an unnormalised normal, updateConstraints ----------------------
E = """
centreOfMass        (0 0 0);
mass                2;
momentOfInertia     (0.2 0.2 0.1);
updateConstraints   on;
solver
{
    type    Newmark;
}
constraints
{
    lim
    {
        sixDoFRigidBodyMotionConstraint axis;
        axis            (0 0 1);
        thetaUnits      degrees;
        maxClockwiseTheta 4;
        maxCounterclockwiseTheta table ((0 6) (1 8));
        referenceOrientation %s;
    }
    pl
    {
        sixDoFRigidBodyMotionConstraint plane;
        normal          (0 0 1);
    }
}
""" % t(rz(0.05))
arm('E_axis_limits', E,
    history(120, 2, lambda s: 2e-3,
            lambda s, c: (1, -0.5, 3),
            lambda s, c: (0.1, -0.05, 2 if s <= 60 else -3)),
    PROBES_WIDE, prec=17,
    controls=['drop:constraints/lim/thetaUnits', 'drop:constraints/pl'])

# ---- F: a pendulum on a point constraint, Crank-Nicolson defaults, an axial spring in its near-axis branch ---------
F = """
centreOfMass        (0 0 0);
mass                1.5;
momentOfInertia     (0.05 0.06 0.04);
orientation         %s;
initialOrientation  (1 0 0 0 1 0 0 0 1);
solver
{
    type    CrankNicolson;
}
restraints
{
    axSpring
    {
        sixDoFRigidBodyMotionRestraint linearAxialAngularSpring;
        axis            (0 0 1);
        referenceOrientation %s;
        stiffness       0.5;
        damping         0.05;
    }
}
constraints
{
    pivot
    {
        sixDoFRigidBodyMotionConstraint point;
        centreOfRotation (0 0 0.5);
    }
}
""" % (t(mul(rx(0.3), ry(0.2))), t(rx(math.pi/2)))
arm('F_cn_pendulum', F,
    history(60, 3, lambda s: 2e-3,
            lambda s, c: (0.1*math.sin(0.2*s), 0, 0),
            lambda s, c: (0, 0, 0.05*math.cos(0.3*s) + 0.001*c)),
    PROBES_WIDE, g='(0 0 -9.81)', prec=17,
    controls=['drop:restraints/axSpring', 'drop:constraints/pivot'])

# ---- G: the uncoupled point patch's load -------------------------------------------------------------------------
G = """
centreOfMass        (0.2 0.4 0);
mass                5;
momentOfInertia     (0.5 0.5 0.5);
solver
{
    type symplectic;
}
restraints
{
    s
    {
        sixDoFRigidBodyMotionRestraint linearSpring;
        anchor          (0.2 1.4 0);
        refAttachmentPt (0.2 0.5 0);
        stiffness       200;
        damping         1;
        restLength      0.5;
    }
}
constraints
{
    yLine
    {
        sixDoFRigidBodyMotionConstraint line;
        direction       (0 1 0);
    }
}
"""
arm('G_uncoupled', G,
    history(40, 1, lambda s: 2e-3, lambda s, c: (7, 8, 9), lambda s, c: (1, 2, 3)),
    PROBES_WIDE, g='(0 -9.81 0)', mode='uncoupled', prec=17,
    controls=['noForce', 'drop:restraints/s'])

# ---- I: constraint combinations: a line on a plane, two axes ----------------------------------------------------
I = """
centreOfMass        (0 0 0);
mass                1;
momentOfInertia     (0.1 0.1 0.1);
solver
{
    type symplectic;
}
constraints
{
    p1
    {
        sixDoFRigidBodyMotionConstraint plane;
        normal          (0 0 1);
    }
    l1
    {
        sixDoFRigidBodyMotionConstraint line;
        centreOfRotation (0.1 0 0);
        direction       (2 0 0);
    }
    a1
    {
        sixDoFRigidBodyMotionConstraint axis;
        axis            (0 0 3);
    }
    a2
    {
        sixDoFRigidBodyMotionConstraint axis;
        axis            (0 1 0);
    }
}
"""
arm('I_combinations', I,
    history(20, 2, lambda s: 2e-3, lambda s, c: (3, 2, 1), lambda s, c: (0.1, 0.2, 0.3)),
    PROBES_WIDE, prec=17,
    controls=['drop:constraints/a2', 'drop:constraints/l1'])

# ---- J: the orientation constraint -------------------------------------------------------------------------------
J = """
centreOfMass        (0.5 0 0);
mass                1;
momentOfInertia     (0.1 0.2 0.3);
angularMomentum     (0.1 0.2 0.3);
solver
{
    type Newmark;
}
constraints
{
    fixedOrientation
    {
        sixDoFRigidBodyMotionConstraint orientation;
    }
}
"""
arm('J_orientation', J,
    history(20, 2, lambda s: 2e-3, lambda s, c: (3, -2, 1), lambda s, c: (0.4, 0.2, -0.3)),
    PROBES_WIDE, prec=17,
    controls=['drop:constraints/fixedOrientation'])


# ---- K: a plane whose normal is not a unit vector -------------------------------------------------------------
# plane.C:99-115 keeps the normal as given and pointConstraint::constraintTransformation returns I - sqr(n): with
# (0 0 2) that is diag(1, 1, -3), which multiplies the normal velocity by -3 at every update (OpenFOAM's behaviour,
# witnessed over a few steps so the growth stays small)
K = """
centreOfMass        (0 0 0);
mass                1;
momentOfInertia     (0.1 0.1 0.1);
solver
{
    type symplectic;
}
constraints
{
    pl
    {
        sixDoFRigidBodyMotionConstraint plane;
        normal          (0 0 2);
    }
}
"""
arm('K_plane_nonunit', K,
    history(6, 2, lambda s: 2e-3, lambda s, c: (1, 2, 3), lambda s, c: (0.1, 0.2, 0.3)),
    PROBES_WIDE, prec=17,
    controls=['drop:constraints/pl'])


def caseFor(a, sub=''):
    c = os.path.join(W, a['name'] + sub)
    write(os.path.join(c, 'system/controlDict'), CONTROL.format(dt=a['dt0'], prec=a['prec']))
    for rel, text in a['files'].items():
        write(os.path.join(c, rel), text)
    return c


only = os.environ.get('ARMS', '')
for a in ARMS:
    if only and a['name'] not in only.split(','):
        continue
    print('\n######## arm %s' % a['name'])
    c = caseFor(a)
    dictFile = os.path.join(c, 'constant/motion')
    write(dictFile, a['dictText'])
    hist = os.path.join(c, 'history')
    write(hist, a['hist'])
    pts = os.path.join(c, 'probes')
    write(pts, a['points'])
    extra = ['-points', pts]
    if a['g']:
        extra += ['-g', a['g']]
    if a['mode']:
        extra += ['-mode', a['mode']]
    oextra = list(extra)
    bextra = list(extra)
    if a['writeAt']:
        oextra += ['-writeAt', str(a['writeAt'])]
        bextra += ['-writeAt', str(a['writeAt'])]
    olog = os.path.join(c, 'log.oracle')
    if not oracle(c, dictFile, hist, oextra, olog):
        print('FAIL: OpenFOAM did not run arm %s' % a['name'])
        print(open(olog).read()[-3000:])
        rc = 1
        continue
    if brae(c, dictFile, hist, olog, bextra, os.path.join(c, 'log.brae')) != 0:
        rc = 1
    for k, ctl in enumerate(a['controls']):
        if brae(c, dictFile, hist, olog, extra + ['-control', ctl], os.path.join(c, 'log.control%d' % k)) != 0:
            rc = 1

    r = a['restart']
    if not r:
        continue
    # the history after the restart step, and the files OpenFOAM wrote there
    lines = a['hist'].strip().split('\n')
    nCorr = sum(1 for ln in lines if ln.split()[0] != '0') // max(1, sum(1 for ln in lines if ln.split()[0] == '0')) + 1
    tail = '\n'.join(lines[r['step']*nCorr:]) + '\n'
    straight = states(olog)
    wrote = [ln for ln in open(olog) if ln.startswith('[brae] wrote ')]
    if not wrote:
        print('FAIL: arm %s wrote nothing at step %d' % (a['name'], r['step']))
        rc = 1
        continue
    timeName = wrote[0].split()[2]
    forms = []
    if r.get('patch'):
        forms.append(('patch', ['-dict', os.path.join(c, timeName, 'sixDoFPatchEntries')], []))
    if r.get('solver'):
        forms.append(('solver', ['-dict', dictFile],
                      ['-stateDict', os.path.join(c, timeName, 'uniform/sixDoFRigidBodyMotionState')]))
    for form, dictArgs, stateArgs in forms:
        rcase = os.path.join(W, a['name'] + '_restart_' + form)
        if os.path.isdir(rcase):
            shutil.rmtree(rcase)
        shutil.copytree(c, rcase)
        write(os.path.join(rcase, 'system/controlDict'), CONTROL.format(dt=r['dt'], prec=a['prec']))
        rhist = os.path.join(rcase, 'history.tail')
        write(rhist, tail)
        dictArgs = [x.replace(c, rcase) for x in dictArgs]
        stateArgs = [x.replace(c, rcase) for x in stateArgs]
        rlog = os.path.join(rcase, 'log.oracle')
        print('\n######## arm %s, %s restart at %s' % (a['name'], form, timeName))
        cmd = ['dumpSixDoFMotion', '-case', rcase] + dictArgs + stateArgs + ['-history', rhist, '-startTime',
                                                                             timeName, '-startIndex',
                                                                             str(r['step'])] + extra
        ok = run(cmd, rlog) == 0 and '[brae] end' in open(rlog).read()
        blog = os.path.join(rcase, 'log.brae')
        bcmd = [BIN, '-case', rcase] + dictArgs + stateArgs + ['-history', rhist, '-oracle', rlog, '-tol', TOL] + extra
        if r.get('patchFails') and form == 'patch':
            # OpenFOAM's own patch restart cannot rebuild what it wrote: both codes must stop, naming the entry.
            # D: linearSpringDamper.C:176-188 does not write the anchor. B: the 6-digit referenceOrientation misses
            # sqrt(3) by more than ROOTSMALL (sphericalAngularSpring.C:130-135)
            word = r['patchFails']
            text = open(rlog).read()
            stopped = (not ok) and (word in text)
            print('  %s:   OpenFOAM stops on the patch restart, naming %s' % ('ok' if stopped else 'FAIL', word))
            br = run([BIN, '-case', rcase] + dictArgs + ['-history', rhist, '-oracle', olog], blog)
            btext = open(blog).read()
            bstopped = br != 0 and 'brae refused' in btext and word in btext
            print('  %s:   brae refuses the patch restart, naming %s' % ('ok' if bstopped else 'FAIL', word))
            if not (stopped and bstopped):
                rc = 1
                print(text[-1500:])
                print(btext[-1500:])
            continue
        if not ok:
            print('FAIL: OpenFOAM did not restart arm %s (%s)' % (a['name'], form))
            print(open(rlog).read()[-3000:])
            rc = 1
            continue
        if run(bcmd, blog) != 0:
            rc = 1
        echo(blog)
        # OpenFOAM's restart against OpenFOAM's straight run: a property of OpenFOAM, reported
        rs = states(rlog)
        ss = straight[r['step']*nCorr:]
        worst = 0.0
        scale = 0.0
        for x, y in zip(rs, ss):
            for p, q in zip(x, y):
                worst = max(worst, abs(p - q))
                scale = max(scale, abs(q))
        print('  REPORT: OpenFOAM %s restart vs OpenFOAM straight run, every state value of the remaining %d steps: '
              'max |diff| %.3e (max |value| %.3e, relative %.3e)' % (form, len(rs)//nCorr, worst, scale,
                                                                      worst/scale if scale else worst))

print('\nsixdof_motion_vs_openfoam: rc %d' % rc)
sys.exit(rc)
