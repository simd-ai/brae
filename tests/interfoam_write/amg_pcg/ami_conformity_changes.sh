#!/usr/bin/env bash
# THE NON-CONFORMING AMI RULE ON A PAIR WHOSE CONFORMITY CHANGES DURING THE RUN, brae's default pressure path
# (the AMG-PCG, a solve it leaves short across a side that does not conform redone with Jacobi-BiCGStab) against
# OpenFOAM v2412 solving p_rgh with PBiCGStab and pcorr with GAMG (brae refuses a PBiCGStab entry for pcorr by name).
# The user's decision of 2026-12-18: the AMG-PCG stays the default; conformity is assessed again at every AMI rebuild;
# the fallback is explicit and observable (a notice, the counts and the reasons per run); and it is validated on a
# changing conformity, a moving interface, conservation, restart and the true final residual.
#
# THE CASE, built here: a rotor annulus (r 0.5 or 0.99 to 1) inside a stator annulus (r 1 to 1.5), 48 cells around
# and 4 across each, one cell deep, the rotor turning about z by 4 degrees a step (rotatingMotion), a cyclicAMI pair
# at r = 1 between them, water below y = 0, the stator's outer wall open to the atmosphere between 60 and 120 degrees
# (brae refuses a moving periodic pair under a pressure reference by name, so the domain is not closed). Both sides
# of the pair are faceted alike, so on the mesh as meshed every face meets one face of the other side: the pair
# CONFORMS at the start and not after the first move. The rotor's
# inner radius alternates in pairs of nodes, so the cells along the pair are of four depths, and once a face meets two
# faces its delta averages a different pair of depths than theirs average back: the operator stops being symmetric.
# The thinnest cells are 0.01 deep. MEASURED on local OpenFOAM v2412: its PCG (DIC) ran to its 5,000 iterations at 23
# of the 53 p_rgh solves it reached, the residual growing to 72.6, and stopped; its PBiCGStab (DIC) converged at every
# p_rgh solve in at most 60 iterations and its GAMG at every pcorr solve in at most 59. With the inner radius at 0.85
# the operator is nearer symmetric: OpenFOAM's PCG stalled at 6 p_rgh solves near 1e-10 and brae's AMG-PCG at none
# (Arrhenius 6894405: 0.85, 0.95 and 0.99 left 0, 3 and 47 of 60 p_rgh solves short), so it witnesses no fallback.
# brae (Arrhenius 6894405): the pair stops conforming at 0.01, conforms again at 0.15 (60 degrees, 8 cells round) and
# not at 0.16; the AMG-PCG left 47 of the 60 p_rgh solves and 16 of the 21 pcorr solves short across it, every one
# redone with Jacobi-BiCGStab to its tolerance.
#
# brae DECIDED the conformity ONCE, on the start mesh: this pair conformed there, so no solve was ever redone. MEASURED on
# the release (Arrhenius 6894873): the AMG-PCG's p_rgh grew to 2.2e+24 by 0.08 and alpha was not finite at 0.09.
# After (Arrhenius 6894871): 3 changes, 63 solves redone, the worst true final residual 0.989 of its tolerance (a
# single BiCGStab leg, stopped on its recurrence residual, left pcorr redos at 2.9 times theirs: Arrhenius 6894616);
# the flux through the pair within 2.1e-09 of OpenFOAM's; every file within 1.73e-07 of OpenFOAM's (p_rgh at 0.2;
# 1.75e-07 on Arrhenius 6894616).
# THE BOUND IS OPENFOAM'S OWN SPREAD on this case: serial OpenFOAM with another valid solver at the case's tolerance and
# relTol, judged against its run with the case's entries as FIELDS judges brae (Arrhenius 6896001, 6896128):
#   p_rgh by GAMG 2.66e-08; p_rgh by PBiCGStab with the diagonal preconditioner 6.35e-08; pcorr by PBiCGStab with the
#   diagonal preconditioner 9.42e-08 (0.2/p_rgh); both by it, brae's fallback method, 8.05e-08; pcorr by PBiCGStab with
#   DIC 4.6e-09; one ulp of U in cell 192, 1.15e-09. PBiCGStab with DILU is refused by OpenFOAM on this symmetric
#   matrix, and PCG with DIC stalls on it (above). The bound is twice the largest, 9.42e-08.
# brae's excess over the GAMG spread is the fallback's method: the diagonal-preconditioned BiCGStab's stopping point
# inside the tolerance, OpenFOAM's own arms with that method growing over the same last writes (0.19: 6.7e-08, 0.2:
# 9.4e-08; brae 1.03e-07, 1.73e-07).
#
# CHECKS (the device loop, every pressure entry pinned at 1e-12, relTol 0, maxIter 5000; a write every step):
#   CONFORMITY  the start mesh's notice says every side conforms, a later one that a side does not, and the run's
#               record counts the change
#   FALLBACK    at least one solve was redone with Jacobi-BiCGStab (the premise of the next two)
#   RESIDUAL    every redo's TRUE final residual, |b - A x| recomputed from the matrix over the norm factor, is below
#               its tolerance; and no solve was left short, redone or not (the run's record)
#   FIELDS      every written file within the bound of OpenFOAM's
#   CONSERVATION at every step: the flux through the pair, the sum of phi over both sides against their summed |phi|,
#               OpenFOAM's to within the bound. OpenFOAM's own is not zero here (-0.30 to 0.27 over the steps, 6.7e-15 at
#               0.15 where the pair conforms, measured locally): the pair's faces are chords of the circle, and turned
#               they sweep volume across it
#   RESTART     refused by name: brae restarts a mesh solidBody motion has moved under no interFoam path (its
#               dynamicFvMesh reader); the restart across a fallback is gated on pimpleFoam's device driver
#   CONTROL     BRAE_CONTROL_AMI_CONFORMITY_ONCE=1 (the start mesh's assessment for the whole run, as before) and
#               BRAE_CONTROL_AMI_NONCONFORMING_PCG=1 (no redo at all): the run stops, or no redo and a solve left
#               short (RESIDUAL fails); the fields' figure printed beside it
. "$(dirname "$0")/../lib.sh"
unset BRAE_PRESSURE_CASE_SOLVER
[ $GPU -eq 1 ] || { echo "SKIP: no GPU for the device arm"; exit 77; }
# the bound: twice OpenFOAM's own largest spread on this case (9.42e-08, the header)
BOUND=${BOUND_AMI_CONFORMITY:-1.88e-07}
o="$W/ac_of"
python3 - "$o" <<'PY'
import math, os, sys
case = sys.argv[1]
N, R, RS, D = 48, 1.0, 1.5, 0.05
for d in ('system', 'constant', '0'):
    os.makedirs(os.path.join(case, d), exist_ok=True)
H = 'FoamFile { version 2.0; format ascii; class %s; object %s; }\n'
def w(path, cls, text):
    open(os.path.join(case, path), 'w').write(H % (cls, os.path.basename(path)) + text)
def inner(k):
    return 0.5 if (k % 4) in (0, 1) else 0.99
pts = []
idx = {}
for z in (0.0, D):
    for k in range(N):
        c, s = math.cos(2 * math.pi * k / N), math.sin(2 * math.pi * k / N)
        for tag, r in (('ri', inner(k)), ('rr', R), ('sr', R), ('so', RS)):
            idx[(tag, k, z)] = len(pts)
            pts.append((r * c, r * s, z))
blocks = []
faces = {'rotorWall': [], 'statorWall': [], 'atmosphere': [], 'rotor_ami': [], 'stator_ami': [], 'frontAndBack': []}
for k in range(N):
    k1 = (k + 1) % N
    for a, b, zone in (('ri', 'rr', 'rotor'), ('sr', 'so', 'stator')):
        v = [idx[(a, k, 0.0)], idx[(b, k, 0.0)], idx[(b, k1, 0.0)], idx[(a, k1, 0.0)],
             idx[(a, k, D)], idx[(b, k, D)], idx[(b, k1, D)], idx[(a, k1, D)]]
        blocks.append('    hex (%s) %s (4 1 1) simpleGrading (1 1 1)' % (' '.join(map(str, v)), zone))
        f = lambda *i: '(%s)' % ' '.join(str(v[j]) for j in i)
        lo, hi = ('rotorWall', 'rotor_ami') if zone == 'rotor' else ('stator_ami', 'statorWall')
        if zone == 'stator' and 8 <= k < 16:
            hi = 'atmosphere'
        faces[lo].append(f(0, 4, 7, 3))
        faces[hi].append(f(1, 2, 6, 5))
        faces['frontAndBack'] += [f(0, 3, 2, 1), f(4, 5, 6, 7)]
types = {'rotorWall': 'wall', 'statorWall': 'wall', 'atmosphere': 'patch', 'frontAndBack': 'empty',
         'rotor_ami': 'cyclicAMI; neighbourPatch stator_ami; transform noOrdering',
         'stator_ami': 'cyclicAMI; neighbourPatch rotor_ami; transform noOrdering'}
w('system/blockMeshDict', 'dictionary', 'scale 1;\nvertices\n(\n%s\n);\nblocks\n(\n%s\n);\nedges ();\nboundary\n(\n%s);\n'
  % ('\n'.join('    (%r %r %r)' % p for p in pts), '\n'.join(blocks),
     ''.join('    %s { type %s; faces ( %s ); }\n' % (n, types[n], ' '.join(faces[n])) for n in faces)))
w('system/controlDict', 'dictionary', """application interFoam; startFrom startTime; startTime 0; stopAt endTime;
endTime 0.2; deltaT 0.01; writeControl timeStep; writeInterval 1; purgeWrite 0; writeFormat ascii; writePrecision 17;
writeCompression off; timeFormat general; timePrecision 6; runTimeModifiable no; adjustTimeStep no; maxCo 1;
maxAlphaCo 1; maxDeltaT 1;
functions {}
""")
w('system/fvSchemes', 'dictionary', """ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes { div(rhoPhi,U) Gauss linearUpwind grad(U); div(phi,alpha) Gauss vanLeer; div(phirb,alpha) Gauss linear;
             div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")
w('system/fvSolution', 'dictionary', """solvers
{
    "alpha.water.*" { nAlphaCorr 2; nAlphaSubCycles 1; cAlpha 1; MULESCorr yes; nLimiterIter 3;
                      solver smoothSolver; smoother symGaussSeidel; tolerance 1e-13; relTol 0; maxIter 5000; }
    "pcorr.*" { solver GAMG; smoother GaussSeidel; tolerance 1e-12; relTol 0; maxIter 5000; }
    p_rgh { solver PBiCGStab; preconditioner DIC; tolerance 1e-12; relTol 0; maxIter 5000; }
    p_rghFinal { $p_rgh; }
    "U.*" { solver smoothSolver; smoother symGaussSeidel; nSweeps 1; tolerance 1e-13; relTol 0; maxIter 5000; }
}
PIMPLE { momentumPredictor no; nOuterCorrectors 1; nCorrectors 3; nNonOrthogonalCorrectors 0; correctPhi yes;
         moveMeshOuterCorrectors no; }
relaxationFactors { equations { ".*" 1; } }
""")
w('system/setFieldsDict', 'dictionary', """defaultFieldValues ( volScalarFieldValue alpha.water 0 );
regions ( boxToCell { box (-2 -2 -1) (2 0 1); fieldValues ( volScalarFieldValue alpha.water 1 ); } );
""")
w('constant/dynamicMeshDict', 'dictionary', """dynamicFvMesh dynamicMotionSolverFvMesh;
motionSolverLibs (fvMotionSolvers);
motionSolver solidBody;
cellZone rotor;
solidBodyMotionFunction rotatingMotion;
origin (0 0 0);
axis (0 0 1);
omega %r;
""" % (math.radians(4.0) / 0.01))
w('constant/g', 'uniformDimensionedVectorField', 'dimensions [0 1 -2 0 0 0 0];\nvalue (0 -9.81 0);\n')
w('constant/transportProperties', 'dictionary', """phases (water air);
water { transportModel Newtonian; nu 1e-06; rho 1000; }
air { transportModel Newtonian; nu 1.48e-05; rho 1; }
sigma 0.07;
""")
w('constant/turbulenceProperties', 'dictionary', 'simulationType laminar;\n')
ami = 'rotor_ami { type cyclicAMI; } stator_ami { type cyclicAMI; } frontAndBack { type empty; }'
w('0/U', 'volVectorField', 'dimensions [0 1 -1 0 0 0 0];\ninternalField uniform (0 0 0);\nboundaryField { rotorWall '
  '{ type movingWallVelocity; value uniform (0 0 0); } statorWall { type noSlip; } atmosphere { type '
  'pressureInletOutletVelocity; value uniform (0 0 0); } %s }\n' % ami)
w('0/p_rgh', 'volScalarField', 'dimensions [1 -1 -2 0 0 0 0];\ninternalField uniform 0;\nboundaryField { rotorWall '
  '{ type fixedFluxPressure; value uniform 0; } statorWall { type fixedFluxPressure; value uniform 0; } atmosphere { type totalPressure; p0 uniform 0; '
  'value uniform 0; } %s }\n' % ami)
w('0/p', 'volScalarField', 'dimensions [1 -1 -2 0 0 0 0];\ninternalField uniform 0;\nboundaryField { rotorWall '
  '{ type calculated; value uniform 0; } statorWall { type calculated; value uniform 0; } atmosphere { type calculated; value uniform 0; } '
  '%s }\n' % ami)
w('0/alpha.water', 'volScalarField', 'dimensions [0 0 0 0 0 0 0];\ninternalField uniform 0;\nboundaryField { '
  'rotorWall { type zeroGradient; } statorWall { type zeroGradient; } atmosphere { type inletOutlet; inletValue '
  'uniform 0; value uniform 0; } %s }\n' % ami)
PY
( cd "$o" && blockMesh > log.blockMesh 2>&1 && setFields > log.setFields 2>&1 ) \
    || { say "the case meshes" FAIL; finish "AMI conformity changes"; }
runof "$o"
# arm <name> [env...]: brae on a copy of the case as meshed; never ends the gate
arm()
{
    local e="$W/ac_$1"
    shift
    rm -rf "${e:?}"
    mkdir -p "$e"
    cp -r "$o/0" "$o/constant" "$o/system" "$e/"
    ( cd "$e" && env "$@" "$BIN" -case . -device > log.brae 2>&1; echo $? > exit.txt )
}
arm rule BRAE_X=1
arm once BRAE_CONTROL_AMI_CONFORMITY_ONCE=1
arm none BRAE_CONTROL_AMI_NONCONFORMING_PCG=1
# record <dir>: the run's record as `changes redone short`, short = solves left short, redone or not (p_rgh + pcorr)
record()
{
    python3 - "$1/log.brae" <<'PY'
import re, sys
s = open(sys.argv[1]).read()
m = re.search(r'conformity assessed (\d+) times .*?, a side not conforming at (\d+), changed at (\d+)', s)
rows = re.findall(r'  (?:p_rgh|pcorr): (\d+) AMG-PCG converged; (\d+) left short with every AMI side conforming '
                  r'\(stands\); (\d+) left short across a non-conforming side and redone with Jacobi-BiCGStab, (\d+) of '
                  r'them short again', s)
if not m or len(rows) != 2:
    print('- - -')
    sys.exit()
redone = sum(int(r[2]) for r in rows)
short = sum(int(r[1]) + int(r[3]) for r in rows)
print(m.group(3), redone, short)
PY
}
read -r chg red sho <<< "$(record "$W/ac_rule")"
what="CONFORMITY the pair conforms on the start mesh and not after a move ($chg changes in the run's record)"
[ "$(cat "$W/ac_rule/exit.txt")" = 0 ] \
    && grep -aq "conformity assessed on the start mesh and at every AMI rebuild: every side conforms" "$W/ac_rule/log.brae" \
    && grep -aq "AMI conformity changed at time .*does not conform" "$W/ac_rule/log.brae" \
    && above "$chg" 0 && say "$what" ok || say "$what" FAIL
what="FALLBACK solves the AMG-PCG left short across the pair were redone with Jacobi-BiCGStab ($red)"
above "$red" 0 && say "$what" ok || say "$what" FAIL
# every redo's true residual below its tolerance, and no solve left short
python3 - "$W/ac_rule/log.brae" > "$W/ac_residual.txt" <<'PY'
import re, sys
s = open(sys.argv[1]).read()
redo = re.findall(r'(p_rgh|pcorr): redone with Jacobi-BiCGStab across `[^`]*`: (\d+) iterations, final residual (\S+), '
                  r'recomputed from the matrix (\S+), tolerance (\S+) relTol', s)
worst = max([float(t) / float(tol) for _, _, _, t, tol in redo] + [0.0])
print('%d redone; worst true residual / tolerance %.3e' % (len(redo), worst))
sys.exit(0 if redo and worst < 1 else 1)
PY
rc=$?
what="RESIDUAL every redo ends with its true residual below tolerance ($(cat "$W/ac_residual.txt")), none short ($sho)"
[ $rc -eq 0 ] && [ "$sho" = 0 ] && say "$what" ok || say "$what" FAIL
python3 "$CMP" "$o" "$W/ac_rule" $(timedirs "$o") > "$W/cmp_ac_rule.txt" 2>&1
judge "the pair whose conformity changes" "$W/cmp_ac_rule.txt" "$BOUND" "$o/log.interFoam" \
    && say "FIELDS every written file within $BOUND of OpenFOAM" ok \
    || say "FIELDS every written file within $BOUND of OpenFOAM" FAIL
# the flux through the pair at every written step: (sum of phi over both sides) / (summed |phi|), brae's against OpenFOAM's
python3 - "$o" "$W/ac_rule" "$BOUND" $(timedirs "$o") > "$W/ac_conservation.txt" <<'PY'
import re, sys
of, br, bound = sys.argv[1], sys.argv[2], float(sys.argv[3])
def sides(path):
    s = open(path).read()
    out = []
    for patch in ('rotor_ami', 'stator_ami'):
        m = re.search(r'\n\s*%s\s*\{.*?value\s+nonuniform\s+List<scalar>\s*(\d+)\s*\((.*?)\)' % patch, s, re.S)
        out.append([float(x) for x in m.group(2).split()])
    return out
worst = 0.0
for t in sys.argv[4:]:
    imb = []
    for d in (of, br):
        a, b = sides('%s/%s/phi' % (d, t))
        imb.append((sum(a) + sum(b)) / (sum(abs(x) for x in a) + sum(abs(x) for x in b)))
    worst = max(worst, abs(imb[1] - imb[0]))
print('worst |brae - OpenFOAM| %.3e over %d steps' % (worst, len(sys.argv) - 4))
sys.exit(0 if worst <= bound else 1)
PY
rc=$?
what="CONSERVATION the flux through the pair's two sides, OpenFOAM's at every step ($(cat "$W/ac_conservation.txt"))"
[ $rc -eq 0 ] && say "$what" ok || say "$what" FAIL
# restart from brae's write half way: brae refuses, by name, a restart of a mesh solidBody motion has moved (its
# dynamicFvMesh reader restarts a moved mesh under displacementLaplacian only); the restart across a fallback is gated on
# pimpleFoam's device driver (tests/pimple_ami_conformity_changes_vs_openfoam.sh, arm F)
from=$(timedirs "$o" | awk '{print $(int(NF/2))}')
e="$W/ac_restart"
rm -rf "${e:?}"
mkdir -p "$e"
cp -r "$o/0" "$o/constant" "$o/system" "$e/"
[ -n "$from" ] && cp -r "$W/ac_rule/$from" "$e/"
sed -i -E 's/startFrom startTime;/startFrom latestTime;/' "$e/system/controlDict"
( cd "$e" && "$BIN" -case . -device > log.brae 2>&1; echo $? > exit.txt )
what="RESTART brae from its write at $from: refused by name (a restart of a mesh solidBody motion has moved)"
[ "$(cat "$e/exit.txt")" != 0 ] && grep -aq "this is a restart of a mesh that has already moved" "$e/log.brae" \
    && say "$what" ok || say "$what" FAIL
for c in once none; do
    read -r cchg cred csho <<< "$(record "$W/ac_$c")"
    python3 "$CMP" "$o" "$W/ac_$c" $(timedirs "$o") > "$W/cmp_ac_$c.txt" 2>&1
    judge "control $c" "$W/cmp_ac_$c.txt" "$BOUND" > "$W/ac_$c.judge" 2>&1
    jrc=$?
    # the run stops (MEASURED, Arrhenius 6894616: both blew up, Co 1.1e+12 and alpha not finite at 0.09), or RESIDUAL
    # fails on it: no redo and a solve left short; the fields' figure is printed beside it
    cstop=$(grep -a "^   t = " "$W/ac_$c/log.brae" | tail -1 | grep -oE "Co [^ ]+|alpha \[nan.*")
    what="CONTROL  $c: no redo ($cred), solves left short ($csho), exit $(cat "$W/ac_$c/exit.txt") (${cstop:-}), fields"
    what="$what $( [ $jrc -ne 0 ] && echo over || echo within ) $BOUND ($(grep -o 'worst .*' "$W/ac_$c.judge"))"
    { [ "$(cat "$W/ac_$c/exit.txt")" != 0 ] || { [ "$cred" = 0 ] && above "$csho" 0; }; } \
        && say "$what" ok || say "$what" FAIL
done
finish "the non-conforming AMI rule on a pair whose conformity changes"
