#!/usr/bin/env bash
# pimpleFoam's device driver on a cyclicAMI pair whose CONFORMITY CHANGES DURING THE RUN, against OpenFOAM v2412 solving p
# and pcorr with PBiCGStab. The user's decision of 2026-12-18: conformity assessed again at every AMI rebuild, the
# fallback explicit and observable (a notice, the counts and the reasons per run), validated on a changing conformity, a
# moving interface, conservation, restart and the true final residual.
#
# WHAT IT HOLDS. The driver solves p by the PCG (the AMG-PCG with the pair's edges in the hierarchy) while every AMI side
# conforms and by Jacobi-BiCGStab when one does not: a face meeting more than one face of the other side averages its
# delta over another set of partners than they average back, and the operator is no longer self-adjoint (the
# constructor's measurement). brae ASSESSED THAT ONCE, on the start mesh, and a pair that conforms as meshed and turns kept
# the PCG on the operator its first move made non-symmetric. pcorr (correctPhi's) is Jacobi-PCG on every coupled mesh;
# one left short across a side that does not conform is now redone from its start with Jacobi-BiCGStab.
#
# THE CASE, built here: a rotor annulus inside a stator annulus (r 1 to 1.5), 48 cells around and 4 across each, one cell
# deep, the rotor turning about z by 4 degrees a step (rotatingMotion, omega 6.98), a cyclicAMI pair at r = 1 between
# them, laminar (nu 0.01), driven by the rotor's wall (movingWallVelocity). Both sides faceted alike: the pair conforms as
# meshed and not after a move. The rotor's inner radius alternates 0.5 and 0.99 in pairs of nodes, so the cells along the
# pair are of four depths, the thinnest 0.01: the more the depths differ, the further a non-conforming face's averaged
# delta is from its partners'. MEASURED on local OpenFOAM v2412 over 20 steps: its PCG (DIC) at 1e-12 ran to its 5,000
# iterations on p at 0.01 (2.7e-09) and at 0.1 (6.9e-12); with an inner radius of 0.85 or 0.97 it converged everywhere
# (at most 172 and 663 iterations). Its PBiCGStab (DIC) converged on every solve in at most 47.
#
# ARMS (every write of U p phi, every entry on its own scale; BRAE_SOLVER_DEBUG=1 prints each p solve's true residual):
#   P  premise: OpenFOAM's own PCG leaves a p solve short on this case after the first move
#   A  conformity: the start's notice says every side conforms, a change is announced, and the run's record counts it
#   B  path: p solved by Jacobi-BiCGStab after the change, no p or pcorr solve left short (the run's record)
#   C  residual: every Jacobi-BiCGStab solve's TRUE final residual, |b - A x| recomputed from the matrix over the norm
#      factor, below its tolerance
#   D  fields: every written file within BOUND of OpenFOAM's
#   E  conservation, at every step: the flux through the pair, the sum of phi over both sides over their summed |phi|,
#      OpenFOAM's within BOUND. OpenFOAM's own is not zero: the faces are chords of the circle, and turned they sweep
#      volume across it
#   F  restart: brae from its write at 0.1 to 0.2, within BOUND of OpenFOAM's run
# WITNESS on the release (Arrhenius 6894251): the AMG-PCG on the moved pair ran its 5,000 iterations in the first step to
# a residual of 3.4e+14, the next step's was not finite, and the run stopped at 0.02 ("solution diverged").
# CONTROLS: BRAE_CONTROL_AMI_CONFORMITY_ONCE=1 (the start's assessment for the whole run, as before): no BiCGStab solve,
# and the run stops or D or E is over BOUND. BRAE_CONTROL_AMI_HIERARCHY_ONCE=1 on F's restart (the pressure hierarchy
# agglomerated once, from the restart's stencil, which does not conform): F over BOUND.
# MEASURED (Arrhenius 6895627, before the hierarchy was rebuilt): A 3 changes; B 38 p solves by BiCGStab, none short;
# C worst true/tolerance 0.998 (a single BiCGStab leg, stopped on its recurrence residual, left one p solve at 1.5e+10
# times its tolerance, broken down at 148 iterations: Arrhenius 6894616); D 8.7e-10; E 2.6e-11; F 3.2e-03 -- at 0.15,
# where the pair conforms again, the restart's AMG-PCG ran its 5,000 iterations to 3.8e-02 on the hierarchy agglomerated
# from the stencil at 0.1, where the uninterrupted run's converged in 93. After (Arrhenius 6895711, the hierarchy rebuilt
# when the pair conforms again): A-E as above, F 4.4e-10; the HIERARCHY_ONCE control F 3.2e-03, 2 p solves left short.
# BRAE_ACC_BOUND=report prints every figure and judges none (how the bound is measured); BRAE_ACC_KEEP keeps the work
# directory. Labels: slow. Honours OF_BASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_ACC_BOUND:-1e-08}
REPORT=''
[ "$BOUND" = report ] && REPORT=1 && BOUND=1e-08
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_ACC_KEEP:-$(mktemp -d)}
[ -n "${BRAE_ACC_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-110s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
# judged <figure> <op> <bound>: true when the figure passes, or always under report
judged() { [ -n "$REPORT" ] && return 0; python3 -c "import sys; sys.exit(0 if float('$1') $2 float('$3') else 1)"; }

gen()   # gen <case> <p solver>
{
python3 - "$1" "$2" <<'PY'
import math, os, sys
case, psolver = sys.argv[1], sys.argv[2]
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
faces = {'rotorWall': [], 'statorWall': [], 'rotor_ami': [], 'stator_ami': [], 'frontAndBack': []}
for k in range(N):
    k1 = (k + 1) % N
    for a, b, zone in (('ri', 'rr', 'rotor'), ('sr', 'so', 'stator')):
        v = [idx[(a, k, 0.0)], idx[(b, k, 0.0)], idx[(b, k1, 0.0)], idx[(a, k1, 0.0)],
             idx[(a, k, D)], idx[(b, k, D)], idx[(b, k1, D)], idx[(a, k1, D)]]
        blocks.append('    hex (%s) %s (4 1 1) simpleGrading (1 1 1)' % (' '.join(map(str, v)), zone))
        f = lambda *i: '(%s)' % ' '.join(str(v[j]) for j in i)
        lo, hi = ('rotorWall', 'rotor_ami') if zone == 'rotor' else ('stator_ami', 'statorWall')
        faces[lo].append(f(0, 4, 7, 3))
        faces[hi].append(f(1, 2, 6, 5))
        faces['frontAndBack'] += [f(0, 3, 2, 1), f(4, 5, 6, 7)]
types = {'rotorWall': 'wall', 'statorWall': 'wall', 'frontAndBack': 'empty',
         'rotor_ami': 'cyclicAMI; neighbourPatch stator_ami; transform noOrdering',
         'stator_ami': 'cyclicAMI; neighbourPatch rotor_ami; transform noOrdering'}
w('system/blockMeshDict', 'dictionary', 'scale 1;\nvertices\n(\n%s\n);\nblocks\n(\n%s\n);\nedges ();\nboundary\n(\n%s);\n'
  % ('\n'.join('    (%r %r %r)' % p for p in pts), '\n'.join(blocks),
     ''.join('    %s { type %s; faces ( %s ); }\n' % (n, types[n], ' '.join(faces[n])) for n in faces)))
w('system/controlDict', 'dictionary', """application pimpleFoam; startFrom startTime; startTime 0; stopAt endTime;
endTime 0.2; deltaT 0.01; writeControl timeStep; writeInterval 1; writeFormat ascii; writePrecision 17;
writeCompression off; timeFormat general; timePrecision 6; runTimeModifiable no;
""")
w('system/fvSchemes', 'dictionary', """ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) Gauss linear; div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")
w('system/fvSolution', 'dictionary', """solvers
{
    "pcorr.*" { solver %s; preconditioner DIC; tolerance 1e-12; relTol 0; maxIter 5000; }
    "(p|pFinal)" { solver %s; preconditioner DIC; tolerance 1e-12; relTol 0; maxIter 5000; }
    "(U|UFinal)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0; maxIter 5000; }
}
PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; correctPhi yes; pRefCell 0; pRefValue 0; }
""" % (psolver, psolver))
w('constant/dynamicMeshDict', 'dictionary', """dynamicFvMesh dynamicMotionSolverFvMesh;
motionSolverLibs (fvMotionSolvers);
motionSolver solidBody;
cellZone rotor;
solidBodyMotionFunction rotatingMotion;
origin (0 0 0);
axis (0 0 1);
omega %r;
""" % (math.radians(4.0) / 0.01))
w('constant/transportProperties', 'dictionary', 'transportModel Newtonian;\nnu 0.01;\n')
w('constant/turbulenceProperties', 'dictionary', 'simulationType laminar;\n')
ami = 'rotor_ami { type cyclicAMI; } stator_ami { type cyclicAMI; } frontAndBack { type empty; }'
w('0/U', 'volVectorField', 'dimensions [0 1 -1 0 0 0 0];\ninternalField uniform (0 0 0);\nboundaryField { rotorWall '
  '{ type movingWallVelocity; value uniform (0 0 0); } statorWall { type noSlip; } %s }\n' % ami)
w('0/p', 'volScalarField', 'dimensions [0 2 -2 0 0 0 0];\ninternalField uniform 0;\nboundaryField { rotorWall '
  '{ type zeroGradient; } statorWall { type zeroGradient; } %s }\n' % ami)
PY
( cd "$1" && blockMesh > log.blockMesh 2>&1 )
}

O="$W/of"
gen "$O" PBiCGStab || { say "the case meshes" FAIL; echo FAIL; exit 1; }
gen "$W/of_pcg" PCG
( cd "$O" && nice -n 10 pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM on the case"; tail -5 "$O/log"; exit 1; }
( cd "$W/of_pcg" && nice -n 10 pimpleFoam > log 2>&1 )
T=$(cd "$O" && ls -d [0-9]* | grep -E '^[0-9.e+-]+$' | grep -v '^0$' | sort -g | paste -sd,)
n=$(awk '/Solving for p,/ && $15+0 >= 5000' "$W/of_pcg/log" | wc -l)
[ "$n" -gt 0 ] && say "P  premise: OpenFOAM's own PCG leaves $n p solves short at 5,000 iterations on this case" ok \
               || say "P  premise: OpenFOAM's own PCG leaves a p solve short at 5,000 iterations on this case ($n)" FAIL

# run <name> [env...]: brae on a copy of the case as meshed
run()
{
    local e="$W/$1"
    shift
    rm -rf "${e:?}"
    mkdir -p "$e"
    cp -r "$O/0" "$O/constant" "$O/system" "$e/"
    rm -rf "$e/constant/polyMesh/.brae_amgcache"
    ( cd "$e" && env BRAE_SOLVER_DEBUG=1 "$@" "$BIN" -case . > log 2>&1; echo $? > exit.txt )
}
# record <dir>: `changes pPcgShort pBiCGStab pBiCGStabShort pcorrShortLeft` from the run's record
record()
{
    python3 - "$1/log" <<'PY'
import re, sys
s = open(sys.argv[1]).read()
m = re.search(r'conformity assessed (\d+) times .*?, a side not conforming at (\d+), changed at (\d+)', s)
p = re.search(r'  p: (\d+) by the PCG with every side conforming, (\d+) of them left short; (\d+) by Jacobi-BiCGStab '
              r'across a non-conforming side, (\d+) of them left short', s)
c = re.search(r'  pcorr: (\d+) by Jacobi-PCG; (\d+) left short .*?; (\d+) left short across a non-conforming side and '
              r'redone with Jacobi-BiCGStab, (\d+) of them short again', s)
if not (m and p and c):
    print('- - - - -')
    sys.exit()
print(m.group(3), p.group(2), p.group(3), p.group(4), int(c.group(2)) + int(c.group(4)))
PY
}
# worst <cmp>: the worst entry, a patch's on the larger of its own scale and its field's internal one (a wall's flux
# is round-off on its own scale: the rotor's wall turns in its own plane)
worst()
{
    python3 - "$1" <<'PY'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
worst = float('inf') if len(rows) != len(lines) or not rows else 0.0
for r in rows:
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[2] != 'internal':
        sc = max(sc, internal.get((r[0], r[1]), 0.0))
    worst = max(worst, d / sc if sc > 0 else (0.0 if d == 0 else float('inf')))
print('%.3e' % worst)
PY
}
# fields <dir>: the worst entry of U p phi over every write
fields()
{
    python3 "$CMP" "$O" "$1" "$T" U p phi > "$1.cmp" 2>&1
    worst "$1.cmp"
}
# flux <dir>: the worst |brae - OpenFOAM| of (sum of phi over both sides of the pair) / (their summed |phi|) over the writes
flux()
{
    python3 - "$O" "$1" ${T//,/ } <<'PY'
import re, sys
of, br = sys.argv[1], sys.argv[2]
def sides(path):
    s = open(path).read()
    out = []
    for patch in ('rotor_ami', 'stator_ami'):
        m = re.search(r'\n\s*%s\s*\{.*?value\s+nonuniform\s+List<scalar>\s*(\d+)\s*\((.*?)\)' % patch, s, re.S)
        out.append([float(x) for x in m.group(2).split()])
    return out
worst = 0.0
for t in sys.argv[3:]:
    imb = []
    for d in (of, br):
        try:
            a, b = sides('%s/%s/phi' % (d, t))
        except Exception:
            print('inf')
            sys.exit()
        imb.append((sum(a) + sum(b)) / (sum(abs(x) for x in a) + sum(abs(x) for x in b)))
    worst = max(worst, abs(imb[1] - imb[0]))
print('%.3e' % worst)
PY
}

run br
read -r chg pshort pbicg pbshort cshort <<< "$(record "$W/br")"
if [ "$(cat "$W/br/exit.txt")" = 0 ] \
   && grep -q "conformity assessed on the start mesh and at every AMI rebuild: every side conforms" "$W/br/log" \
   && grep -q "AMI conformity changed at time .*does not conform" "$W/br/log" && [ "$chg" != - ] && [ "$chg" -gt 0 ]; then
    say "A  the pair conforms on the start mesh and not after a move ($chg changes in the run's record)" ok
else
    say "A  the pair conforms on the start mesh and not after a move ($chg; $(grep -v NOTICE "$W/br/log" | tail -1))" FAIL
fi
[ "$pbicg" != - ] && [ "$pbicg" -gt 0 ] && [ "$pshort" = 0 ] && [ "$pbshort" = 0 ] && [ "$cshort" = 0 ] \
    && say "B  p by Jacobi-BiCGStab across the pair once it turns ($pbicg solves), none left short (p $pshort/$pbshort, pcorr $cshort)" ok \
    || say "B  p by Jacobi-BiCGStab across the pair once it turns ($pbicg solves), none left short (p $pshort/$pbshort, pcorr $cshort)" FAIL
res=$(python3 - "$W/br/log" <<'PY'
import re, sys
s = open(sys.argv[1]).read()
r = re.findall(r'(?:p: Jacobi-BiCGStab|pcorr: the Jacobi-PCG stopped short) across `[^`]*`.*?: (\d+) iterations, final residual '
               r'(\S+), recomputed from the matrix (\S+), tolerance (\S+) relTol', s)
worst = max([float(t) / float(tol) for _, _, t, tol in r] + [0.0])
print(len(r), '%.3e' % worst)
PY
)
read -r nres wres <<< "$res"
[ "$nres" -gt 0 ] && judged "$wres" '<' 1 \
    && say "C  every Jacobi-BiCGStab solve's true residual below its tolerance ($nres solves, worst true/tolerance $wres)" ok \
    || say "C  every Jacobi-BiCGStab solve's true residual below its tolerance ($nres solves, worst true/tolerance $wres)" FAIL
m=$(fields "$W/br")
judged "$m" '<=' "$BOUND" && say "D  every entry of U p phi at every write within $BOUND of OpenFOAM (worst $m)" ok \
                          || say "D  every entry of U p phi at every write within $BOUND of OpenFOAM (worst $m)" FAIL
f=$(flux "$W/br")
judged "$f" '<=' "$BOUND" && say "E  the flux through the pair's two sides, OpenFOAM's at every write within $BOUND (worst $f)" ok \
                          || say "E  the flux through the pair's two sides, OpenFOAM's at every write within $BOUND (worst $f)" FAIL

# restart <dir> [VAR=value...]: brae from its write at 0.1 (where the pair does not conform) to 0.2; prints the worst
# entry at 0.2 against OpenFOAM's, "inf" when the run failed
restart()
{
    local R="$1"
    shift
    rm -rf "$R"
    mkdir -p "$R"
    cp -r "$O/0" "$O/constant" "$O/system" "$R/"
    cp -r "$W/br/0.1" "$R/"
    sed -i 's/startFrom startTime;/startFrom latestTime;/' "$R/system/controlDict"
    ( cd "$R" && env BRAE_SOLVER_DEBUG=1 "$@" "$BIN" -case . > log 2>&1; echo $? > exit.txt )
    python3 "$CMP" "$O" "$R" 0.2 U p phi > "$R.cmp" 2>&1
    [ "$(cat "$R/exit.txt")" = 0 ] && worst "$R.cmp" || echo inf
}
r=$(restart "$W/rs")
judged "${r:-inf}" '<=' "$BOUND" \
    && say "F  brae restarted from its write at 0.1: every entry at 0.2 within $BOUND of OpenFOAM (worst $r)" ok \
    || say "F  brae restarted from its write at 0.1: every entry at 0.2 within $BOUND of OpenFOAM (worst $r)" FAIL
# the hierarchy agglomerated from the restart's stencil, which does not conform, kept when the pair conforms again
rc=$(restart "$W/rs_once" BRAE_CONTROL_AMI_HIERARCHY_ONCE=1)
cshort=$(grep -a -A2 "AMI pressure paths" "$W/rs_once/log" | grep -oE "conforming, [0-9]+ of them left short" | grep -oE "[0-9]+")
what="control HIERARCHY_ONCE: the restart's AMG-PCG on the pair conforming again (${cshort:-?} left short), worst $rc"
if [ -n "$REPORT" ]; then
    say "$what" INFO
elif ! judged "${rc:-inf}" '<=' "$BOUND"; then
    say "$what" ok
else
    say "$what" FAIL
fi

# the control either stops (the PCG's residual grows without bound: on the release, 3.4e+14 after 5,000 iterations of the
# first step's first p solve, then not finite) or runs with no BiCGStab solve and D or E over the bound
run once BRAE_CONTROL_AMI_CONFORMITY_ONCE=1
read -r cchg cpshort cpbicg cpbshort ccshort <<< "$(record "$W/once")"
cm=$(fields "$W/once")
cf=$(flux "$W/once")
cstop=$(grep -m1 -oE "solution diverged[^.]*" "$W/once/log")
what="control CONFORMITY_ONCE: the PCG after the move ($cpbicg by BiCGStab, $cpshort left short), ${cstop:-ran}, D $cm, E $cf"
if [ -n "$REPORT" ]; then
    say "$what" INFO
elif [ "$(cat "$W/once/exit.txt")" != 0 ] && [ -n "$cstop" ]; then
    say "$what" ok
elif [ "$cpbicg" = 0 ] && { ! judged "$cm" '<=' "$BOUND" || ! judged "$cf" '<=' "$BOUND"; }; then
    say "$what" ok
else
    say "$what" FAIL
fi
[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
