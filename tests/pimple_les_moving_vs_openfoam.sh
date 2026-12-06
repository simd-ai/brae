#!/usr/bin/env bash
# The LES width and vanDriest's wall distance on a moving mesh, on pimpleFoam's device driver, against OpenFOAM v2412.
#
# WHAT IT HOLDS. OpenFOAM recomputes an LES model's geometric width in LESModel::correct when the mesh is changing
# (cubeRootVolDelta::correct, maxDeltaxyz::correct), and vanDriest's wall distance at every move (wallDistAddressing::
# movePoints, wallDistAddressing.C:481-505, under wallDist's updateInterval) with the geometric width it wraps at its own
# correct (vanDriestDelta::correct). brae computed both once, at the start (DeviceSimpleSolver::refreshLesGeometry).
#
# THE CASES, built here; LES Smagorinsky, nut `calculated`, every solve tight, six steps, every step written:
#   MV  pimpleFoam/laminar/movingCone as shipped (velocityComponentLaplacian), laplacian and snGrad uncorrected,
#       delta vanDriest around cubeRootVol: the cells between the piston and the fixed walls are squeezed (the width) and
#       move against the fixed walls (the wall distance)
#   MC  the same with delta cubeRootVol, deltaCoeff 2 (a width brae holds as a field, not cbrt(V) in its kernels)
#   RV  pimpleFoam/laminar/mixerVesselAMI2D's rotor under rotatingMotion as shipped, delta vanDriest: rigid cells, but the
#       rotor's near the stator and the stator's near the rotor change their nearest wall as it turns, across the cyclicAMI
#
# ARMS, every write, every entry of U p phi nut on the larger of its own and its field's internal scale: brae against
# OpenFOAM within BOUND (MV, MC) or RBOUND (RV; the cyclicAMI's weights put brae at 1e-6 to 1e-5 of OpenFOAM there).
# CONTROL BRAE_CONTROL_LES_GEOMETRY_FROZEN=1 (the start's width and wall distance, as before) on each, judged on the same
# fields: past 10 x its bound.
# BRAE_LMV_BOUND=report prints every figure and judges none (how the bounds are measured); BRAE_LMV_KEEP keeps the work
# directory. Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, m4, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_LMV_BOUND:-report}
RBOUND=${BRAE_LMV_RBOUND:-report}
[ "$BOUND" = report ] && RBOUND=report
FIELDS='U p phi nut'
DDT=Euler
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
command -v m4 > /dev/null 2>&1 || { echo "SKIP: no m4 (mixerVesselAMI2D's blockMeshDict is an m4 template)"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
TUT=${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}
ST=$TUT/incompressible/pimpleFoam/laminar/movingCone
MX=$TUT/incompressible/pimpleFoam/laminar/mixerVesselAMI2D/mixerVesselAMI2D
[ -d "$ST/system" ] || { echo "SKIP: no movingCone tutorial at $ST"; exit 77; }
[ -d "$MX/system" ] || { echo "SKIP: no mixerVesselAMI2D tutorial at $MX"; exit 77; }
W=${BRAE_LMV_KEEP:-$(mktemp -d)}
[ -n "${BRAE_LMV_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
rm -rf "${W:?}"/*
mkdir -p "$W"
fail=0
say() { printf '  %-104s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
le() { python3 -c "import sys; sys.exit(0 if float('$1') <= float('$2') else 1)"; }
gt() { python3 -c "import sys; sys.exit(0 if float('$1') > float('$2') else 1)"; }
tlist() { (cd "$1" && ls -d [0-9]* 2> /dev/null | grep -vx 0 | sort -g | paste -sd,); }

ofrun() { ( cd "$1" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM in $1"; tail -5 "$1/log"; exit 1; }; }
brrun()   # <case> [VAR=value ...]: 0 when it ran
{
    local d=$1
    shift
    ( cd "$d" && env "$@" timeout 1200 "$BIN" -case . > log 2>&1 )
}
# "<rel> <time> <field> <entry>", the worst entry of <fields> at <times>, a patch's on the larger of its own and its field's
# internal scale; inf when an entry is on one side only or nothing was compared, a field written by neither run skipped
worst()   # <reference case> <case> <times> <fields>
{
    python3 "$CMP" "$1" "$2" "$3" $4 | python3 -c "
import sys
lines = [l for l in sys.stdin if l.strip() and not l.startswith('MAX') and 'missing: reference False other False' not in l]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
worst = (float('inf'), '-', '-', '-') if len(rows) != len(lines) or not rows else (0.0, '-', '-', '-')
if len(rows) != len(lines):
    bad = [l for l in lines if ' rel ' not in l][0].split()
    worst = (float('inf'), bad[0], bad[1], ' '.join(bad[2:]))
for r in rows:
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[2] != 'internal':
        sc = max(sc, internal.get((r[0], r[1]), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    if rel > worst[0]:
        worst = (rel, r[0], r[1], r[2])
print('%.3e %s %s %s' % worst)"
}
judge()   # <label> <bound> <reference case> <case> [<fields>]
{
    local w
    w=$(worst "$3" "$4" "$(tlist "$3")" "${5:-$FIELDS}")
    if [ "$2" = report ]; then say "$1 (worst $w)" INFO; return; fi
    le "${w%% *}" "$2" && say "$1 within $2 (worst $w)" PASS || say "$1 within $2 (worst $w)" FAIL
}
red()   # <label> <arm's bound> <reference case> <case>: a control or premise must move its arm past 10 x the bound
{
    local w
    w=$(worst "$3" "$4" "$(tlist "$3")" "$FIELDS")
    if [ "$2" = report ]; then say "$1 (worst $w)" INFO; return; fi
    gt "${w%% *}" "$(python3 -c "print(10*float('$2'))")" && say "$1 red: worst $w, above 10 x $2" PASS \
        || say "$1 red: worst $w, not above 10 x $2" FAIL
}
hdr() { printf 'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      %s;\n}\n\n' "$1"; }
# <case> <steps or end time> <ddt entry> [uncorrected]: controlDict written every step at full precision, no function objects,
# a fixed deltaT; fvSolution every solve tight; the ddt entry set; with `uncorrected`, the laplacian and snGrad defaults too
stage()
{
    python3 - "$1" "$2" "$3" "${4:-}" <<'EOF'
import re
import sys
c, end, ddt, unc = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
p = c + '/system/controlDict'
s = open(p).read()
if '\nfunctions' in s:
    i = s.index('\nfunctions')
    j = s.index('{', i)
    d = 0
    for k in range(j, len(s)):
        d += {'{': 1, '}': -1}.get(s[k], 0)
        if d == 0:
            break
    s = s[:i] + s[k + 1:]
if end.startswith('x'):
    end = '%.10g' % (int(end[1:]) * float(re.search(r'(?m)^deltaT\s+([^;]+);', s).group(1)))
for key, v in (('startFrom', 'startTime'), ('startTime', '0'), ('endTime', end), ('writeControl', 'timeStep'),
               ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17'), ('timePrecision', '10'),
               ('adjustTimeStep', 'no')):
    s, k = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', s)
    if k == 0:
        s += '\n%s %s;\n' % (key.ljust(15), v)
open(p, 'w').write(s)
f = c + '/system/fvSolution'
t = open(f).read()
i = t.index('solvers')
j = t.index('PIMPLE')
blk = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', t[i:j])
blk = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', blk)
blk = re.sub(r'(\bsolver\s+[^;]+;)', r'\g<1>\n        maxIter         5000;', blk)
open(f, 'w').write(t[:i] + blk + t[j:])
f = c + '/system/fvSchemes'
t = open(f).read()
t, k = re.subn(r'(ddtSchemes\s*\{[^}]*?\bdefault\s+)[^;]+;', r'\g<1>' + ddt + ';', t)
assert k == 1
if unc:
    t, k = re.subn(r'(laplacianSchemes\s*\{[^}]*?\bdefault\s+)Gauss linear corrected;', r'\g<1>Gauss linear uncorrected;', t)
    assert k == 1
    t, k = re.subn(r'(snGradSchemes\s*\{[^}]*?\bdefault\s+)corrected;', r'\g<1>uncorrected;', t)
    assert k == 1
open(f, 'w').write(t)
EOF
}
# <case> <delta block>: LES Smagorinsky with that delta, nut calculated (wedge, empty and cyclicAMI patches as the case's)
les()
{
    { hdr turbulenceProperties; printf 'simulationType  LES;\n\nLES\n{\n    LESModel        Smagorinsky;\n    turbulence      on;\n    printCoeffs     on;\n%s\n}\n' "$2"; } \
        > "$1/constant/turbulenceProperties"
    python3 - "$1" <<'EOF' || { echo "FAIL: writing nut in $1"; exit 1; }
import re
import sys
c = sys.argv[1]
u = open(c + '/0/U').read()
bf = u[u.index('boundaryField'):]
names = re.findall(r'(?m)^    ([A-Za-z0-9_]+)\s*\n\s*\{\s*\n\s*type\s+([A-Za-z]+);', bf)
assert names, 'no patches read from 0/U'
out = []
for n, t in names:
    if t in ('wedge', 'empty', 'cyclicAMI', 'cyclic', 'symmetryPlane', 'symmetry'):
        out.append('    %s\n    {\n        type            %s;\n    }' % (n, t))
    else:
        out.append('    %s\n    {\n        type            calculated;\n        value           uniform 0;\n    }' % n)
open(c + '/0/nut', 'w').write(
    'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       volScalarField;\n    object      nut;\n}\n\n'
    'dimensions      [0 2 -1 0 0 0 0];\n\ninternalField   uniform 0;\n\nboundaryField\n{\n%s\n}\n' % '\n'.join(out))
EOF
}
VD='    delta           vanDriest;
    vanDriestCoeffs
    {
        delta           cubeRootVol;
        cubeRootVolCoeffs
        {
            deltaCoeff      1;
        }
        kappa           0.41;
        Aplus           26;
        Cdelta          0.158;
        calcInterval    1;
    }'
CR='    delta           cubeRootVol;
    cubeRootVolCoeffs
    {
        deltaCoeff      2;
    }'
# <label> <bound> <staged case>: OpenFOAM, brae and the control on it
arm()
{
    local lab=$1 bnd=$2 c=$3
    cp -r "$c" "$c.of"
    ofrun "$c.of"
    cp -r "$c" "$c.b"
    brrun "$c.b" || say "$lab: brae runs ($(grep -v NOTICE "$c.b/log" | tail -1 | cut -c1-120))" FAIL
    judge "$lab: brae against OpenFOAM, six steps" "$bnd" "$c.of" "$c.b"
    cp -r "$c" "$c.k"
    brrun "$c.k" BRAE_CONTROL_LES_GEOMETRY_FROZEN=1 || say "$lab control: brae runs ($(grep -v NOTICE "$c.k/log" | tail -1 | cut -c1-100))" FAIL
    red "control LES_GEOMETRY_FROZEN on $lab" "$bnd" "$c.of" "$c.k"
}

# ---- MV, MC: movingCone ---------------------------------------------------------------------------------------------------
M=$W/m
cp -r "$ST" "$M"
stage "$M" 3e-05 "$DDT" uncorrected || { echo "FAIL: staging movingCone"; exit 1; }
grep -q 'velocityComponentLaplacian' "$M/constant/dynamicMeshDict" || { echo "FAIL: movingCone no longer moves by velocityComponentLaplacian"; exit 1; }
( cd "$M" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: meshing movingCone"; tail -3 "$M/log.blockMesh"; exit 1; }
cp -r "$M" "$W/mv"
les "$W/mv" "$VD"
arm "MV: movingCone, vanDriest" "$BOUND" "$W/mv"
cp -r "$M" "$W/mc"
les "$W/mc" "$CR"
arm "MC: movingCone, cubeRootVol deltaCoeff 2" "$BOUND" "$W/mc"

# ---- RV: mixerVesselAMI2D's rotor -----------------------------------------------------------------------------------------
R=$W/r
cp -r "$MX" "$R"
( cd "$R" && m4 system/blockMeshDict.m4 > system/blockMeshDict && blockMesh > log.blockMesh 2>&1 && topoSet > log.topoSet 2>&1 \
    && cp -r 0.orig 0 && rm -rf 0.orig ) || { echo "FAIL: meshing mixerVesselAMI2D"; tail -3 "$R"/log.*; exit 1; }
grep -q 'solidBodyMotionFunction *rotatingMotion;' "$R/constant/dynamicMeshDict" \
    || { echo "FAIL: mixerVesselAMI2D's rotor is no longer under rotatingMotion"; exit 1; }
stage "$R" x6 "$DDT" || { echo "FAIL: staging RV"; exit 1; }
cp -r "$R" "$W/rv"
les "$W/rv" "$VD"
arm "RV: mixerVesselAMI2D's rotor, vanDriest" "$RBOUND" "$W/rv"

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
