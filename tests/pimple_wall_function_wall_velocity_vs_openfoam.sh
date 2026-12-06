#!/usr/bin/env bash
# Velocity wall functions on a wall that moves, on pimpleFoam's device driver, against OpenFOAM v2412.
#
# WHAT IT HOLDS. nutUSpaldingWallFunction, nutUBlendedWallFunction and nutUWallFunction take the wall cell's velocity relative
# to the wall, mag(Uw.patchInternalField() - Uw), and |snGrad(U)| from the same difference
# (nutUSpaldingWallFunctionFvPatchScalarField.C:52-53, 126-127). brae's device kernels took |U_cell|, a wall at rest
# (device_kepsilon.cu, magRelativeToWall): a lid, a moving ground or a mesh-moving wall took the cell's absolute velocity.
# And their y, turbulenceModel::y_ (nearWallDist), is recalculated at the turbulence correction whenever the mesh is changing
# (turbulenceModel.C:92-98); brae built it once while the patches' deltaCoeffs followed the move (refreshWallData).
# nutUBlendedWallFunction takes the TANGENTIAL part of that difference, `Up -= n*(n & Up)` (C:93-94); brae took the whole of
# it, a wall at rest or not, which only the cells where the flow turns into a wall see: the cavity's corners.
# And the first step's momentum equation reads nut's patch values as turbulence->validate() made them before the time loop,
# on the walls' velocities and the mesh as read; brae made them at that first assembly, after the first move.
#
# THE CASES, every solve tight, six steps, every step written:
#   SCS  pisoFoam/RAS/cavity under pimpleFoam (PISO renamed PIMPLE, one outer corrector), its lid a fixedValue (1 0 0) wall on a
#        static mesh, div(phi,U) Gauss linear in place of CoBlended, SpalartAllmaras with nuTilda 1e-5, the walls'
#        nut nutUSpaldingWallFunction
#   SCB  the same under the tutorial's kEpsilon, the walls' nut nutUBlendedWallFunction
#   SCU  the same under kEpsilon, nutUWallFunction
#   SM   pimpleFoam/laminar/movingCone as shipped (velocityComponentLaplacian), laplacian and snGrad uncorrected,
#        kOmegaSST (k 3.75e-3, omega 37.5, wall functions on the walls), the walls' nut nutUSpaldingWallFunction: the
#        piston's face is a movingWallVelocity wall. kOmegaSST, not SpalartAllmaras: under SpalartAllmaras movingCone's
#        nuTilda is 4.0e-03 from OpenFOAM after one step whatever the wall function (Arrhenius 6228508; docs/roadmap.md),
#        while kOmegaSST's transport on it agrees to 2e-09 (tests/pimple_moving_mesh_motion_vs_openfoam.sh)
#
# ARMS, every write, every entry of U p phi nut on the larger of its own and its field's internal scale: brae against
# OpenFOAM v2412 serial within BOUND. CONTROLS, judged on the same fields, past 10 x BOUND:
#   BRAE_CONTROL_WALL_FUNCTION_WALL_AT_REST=1   on each arm: |U_cell|, as before
#   BRAE_CONTROL_WALL_FUNCTION_Y_STALE=1        on SM: the start's y, as before
#   BRAE_CONTROL_BLENDED_NORMAL_KEPT=1          on SCB: the whole difference in the blended law, as before
#   BRAE_CONTROL_NUT_BOUNDARY_AT_FIRST_ASSEMBLY=1 on SM: the run's first wall nut made at the first assembly, after the
#                                               first move, where OpenFOAM's validate() makes it before (gpuPimpleFoam.cu)
# BRAE_WFV_BOUND=report prints every figure and judges none (how the bound is measured); BRAE_WFV_KEEP keeps the work
# directory. Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_WFV_BOUND:-report}
FIELDS='U p phi nut'
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
TUT=${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}
CV=$TUT/incompressible/pisoFoam/RAS/cavity
ST=$TUT/incompressible/pimpleFoam/laminar/movingCone
[ -d "$CV/system" ] || { echo "SKIP: no pisoFoam/RAS/cavity tutorial at $CV"; exit 77; }
[ -d "$ST/system" ] || { echo "SKIP: no movingCone tutorial at $ST"; exit 77; }
W=${BRAE_WFV_KEEP:-$(mktemp -d)}
[ -n "${BRAE_WFV_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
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
# <case> <RAS model> <wall nut type> [nuTilda internal]: the model, the walls' nut, and for SpalartAllmaras nuTilda's start
ras()
{
    python3 - "$1" "$2" "$3" "${4:-}" <<'EOF' || { echo "FAIL: staging $1"; exit 1; }
import re
import sys
c, model, wallnut, nt = sys.argv[1:5]
p = c + '/constant/turbulenceProperties'
s = open(p).read()
if 'simulationType' in s and 'RAS' not in s.split('simulationType', 1)[1].split(';', 1)[0]:
    s = re.sub(r'(?m)^simulationType\s+\w+;', 'simulationType  RAS;', s)
    s += '\nRAS\n{\n    RASModel        %s;\n    turbulence      on;\n    printCoeffs     on;\n}\n' % model
else:
    s, k = re.subn(r'RASModel\s+\w+;', 'RASModel        %s;' % model, s)
    assert k == 1
open(p, 'w').write(s)
bnd = open(c + '/constant/polyMesh/boundary').read()
walls = set(re.findall(r'(?m)^    ([A-Za-z0-9_]+)\s*\n\s*\{\s*\n\s*type\s+wall;', bnd))
assert walls, 'no wall patch'
u = open(c + '/0/U').read()
names = re.findall(r'(?m)^    ([A-Za-z0-9_]+)\s*\n\s*\{\s*\n\s*type\s+([A-Za-z]+);', u[u.index('boundaryField'):])
assert names
def write(name, entries, internal):
    out = ['    %s\n    {\n%s\n    }' % (n, entries(n, t)) for n, t in names]
    open(c + '/0/' + name, 'w').write(
        'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       volScalarField;\n    object      %s;\n}\n\n'
        'dimensions      [0 2 -1 0 0 0 0];\n\ninternalField   uniform %s;\n\nboundaryField\n{\n%s\n}\n'
        % (name, internal, '\n'.join(out)))
def nut(n, t):
    if t in ('empty', 'wedge'):
        return '        type            %s;' % t
    if n in walls:
        return '        type            %s;\n        value           uniform 0;' % wallnut
    return '        type            calculated;\n        value           uniform 0;'
write('nut', nut, '0')
if model == 'SpalartAllmaras':
    def nuTilda(n, t):
        if t in ('empty', 'wedge'):
            return '        type            %s;' % t
        if t == 'pressureInletOutletVelocity':
            return '        type            inletOutlet;\n        inletValue      uniform 0;\n        value           uniform 0;'
        return '        type            fixedValue;\n        value           uniform 0;'
    write('nuTilda', nuTilda, nt)
    fs = c + '/system/fvSchemes'
    t = open(fs).read()
    if 'div(phi,nuTilda)' not in t:
        t, k = re.subn(r'(div\(phi,U\)[^;]*;)', r'\1\n    div(phi,nuTilda) Gauss limitedLinear 1;', t)
        assert k == 1
    if 'wallDist' not in t:
        t += '\nwallDist\n{\n    method          meshWave;\n}\n'
    open(fs, 'w').write(t)
    fv = c + '/system/fvSolution'
    t = open(fv).read()
    if 'nuTilda' not in t:
        i = t.index('{', t.index('solvers')) + 1
        t = t[:i] + ('\n    "nuTilda.*"\n    {\n        solver          smoothSolver;\n        smoother        symGaussSeidel;\n'
                     '        tolerance       1e-12;\n        relTol          0;\n        maxIter         5000;\n    }\n') + t[i:]
    open(fv, 'w').write(t)
if model == 'kOmegaSST':
    def kw(wallType):
        def entries(n, t):
            if t in ('empty', 'wedge'):
                return '        type            %s;' % t
            if n in walls:
                return '        type            %s;\n        value           $internalField;' % wallType
            if t == 'pressureInletOutletVelocity':
                return ('        type            inletOutlet;\n        inletValue      $internalField;\n'
                        '        value           $internalField;')
            return '        type            zeroGradient;'
        return entries
    for name, dims, internal, wallType in (('k', '[0 2 -2 0 0 0 0]', '3.75e-3', 'kqRWallFunction'),
                                           ('omega', '[0 0 -1 0 0 0 0]', '37.5', 'omegaWallFunction')):
        write(name, kw(wallType), internal)
        f = c + '/0/' + name
        body = open(f).read()
        open(f, 'w').write(body.replace('[0 2 -1 0 0 0 0]', dims))
    fs = c + '/system/fvSchemes'
    t = open(fs).read()
    if 'div(phi,k)' not in t:
        t, k = re.subn(r'(div\(phi,U\)[^;]*;)', r'\1\n    div(phi,k)      Gauss limitedLinear 1;\n    div(phi,omega)  Gauss limitedLinear 1;', t)
        assert k == 1
    if 'wallDist' not in t:
        t += '\nwallDist\n{\n    method          meshWave;\n}\n'
    open(fs, 'w').write(t)
    fv = c + '/system/fvSolution'
    t = open(fv).read()
    if '(k|omega)' not in t:
        i = t.index('{', t.index('solvers')) + 1
        t = t[:i] + ('\n    "(k|omega).*"\n    {\n        solver          smoothSolver;\n        smoother        symGaussSeidel;\n'
                     '        tolerance       1e-12;\n        relTol          0;\n        maxIter         5000;\n    }\n') + t[i:]
    open(fv, 'w').write(t)
EOF
}
# <label> <staged case>: OpenFOAM, brae and the control on it
arm()
{
    local lab=$1 c=$2
    cp -r "$c" "$c.of"
    ofrun "$c.of"
    cp -r "$c" "$c.b"
    brrun "$c.b" || say "$lab: brae runs ($(grep -v NOTICE "$c.b/log" | tail -1 | cut -c1-120))" FAIL
    [ "$(tlist "$c.b")" = "$(tlist "$c.of")" ] || say "$lab: brae wrote $(tlist "$c.b"), OpenFOAM $(tlist "$c.of")" FAIL
    judge "$lab: brae against OpenFOAM, six steps" "$BOUND" "$c.of" "$c.b"
    cp -r "$c" "$c.k"
    brrun "$c.k" BRAE_CONTROL_WALL_FUNCTION_WALL_AT_REST=1 \
        || say "$lab control: brae runs ($(grep -v NOTICE "$c.k/log" | tail -1 | cut -c1-100))" FAIL
    red "control WALL_FUNCTION_WALL_AT_REST on $lab" "$BOUND" "$c.of" "$c.k"
}

# ---- SC: the RAS cavity's lid --------------------------------------------------------------------------------------------
C=$W/c
cp -r "$CV" "$C"
rm -rf "$C/0"
cp -r "$C/0.orig" "$C/0"
grep -q 'value *uniform (1 0 0);' "$C/0/U" || { echo "FAIL: the cavity's lid is no longer (1 0 0)"; exit 1; }
python3 - "$C" <<'EOF' || { echo "FAIL: staging the cavity"; exit 1; }
import re
import sys
c = sys.argv[1]
f = c + '/system/fvSolution'
t = open(f).read()
t, k = re.subn(r'(?m)^PISO\b', 'PIMPLE', t)
assert k == 1
t, k = re.subn(r'(PIMPLE\s*\{)', r'\1\n    nOuterCorrectors 1;', t)
assert k == 1
t, k = re.subn(r'"\(U\|k\|epsilon\|omega\|R\|nuTilda\)"', '"(U|k|epsilon|omega|R|nuTilda)(Final)?"', t)
assert k == 1
open(f, 'w').write(t)
s = c + '/system/fvSchemes'
t = open(s).read()
t, k = re.subn(r'div\(phi,U\)\s+Gauss CoBlended[^;]*;', 'div(phi,U)      Gauss linear;', t)
assert k == 1
open(s, 'w').write(t)
EOF
stage "$C" x6 Euler || { echo "FAIL: staging the cavity"; exit 1; }
( cd "$C" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: meshing the cavity"; tail -3 "$C/log.blockMesh"; exit 1; }
cp -r "$C" "$W/scs"
ras "$W/scs" SpalartAllmaras nutUSpaldingWallFunction 1e-05
arm "SCS: the cavity's lid, SpalartAllmaras, nutUSpaldingWallFunction" "$W/scs"
cp -r "$C" "$W/scb"
ras "$W/scb" kEpsilon nutUBlendedWallFunction
arm "SCB: the cavity's lid, kEpsilon, nutUBlendedWallFunction" "$W/scb"
cp -r "$W/scb" "$W/scb.n"
brrun "$W/scb.n" BRAE_CONTROL_BLENDED_NORMAL_KEPT=1 \
    || say "SCB control: brae runs ($(grep -v NOTICE "$W/scb.n/log" | tail -1 | cut -c1-100))" FAIL
red "control BLENDED_NORMAL_KEPT on SCB" "$BOUND" "$W/scb.of" "$W/scb.n"
cp -r "$C" "$W/scu"
ras "$W/scu" kEpsilon nutUWallFunction
arm "SCU: the cavity's lid, kEpsilon, nutUWallFunction" "$W/scu"

# ---- SM: movingCone's piston ----------------------------------------------------------------------------------------------
M=$W/m
cp -r "$ST" "$M"
stage "$M" 3e-05 Euler uncorrected || { echo "FAIL: staging movingCone"; exit 1; }
grep -q 'velocityComponentLaplacian' "$M/constant/dynamicMeshDict" || { echo "FAIL: movingCone no longer moves by velocityComponentLaplacian"; exit 1; }
( cd "$M" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: meshing movingCone"; tail -3 "$M/log.blockMesh"; exit 1; }
ras "$M" kOmegaSST nutUSpaldingWallFunction
arm "SM: movingCone's piston, kOmegaSST, nutUSpaldingWallFunction" "$M"
cp -r "$M" "$M.y"
brrun "$M.y" BRAE_CONTROL_WALL_FUNCTION_Y_STALE=1 || say "SM control: brae runs ($(grep -v NOTICE "$M.y/log" | tail -1 | cut -c1-100))" FAIL
red "control WALL_FUNCTION_Y_STALE on SM" "$BOUND" "$M.of" "$M.y"
cp -r "$M" "$M.v"
brrun "$M.v" BRAE_CONTROL_NUT_BOUNDARY_AT_FIRST_ASSEMBLY=1 \
    || say "SM control: brae runs ($(grep -v NOTICE "$M.v/log" | tail -1 | cut -c1-100))" FAIL
red "control NUT_BOUNDARY_AT_FIRST_ASSEMBLY on SM" "$BOUND" "$M.of" "$M.v"

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
