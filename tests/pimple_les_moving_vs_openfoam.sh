#!/usr/bin/env bash
# The LES width and vanDriest's wall distance on a moving mesh, on pimpleFoam's device driver, against OpenFOAM v2412.
#
# WHAT IT HOLDS. OpenFOAM recomputes an LES model's geometric width in LESModel::correct when the mesh is changing
# (cubeRootVolDelta::correct, maxDeltaxyz::correct), and vanDriest's wall distance and nearest wall at every move
# (wallDistAddressing::movePoints, wallDistAddressing.C:481-505; vanDriest's object takes updateInterval 1,
# wallDistAddressing.H:220, whatever the case's wallDist entry) with the geometric width it wraps at its own correct
# (vanDriestDelta::correct). brae computed both once, at the start; DeviceSimpleSolver::refreshLesGeometry now recomputes
# them at each move.
#
# THE CASES, movingCone (pimpleFoam/laminar) as shipped (velocityComponentLaplacian), laplacian and snGrad uncorrected, an
# LES model in place of laminar, every solve tight, six steps, every step written. The cells between the piston and the
# fixed walls are squeezed (the width) and move against the walls (vanDriest's wall distance and nearest wall).
#   MV  Smagorinsky, delta vanDriest around cubeRootVol, nut `calculated`
#   MC  Smagorinsky, delta cubeRootVol deltaCoeff 2 (a width brae holds as a field, not cbrt(V) in its kernels)
#   DD  SpalartAllmarasDES with MC's delta and div(phi,U) Gauss DEShybrid reading it (`delta`): DEShybrid looks the width
#       up in the momentum equation, before LESModel::correct recomputes it on the moved mesh, so it reads the width of the
#       last correction, as brae does (takeLesWidthAfterMove); nut nutUSpaldingWallFunction on the walls
# and on movingCone made 3-D (the wedge's two planes and the axis made symmetryPlanes, the planes 0.2 mm apart, three cells
# across), where a width brae does not hold as a field is read the same way: OpenFOAM recomputes cubeRootVol and IDDESDelta
# (hmax and delta) only in LESModel::correct (cubeRootVolDelta.C:128-134, IDDESDelta.C:194-201), so DEShybrid reads the last
# correction's; brae holds them from one correction to the next (holdDesHybridWidth), where it read cbrt(V) from the moved
# volumes and IDDES's widths as refreshWallDistance rebuilt them at the move:
#   DI  SpalartAllmarasIDDES, IDDESDelta on maxDeltaxyz, DEShybrid reading `delta`
#   DH  the same, DEShybrid reading `hmax`
#   D3  SpalartAllmarasDES, cubeRootVol deltaCoeff 1 (cbrt(V), which brae takes from the volumes), DEShybrid reading `delta`
#
# ARMS, every write, every entry of U p phi nut on the larger of its own and its field's internal scale: brae against
# OpenFOAM v2412 serial within BOUND (MV, MC), BD (DD) or BI (DI, DH, D3). CONTROLS, each judged on the same fields, past
# 10 x the arm's bound:
#   BRAE_CONTROL_LES_GEOMETRY_FROZEN=1       on MV, MC, DD: the start's width and wall distance, as before
#   BRAE_CONTROL_LES_WIDTH_AT_MOVE=1         on DD: the moved width taken at the move, a correction early
#   BRAE_CONTROL_DESHYBRID_WIDTH_AT_MOVE=1   on DI, DH, D3: not held, the moved mesh's, as before
# MEASURED (one GH200 on Arrhenius, OpenFOAM v2412 serial, jobs 6227170 and 6227779): MV 1.9e-09, MC 2.1e-09, each at p
# internal at 1e-05, so BOUND 3e-8 is ten times the worst, rounded up. Develop fee91152: MV 1.0e-02, MC 8.5e-03, both nut
# internal at 3e-05; the control reads the same on each.
#
# DD needs the DEShybrid and wall-function corrections beside this gate's: brae was 1.0e-02 from OpenFOAM on it with the mesh
# held still and 6.1e-02 moving, whatever the width (Arrhenius 6227779, 6227903). MEASURED with them (jobs 6232853, 6232861):
# DD 1.7e-09 (p internal at 1e-05), so BD 2e-8, ten times that, rounded up; LES_GEOMETRY_FROZEN 1.2e-04 and
# LES_WIDTH_AT_MOVE 2.9e-05 on it. MEASURED (job 6233169): DI 2.4e-09, DH 2.1e-09, D3 2.4e-09, each p internal at 1e-05,
# so BI 3e-8; DESHYBRID_WIDTH_AT_MOVE 2.2e-04 (DI), 3.8e-04 (DH), 3.7e-05 (D3), as the code before it reads.
#
# NOT AN ARM: mixerVesselAMI2D's rotor under rotatingMotion, with MV's vanDriest. Its O-grid puts cells midway between the two
# faces of a blade, equidistant to 1 ulp (cells 708, 575, 1151, 396: (d2 - d1)/d1 from 0 to 6e-16), and which face the wave
# records there follows the rounding of the rotated points: brae's are within one ulp of OpenFOAM's (1,024 of 6,720 differ,
# by 6.9e-18 at most, Arrhenius 6227170). y is the same either way; vanDriest's ystar is the face's, so nut in that one cell
# is up to 60 % off (2.2e-02 on nut's scale), while every other cell is within 2e-05, the rotor's level under Euler, and the
# same case with the mesh held still is within 1e-11 (Arrhenius 6227414). The wall distance across a moved cyclicAMI is held
# by tests/pimple_walldist_coupled_vs_openfoam.sh (Y2).
#
# BRAE_LMV_BOUND=report prints every figure and judges none (how the bound is measured); BRAE_LMV_KEEP keeps the work
# directory. Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_LMV_BOUND:-3e-8}
BD=${BRAE_LMV_BOUND:-2e-8}
BI=${BRAE_LMV_BOUND:-3e-8}
FIELDS='U p phi nut'
DDT=Euler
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
ST=$TUT/incompressible/pimpleFoam/laminar/movingCone
[ -d "$ST/system" ] || { echo "SKIP: no movingCone tutorial at $ST"; exit 77; }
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
# <label> <bound> <staged case> <control>...: OpenFOAM, brae, and brae under each control (BRAE_CONTROL_<control>=1)
arm()
{
    local lab=$1 bnd=$2 c=$3 k=0 ctl
    shift 3
    cp -r "$c" "$c.of"
    ofrun "$c.of"
    cp -r "$c" "$c.b"
    brrun "$c.b" || say "$lab: brae runs ($(grep -v NOTICE "$c.b/log" | tail -1 | cut -c1-120))" FAIL
    judge "$lab: brae against OpenFOAM, six steps" "$bnd" "$c.of" "$c.b"
    for ctl in "$@"; do
        k=$((k + 1))
        cp -r "$c" "$c.k$k"
        brrun "$c.k$k" "BRAE_CONTROL_$ctl=1" \
            || say "$lab control $ctl: brae runs ($(grep -v NOTICE "$c.k$k/log" | tail -1 | cut -c1-100))" FAIL
        red "control $ctl on $lab" "$bnd" "$c.of" "$c.k$k"
    done
}

# ---- MV, MC: movingCone ---------------------------------------------------------------------------------------------------
M=$W/m
cp -r "$ST" "$M"
stage "$M" 3e-05 "$DDT" uncorrected || { echo "FAIL: staging movingCone"; exit 1; }
grep -q 'velocityComponentLaplacian' "$M/constant/dynamicMeshDict" || { echo "FAIL: movingCone no longer moves by velocityComponentLaplacian"; exit 1; }
( cd "$M" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: meshing movingCone"; tail -3 "$M/log.blockMesh"; exit 1; }
cp -r "$M" "$W/mv"
les "$W/mv" "$VD"
arm "MV: movingCone, vanDriest" "$BOUND" "$W/mv" LES_GEOMETRY_FROZEN
cp -r "$M" "$W/mc"
les "$W/mc" "$CR"
arm "MC: movingCone, cubeRootVol deltaCoeff 2" "$BOUND" "$W/mc" LES_GEOMETRY_FROZEN

# <case> <model> <delta block> <the field DEShybrid names>: an SA-family LES model with that delta, nutUSpaldingWallFunction on the
# walls, nuTilda 0 with limitedLinear, and div(phi,U) Gauss DEShybrid reading the named width
des()
{
    { hdr turbulenceProperties; printf 'simulationType  LES;\n\nLES\n{\n    LESModel        %s;\n    turbulence      on;\n    printCoeffs     on;\n%s\n}\n' "$2" "$3"; } \
        > "$1/constant/turbulenceProperties"
    python3 - "$1" "$4" <<'EOF' || { echo "FAIL: staging $1"; exit 1; }
import re
import sys
c, field = sys.argv[1], sys.argv[2]
u = open(c + '/0/U').read()
bf = u[u.index('boundaryField'):]
names = re.findall(r'(?m)^    ([A-Za-z0-9_]+)\s*\n\s*\{\s*\n\s*type\s+([A-Za-z]+);', bf)
bnd = open(c + '/constant/polyMesh/boundary').read()
walls = set(re.findall(r'(?m)^    ([A-Za-z0-9_]+)\s*\n\s*\{\s*\n\s*type\s+wall;', bnd))
assert walls == {'movingWall', 'fixedWall'}, walls
constraint = ('wedge', 'empty', 'symmetryPlane', 'symmetry')
def write(name, dims, entries):
    out = []
    for n, t in names:
        out.append('    %s\n    {\n%s\n    }' % (n, entries(n, t)))
    open(c + '/0/' + name, 'w').write(
        'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       volScalarField;\n    object      %s;\n}\n\n'
        'dimensions      %s;\n\ninternalField   uniform 0;\n\nboundaryField\n{\n%s\n}\n' % (name, dims, '\n'.join(out)))
def nut(n, t):
    if t in constraint:
        return '        type            %s;' % t
    if n in walls:
        return '        type            nutUSpaldingWallFunction;\n        value           uniform 0;'
    return '        type            calculated;\n        value           uniform 0;'
def nuTilda(n, t):
    if t in constraint:
        return '        type            %s;' % t
    if t == 'pressureInletOutletVelocity':
        return '        type            inletOutlet;\n        inletValue      uniform 0;\n        value           uniform 0;'
    return '        type            fixedValue;\n        value           uniform 0;'
write('nut', '[0 2 -1 0 0 0 0]', nut)
write('nuTilda', '[0 2 -1 0 0 0 0]', nuTilda)
fs = c + '/system/fvSchemes'
s = open(fs).read()
s, k = re.subn(r'div\(phi,U\)\s+Gauss linear;',
               'div(phi,U)      Gauss DEShybrid linear linearUpwind grad(U) %s 0.65 1 0.028 0 1 1;\n'
               '    div(phi,nuTilda) Gauss limitedLinear 1;' % field, s)
assert k == 1
s += '\nwallDist\n{\n    method          meshWave;\n    nRequired       yes;\n}\n'
open(fs, 'w').write(s)
cd = c + '/system/controlDict'
d = open(cd).read()
assert 'libs' not in d
open(cd, 'w').write(d + '\nlibs            (turbulenceModelSchemes);   // DEShybrid\n')
fv = c + '/system/fvSolution'
t = open(fv).read()
i = t.index('{', t.index('solvers')) + 1
blk = ('\n    nuTilda\n    {\n        solver          smoothSolver;\n        smoother        symGaussSeidel;\n'
       '        tolerance       1e-12;\n        relTol          0;\n        maxIter         5000;\n    }\n'
       '    nuTildaFinal\n    {\n        $nuTilda;\n    }\n')
open(fv, 'w').write(t[:i] + blk + t[i:])
EOF
}
ID='    delta           IDDESDelta;
    IDDESDeltaCoeffs
    {
        hmax            maxDeltaxyz;
        maxDeltaxyzCoeffs
        {
            deltaCoeff      2;
        }
    }'
C1='    delta           cubeRootVol;
    cubeRootVolCoeffs
    {
        deltaCoeff      1;
    }'

# ---- DD: SpalartAllmarasDES, DEShybrid reading a width held as a field -------------------------------------------------
cp -r "$M" "$W/dd"
des "$W/dd" SpalartAllmarasDES "$CR" delta
arm "DD: movingCone, SpalartAllmarasDES, DEShybrid on the width" "$BD" "$W/dd" LES_GEOMETRY_FROZEN LES_WIDTH_AT_MOVE

# ---- P: movingCone made 3-D, DI, DH, D3: DEShybrid on IDDES's widths and on cbrt(V) -------------------------------------
P=$W/p
cp -r "$ST" "$P"
stage "$P" 3e-05 "$DDT" uncorrected || { echo "FAIL: staging the 3-D movingCone"; exit 1; }
python3 - "$P" <<'EOF' || { echo "FAIL: making movingCone 3-D"; exit 1; }
import re
import sys
c = sys.argv[1]
H = 0.1
p = c + '/system/blockMeshDict'
s = open(p).read()
i = s.index('vertices')
j = s.index(');', i)
pts = re.findall(r'\(\s*([-0-9.eE]+)\s+([-0-9.eE]+)\s+([-0-9.eE]+)\s*\)', s[i:j])
assert len(pts) == 20, len(pts)
v = [(x, y, '%g' % (H if float(z) > 0 else -H)) for x, y, z in pts]
v += [(x, y, '%g' % H) for x, y, z in pts[:4]]   # 20-23: the axis' points, apart on the front
s = s[:i] + 'vertices\n(\n' + ''.join('    (%s %s %s)\n' % q for q in v) + s[j:]
def rep(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)
rep('hex (0 1 5 4 0 1 13 12)', 'hex (0 1 5 4 20 21 13 12)')
rep('hex (2 3 7 6 2 3 15 14)', 'hex (2 3 7 6 22 23 15 14)')
s, k = re.subn(r'(\(\s*\d+\s+\d+\s+)1(\s*\)\s*simpleGrading)', r'\g<1>3\g<2>', s)
assert k == 5, k
for a, b in (('(1 5 13 1)', '(1 5 13 21)'), ('(2 2 14 6)', '(2 22 14 6)'), ('(3 7 15 3)', '(3 7 15 23)'),
             ('(0 1 1 0)', '(0 1 21 20)'), ('(2 3 3 2)', '(2 3 23 22)'), ('(0 0 12 4)', '(0 20 12 4)'),
             ('(0 1 13 12)', '(20 21 13 12)'), ('(2 3 15 14)', '(22 23 15 14)')):
    rep(a, b)
s, k = re.subn(r'type\s+wedge;', 'type symmetryPlane;', s)
assert k == 2, k
s, k = re.subn(r'type\s+empty;', 'type symmetryPlane;', s)
assert k == 1, k
s = s.replace('mergeType points;', '')
open(p, 'w').write(s)
import glob
for f in glob.glob(c + '/0/*'):
    t = open(f).read()
    t = re.sub(r'type\s+wedge;', 'type            symmetryPlane;', t)
    t = re.sub(r'type\s+empty;', 'type            symmetryPlane;', t)
    # the axis, whose faces the wedge collapsed (no entry in the tutorial's fields), is a plane of faces here
    assert '\n    axis' not in t, f
    t, k = re.subn(r'(boundaryField\s*\n\{\n)', r'\g<1>    axis\n    {\n        type            symmetryPlane;\n    }\n\n', t)
    assert k == 1, f
    open(f, 'w').write(t)
EOF
( cd "$P" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: meshing the 3-D movingCone"; tail -3 "$P/log.blockMesh"; exit 1; }
( cd "$P" && checkMesh > log.checkMesh 2>&1 ) || { echo "FAIL: checkMesh on the 3-D movingCone"; tail -5 "$P/log.checkMesh"; exit 1; }
grep -q 'Mesh OK' "$P/log.checkMesh" || { echo "FAIL: the 3-D movingCone is not OK"; grep -i -E 'fail|\*\*\*' "$P/log.checkMesh" | head -5; exit 1; }
cp -r "$P" "$W/di"
des "$W/di" SpalartAllmarasIDDES "$ID" delta
arm "DI: movingCone 3-D, SpalartAllmarasIDDES, DEShybrid on IDDESDelta's delta" "$BI" "$W/di" DESHYBRID_WIDTH_AT_MOVE
cp -r "$P" "$W/dh"
des "$W/dh" SpalartAllmarasIDDES "$ID" hmax
arm "DH: movingCone 3-D, SpalartAllmarasIDDES, DEShybrid on hmax" "$BI" "$W/dh" DESHYBRID_WIDTH_AT_MOVE
cp -r "$P" "$W/d3"
des "$W/d3" SpalartAllmarasDES "$C1" delta
arm "D3: movingCone 3-D, SpalartAllmarasDES, cubeRootVol deltaCoeff 1, DEShybrid on it" "$BI" "$W/d3" DESHYBRID_WIDTH_AT_MOVE

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
