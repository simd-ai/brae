#!/usr/bin/env bash
# The wall distance across a coupled pair, and on a moving mesh, against OpenFOAM v2412's own (checkMesh -writeFields
# '(wallDistance)', which is wallDist::New(mesh).y(), meshWave with correctWalls).
#
# WHAT IT HOLDS. Two things OpenFOAM's wallDist does that brae's did not:
#   - the wave crosses a coupled pair: FaceCellWave::handleCyclicPatches and handleAMICyclicPatches (FaceCellWave.C:665-858),
#     at the top of iterate() and at the end of every cellToFace(). brae's stopped at the pair, so a cell took the nearest
#     wall on its own side: on rotatingFanInRoom, whose fan turns inside a cyclicAMI cylinder, y was off on 17,511 of
#     134,820 cells, up to 6x (0.957 where OpenFOAM has 0.159);
#   - on a moving mesh it is recomputed at every motion (wallDist::movePoints, wallDist.C:193-215, updateInterval 1); brae
#     built it once.
#
# THE ARMS. Each compares y cell by cell, relative to OpenFOAM's y in that cell; the quantity a turbulence model reads, and
# the one this change ports (the three-step fields of these cases do not witness it: kOmegaSST's F1 and F2 are 1 in the
# cells it moves, on either distance).
#   Y1  pimpleFoam/RAS/rotatingFanInRoom (cyclicAMI, noOrdering; kOmegaSST), meshed serially as its Allrun.pre does: brae's y
#       at construction against OpenFOAM's on the starting mesh
#   Y2  the same case after one step at its own deltaT: brae's y recomputed after the move against OpenFOAM's on the mesh
#       pimpleFoam wrote at that step (checkMesh -time)
#   Y3  a periodic channel (plain cyclic, translational) with a wall obstacle just upstream of the outlet, built here, SA: a
#       cell near the inlet has its nearest wall across the periodic pair (the obstacle's downstream face)
# CHECKS: max over cells of |y_brae - y_OF|/y_OF <= 1e-10 in each arm. MEASURED (Arrhenius 5970510): Y1 1.8e-13, Y2 4.1e-13,
# Y3 0. Develop 3d2e378e: Y1 5.0 (17,511 cells over), Y2 never recomputed, Y3 2.8 (53 of 728 cells).
# CONTROLS, which must exceed it: BRAE_CONTROL_WALL_DIST_UNCOUPLED=1 on Y1 (5.0) and Y3 (2.8) (the wave stops at the pair, as
# before); BRAE_CONTROL_WALL_DIST_FROZEN=1 on Y2 (y not recomputed after the move, as before: 1.6e-02 on 17,149 cells).
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
BOUND=1e-10
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TROOT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
FAN="$TROOT/incompressible/pimpleFoam/RAS/rotatingFanInRoom"
[ -d "$FAN/system" ] || { echo "SKIP: no rotatingFanInRoom tutorial at $FAN"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_WDC_KEEP:-$(mktemp -d)}
[ -n "${BRAE_WDC_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-96s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

# ycompare <OpenFOAM wallDistance file> <brae stage dump>: "<max rel> <cells over the bound> <cells>"
ycompare()
{
    python3 - "$1" "$2" "$BOUND" <<'EOF'
import re, sys
def internal(path):
    s = open(path).read()
    m = re.search(r'internalField\s+nonuniform\s+List<scalar>\s*\n?(\d+)\s*\(', s)
    n = int(m.group(1))
    body = s[m.end():]
    return [float(v) for v in body[:body.index(')')].split()[:n]]
try:
    o = internal(sys.argv[1])
    lines = open(sys.argv[2]).read().split('\n', 1)
    b = [float(x) for x in lines[1].split()]
except Exception as e:
    print('inf 0 0')
    sys.exit(0)
if len(o) != len(b) or not o:
    print('inf 0 %d' % len(o))
    sys.exit(0)
rel = [abs(x - y) / abs(x) if x != 0 else (0.0 if y == 0 else float('inf')) for x, y in zip(o, b)]
print('%.3e %d %d' % (max(rel), sum(1 for r in rel if r > float(sys.argv[3])), len(o)))
EOF
}
# controlDict: fixed deltaT, <n> steps written at full precision, no function objects
stage_steps()
{
    python3 - "$1" "$2" <<'EOF'
import re, sys
c, n = sys.argv[1], int(sys.argv[2])
p = c + '/system/controlDict'
s = open(p).read()
dt = re.search(r'(?m)^deltaT\s+([^;]+);', s).group(1)
if '\nfunctions' in s:
    i = s.index('\nfunctions')
    j = s.index('{', i)
    d = 0
    for k in range(j, len(s)):
        d += {'{': 1, '}': -1}.get(s[k], 0)
        if d == 0:
            break
    s = s[:i] + s[k + 1:]
for key, v in (('startFrom', 'startTime'), ('startTime', '0'), ('endTime', '%.10g' % (n * float(dt))), ('writeControl', 'timeStep'),
               ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17')):
    s, k = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', s)
    assert k == 1, key
s, k = re.subn(r'(?m)^adjustTimeStep\s[^;]*;', 'adjustTimeStep  no;', s)
if k == 0:
    s += '\nadjustTimeStep  no;\n'
open(p, 'w').write(s)
EOF
}
brrun() { local d=$1 dump=$2; shift 2; ( cd "$d" && env BRAE_DUMP_STAGE="$dump" "$@" "$BIN" -case . > log 2>&1 ); }

# ---- rotatingFanInRoom, meshed serially as Allrun.pre does
F=$W/fan
mkdir -p "$F/constant/triSurface"
cp -r "$FAN/0.orig" "$FAN/constant" "$FAN/system" "$F/"
cp -r "$TROOT/resources/geometry/rotatingFanInRoom/." "$F/constant/triSurface/"
( cd "$F" && surfaceFeatureExtract > log.sfe 2>&1 && blockMesh > log.blockMesh 2>&1 && snappyHexMesh -overwrite > log.snappy 2>&1 \
    && rm -rf 0 && renumberMesh -overwrite > log.renumber 2>&1 && createPatch -overwrite > log.createPatch 2>&1 \
    && cp -r 0.orig 0 && rm -rf 0.orig ) || { echo "FAIL: meshing rotatingFanInRoom"; tail -3 "$F"/log.*; exit 1; }
sed -n '/^    AMI1$/,/^    }$/p' "$F/constant/polyMesh/boundary" | grep -q 'transform *noOrdering;' \
    || { echo "FAIL: rotatingFanInRoom's AMI1 is not 'transform noOrdering' -- the premise moved"; exit 1; }
stage_steps "$F" 1
cp -r "$F" "$W/fan-of"
( cd "$W/fan-of" && checkMesh -writeFields '(wallDistance)' -time 0 > log.y0 2>&1 && nice -n 10 pimpleFoam > log 2>&1 ) \
    || { echo "FAIL: OpenFOAM on rotatingFanInRoom"; tail -5 "$W/fan-of"/log*; exit 1; }
T1=$(cd "$W/fan-of" && ls -d [0-9]* | grep -E '^[0-9.e+-]+$' | grep -v '^0$' | sort -g | head -1)
[ -f "$W/fan-of/$T1/polyMesh/points" ] || { echo "FAIL: pimpleFoam wrote no moved points at $T1 -- the premise moved"; exit 1; }
( cd "$W/fan-of" && checkMesh -writeFields '(wallDistance)' -time "$T1" > log.y1 2>&1 ) \
    || { echo "FAIL: checkMesh at $T1"; tail -5 "$W/fan-of/log.y1"; exit 1; }

# ---- the periodic channel: x in [0, 2] periodic, y in [0, 1], a wall obstacle x in [1.6, 1.9], y in [0, 0.6]
C=$W/chan
mkdir -p "$C/system" "$C/constant" "$C/0"
hdr() { printf 'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       %s;\n    object      %s;\n}\n' "$1" "$2"; }
{ hdr dictionary blockMeshDict; cat <<'EOF'
scale 1;
vertices
(
    (0 0 0) (1.6 0 0) (1.9 0 0) (2 0 0)
    (0 0.6 0) (1.6 0.6 0) (1.9 0.6 0) (2 0.6 0)
    (0 1 0) (1.6 1 0) (1.9 1 0) (2 1 0)
    (0 0 0.1) (1.6 0 0.1) (1.9 0 0.1) (2 0 0.1)
    (0 0.6 0.1) (1.6 0.6 0.1) (1.9 0.6 0.1) (2 0.6 0.1)
    (0 1 0.1) (1.6 1 0.1) (1.9 1 0.1) (2 1 0.1)
);
blocks
(
    hex (0 1 5 4 12 13 17 16) (32 12 1) simpleGrading (1 1 1)
    hex (4 5 9 8 16 17 21 20) (32 8 1) simpleGrading (1 1 1)
    hex (5 6 10 9 17 18 22 21) (6 8 1) simpleGrading (1 1 1)
    hex (2 3 7 6 14 15 19 18) (2 12 1) simpleGrading (1 1 1)
    hex (6 7 11 10 18 19 23 22) (2 8 1) simpleGrading (1 1 1)
);
boundary
(
    inlet  { type cyclic; neighbourPatch outlet; faces ( (0 4 16 12) (4 8 20 16) ); }
    outlet { type cyclic; neighbourPatch inlet;  faces ( (3 15 19 7) (7 19 23 11) ); }
    walls
    {
        type wall;
        faces
        (
            (0 12 13 1) (2 14 15 3)
            (8 9 21 20) (9 10 22 21) (10 11 23 22)
            (1 13 17 5) (5 17 18 6) (6 18 14 2)
        );
    }
    frontAndBack
    {
        type empty;
        faces
        (
            (0 1 5 4) (4 5 9 8) (5 6 10 9) (2 3 7 6) (6 7 11 10)
            (12 16 17 13) (16 20 21 17) (17 21 22 18) (14 18 19 15) (18 22 23 19)
        );
    }
);
EOF
} > "$C/system/blockMeshDict"
{ hdr dictionary controlDict; cat <<'EOF'
application     pimpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         0.01;
deltaT          0.01;
writeControl    timeStep;
writeInterval   1;
writeFormat     ascii;
writePrecision  17;
EOF
} > "$C/system/controlDict"
{ hdr dictionary fvSchemes; cat <<'EOF'
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default none;
    div(phi,U) Gauss upwind;
    div(phi,nuTilda) Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
EOF
} > "$C/system/fvSchemes"
{ hdr dictionary fvSolution; cat <<'EOF'
solvers
{
    "(p|pFinal)" { solver PCG; preconditioner DIC; tolerance 1e-10; relTol 0; }
    "(U|nuTilda)(|Final)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-10; relTol 0; }
}
PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }
EOF
} > "$C/system/fvSolution"
{ hdr dictionary transportProperties; printf 'transportModel  Newtonian;\nnu              1e-05;\n'; } > "$C/constant/transportProperties"
{ hdr dictionary turbulenceProperties; printf 'simulationType  RAS;\nRAS\n{\n    RASModel        SpalartAllmaras;\n    turbulence      on;\n    printCoeffs     on;\n}\n'; } \
    > "$C/constant/turbulenceProperties"
field()   # <name> <class> <internal> <wall entry>
{
    { hdr "$2" "$1"; printf 'dimensions      %s;\ninternalField   uniform %s;\nboundaryField\n{\n' \
        "$(case $1 in U) echo '[0 1 -1 0 0 0 0]';; p) echo '[0 2 -2 0 0 0 0]';; *) echo '[0 2 -1 0 0 0 0]';; esac)" "$3"
      printf '    "(inlet|outlet)" { type cyclic; }\n    walls { %s }\n    frontAndBack { type empty; }\n}\n' "$4"; } > "$C/0/$1"
}
field U volVectorField '(0.1 0 0)' 'type noSlip;'
field p volScalarField 0 'type zeroGradient;'
field nuTilda volScalarField 3e-05 'type fixedValue; value uniform 0;'
field nut volScalarField 0 'type nutUSpaldingWallFunction; value uniform 0;'
( cd "$C" && blockMesh > log.blockMesh 2>&1 && checkMesh -writeFields '(wallDistance)' -time 0 > log.y0 2>&1 ) \
    || { echo "FAIL: meshing the periodic channel"; tail -5 "$C"/log.*; exit 1; }
grep -q 'type *cyclic;' "$C/constant/polyMesh/boundary" || { echo "FAIL: the channel has no cyclic pair"; exit 1; }

# ---- the arms
arm()   # <name> <case> <OpenFOAM wallDistance> <dump file> <description> [env ...]
{
    local name=$1 dir=$2 ofy=$3 dumpf=$4 what=$5
    shift 5
    rm -rf "$dir-$name" "$W/dump-$name"
    cp -r "$dir" "$dir-$name"
    rm -rf "$dir-$name"/0.0* "$dir-$name"/[1-9]*
    brrun "$dir-$name" "$W/dump-$name" "$@" || { echo "      $(grep -v NOTICE "$dir-$name/log" | tail -2 | tr '\n' ' ')"; }
    ycompare "$ofy" "$W/dump-$name/$dumpf"
}
read -r m n c < <(arm Y1 "$F" "$W/fan-of/0/wallDistance" stage_y "")
python3 -c "import sys; sys.exit(0 if float('$m') <= $BOUND else 1)" \
    && say "Y1: rotatingFanInRoom, y at the start, $c cells within $BOUND of OpenFOAM's (worst $m)" PASS \
    || say "Y1: rotatingFanInRoom, y at the start, $c cells within $BOUND of OpenFOAM's (worst $m, $n over)" FAIL
read -r m n c < <(arm Y2 "$F" "$W/fan-of/$T1/wallDistance" stage_y_moved "")
python3 -c "import sys; sys.exit(0 if float('$m') <= $BOUND else 1)" \
    && say "Y2: rotatingFanInRoom, y after the move to $T1, $c cells within $BOUND of OpenFOAM's (worst $m)" PASS \
    || say "Y2: rotatingFanInRoom, y after the move to $T1, $c cells within $BOUND of OpenFOAM's (worst $m, $n over)" FAIL
read -r m n c < <(arm Y3 "$C" "$C/0/wallDistance" stage_y "")
python3 -c "import sys; sys.exit(0 if float('$m') <= $BOUND else 1)" \
    && say "Y3: periodic channel, y, $c cells within $BOUND of OpenFOAM's (worst $m)" PASS \
    || say "Y3: periodic channel, y, $c cells within $BOUND of OpenFOAM's (worst $m, $n over)" FAIL

control()   # <control> <arm> <case> <OpenFOAM wallDistance> <dump file>
{
    local r n c
    read -r r n c < <(arm "$2-$1" "$3" "$4" "$5" "" "BRAE_CONTROL_$1=1")
    # a dump that is missing reads inf, and is no control
    python3 -c "import math, sys; r = float('$r'); sys.exit(0 if r > $BOUND and math.isfinite(r) else 1)" \
        && say "control $1 on $2: y goes red (worst $r, $n cells over)" PASS \
        || say "control $1 on $2: y goes red (worst $r)" FAIL
}
control WALL_DIST_UNCOUPLED Y1 "$F" "$W/fan-of/0/wallDistance" stage_y
control WALL_DIST_FROZEN Y2 "$F" "$W/fan-of/$T1/wallDistance" stage_y_moved
control WALL_DIST_UNCOUPLED Y3 "$C" "$C/0/wallDistance" stage_y

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
