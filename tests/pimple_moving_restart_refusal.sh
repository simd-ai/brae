#!/usr/bin/env bash
# The moving-mesh restarts brae_pimpleFoam still refuses by name, and the static restart it does not.
#
# WHAT IT HOLDS. A velocityComponentLaplacian mesh under Euler restarts from the start time's polyMesh/points and the state
# written beside them (pimple_moving_restart_vs_openfoam), and under backward from a write carrying meshPhi and V0, with U_0
# and Uf_0 together or neither (a run's first write; pimple_backward_moving_vs_openfoam judges both), and under CrankNicolson
# from a write carrying meshPhi, V0, U_0, meshPhiCN_0, ddtCorrDdt0(U) and ddtCorrDdt0(Uf) (every write from the first). The
# rest is refused until validated, each by name:
#   A  a restart whose start carries no polyMesh/points (a write from before brae wrote a moved mesh's points; OpenFOAM would
#      take an earlier time's, or constant/polyMesh's): brae's own write with them removed;
#   B  a backward restart from a write with U_0 but no Uf_0: the case under backward, its second write without Uf_0; B1 and
#      B2, from its first write (neither) and its second (both), run;
#   N  a CrankNicolson 0.9 restart from a write without meshPhiCN_0: its first write with that file removed; N1, from the
#      first write as written, runs;
#   C  a solid body's restart (the case's whole mesh as a solidBody zone, oscillatingLinearMotion): runs (refused by name until
#      pimple_solid_body_restart_vs_openfoam held it);
#   CB the same under backward from a write with U_0 but no Uf_0: refused by name, as on a laplacian-moved mesh (B);
#   CP the solid body with a points0 file, which OpenFOAM transforms in place of constant/polyMesh's points (points0IO):
#      refused by name, in constant/polyMesh from the initial time (CP0) and in the start's polyMesh on a restart (CP1);
#   D  the same case on a static mesh (staticFvMesh, the cone a fixedValue (1 0 0)) restarted from brae's write: runs.
# THE FIXTURE: pimpleFoam/laminar/movingCone (velocityComponentLaplacian), every laplacian and snGrad `uncorrected` (the shipped
# mix of `corrected` with cellMotionU's `uncorrected` is refused by name), two steps written at each, ASCII.
# CONTROL, asserted to run: BRAE_CONTROL_MOVING_RESTART_ALLOWED=1 on A (no refusal: it runs on constant/polyMesh, as before).
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: OpenFOAM not found at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
source "$OFBASHRC" > /dev/null 2>&1
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on the PATH"; exit 77; }
ST=$FOAM_TUTORIALS/incompressible/pimpleFoam/laminar/movingCone
[ -d "$ST" ] || { echo "SKIP: no movingCone tutorial"; exit 77; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT
fail=0
say()   # <text> <PASS|FAIL>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}

stage()   # <dir> <moving|backward|cranknicolson|solid|solidbackward|static>
{
    cp -r "$ST" "$1"
    python3 - "$1" "$2" <<'EOF'
import re, sys
d, kind = sys.argv[1], sys.argv[2]
def sub(path, pat, rep):
    s = open(path).read()
    s2, n = re.subn(pat, rep, s, flags=re.M)
    assert n == 1, (path, pat, n)
    open(path, 'w').write(s2)
p = d + '/system/controlDict'
c = open(p).read()
i = c.find('\nfunctions')
if i >= 0:
    j = c.index('{', i)
    depth = 0
    k = j
    while True:
        depth += {'{': 1, '}': -1}.get(c[k], 0)
        k += 1
        if depth == 0:
            break
    c = c[:i] + '\n' + c[k:]
for key, v in (('endTime', '1e-05'), ('writeInterval', '1'), ('writeFormat', 'ascii'), ('timePrecision', '8')):
    c, n = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', c)
    assert n == 1, key
open(p, 'w').write(c)
fs = d + '/system/fvSchemes'
sub(fs, r'(laplacianSchemes\s*\{\s*default\s+)Gauss linear corrected;', r'\1Gauss linear uncorrected;')
sub(fs, r'(snGradSchemes\s*\{\s*default\s+)corrected;', r'\1uncorrected;')
if kind in ('backward', 'solidbackward'):
    sub(fs, r'(ddtSchemes\s*\{\s*default\s+)Euler;', r'\1backward;')
if kind == 'cranknicolson':
    sub(fs, r'(ddtSchemes\s*\{\s*default\s+)Euler;', r'\1CrankNicolson 0.9;')
if kind in ('solid', 'solidbackward'):
    open(d + '/constant/dynamicMeshDict', 'w').write(
        'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      dynamicMeshDict;\n}\n\n'
        'dynamicFvMesh   dynamicMotionSolverFvMesh;\nmotionSolverLibs (fvMotionSolvers);\nmotionSolver    solidBody;\n'
        'solidBodyCoeffs\n{\n    cellZone        all;\n    solidBodyMotionFunction oscillatingLinearMotion;\n'
        '    oscillatingLinearMotionCoeffs\n    {\n        amplitude       (1e-4 0 0);\n        omega           100;\n    }\n}\n')
    open(d + '/system/topoSetDict', 'w').write(
        'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      topoSetDict;\n}\n\n'
        'actions\n(\n    {\n        name    all;\n        type    cellZoneSet;\n        action  new;\n'
        '        source  boxToCell;\n        box     (-1 -1 -1) (1 1 1);\n    }\n);\n')
if kind == 'static':
    open(d + '/constant/dynamicMeshDict', 'w').write(
        'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      dynamicMeshDict;\n}\n\n'
        'dynamicFvMesh   staticFvMesh;\n')
    sub(d + '/0/U', r'type\s+movingWallVelocity;\s*value\s+\$internalField;', 'type            fixedValue;\n        value           uniform (1 0 0);')
EOF
    [ $? = 0 ] || { echo "FAIL: staging $1"; exit 1; }
    ( cd "$1" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh $1"; exit 1; }
    if [ "$2" = solid ] || [ "$2" = solidbackward ]; then
        ( cd "$1" && topoSet > log.topoSet 2>&1 ) || { echo "FAIL: topoSet $1"; exit 1; }
    fi
}

restartFrom()   # <source case> <time> <dest>: a case holding constant, system and that one time, started from it
{
    rm -rf "$3"
    mkdir -p "$3"
    cp -r "$1/constant" "$1/system" "$1/$2" "$3/"
    sed -i 's/^\(startFrom *\)[^;]*;/\1latestTime;/' "$3/system/controlDict"
}

refused()   # <label> <case> <the refusal's reason>: the run must stop on the moving-restart refusal, naming the reason
{
    local label=$1 c=$2 why=$3
    if ( cd "$c" && timeout 600 "$BIN" -case . > log 2>&1 ); then
        say "$label: refused (it ran)" FAIL
    elif grep -q "a moving mesh restarted from" "$c/log" && grep -qF "$why" "$c/log"; then
        say "$label: refused by name" PASS
    else
        say "$label: refused by name (it stopped on: $(grep -v NOTICE "$c/log" | tail -1 | cut -c1-80))" FAIL
    fi
}

refusedAt()   # <label> <case> <the refusal>: the run must stop on that refusal, writing nothing
{
    local label=$1 c=$2 why=$3
    if ( cd "$c" && timeout 600 "$BIN" -case . > log 2>&1 ); then
        say "$label: refused (it ran)" FAIL
    elif grep -qF "$why" "$c/log" && [ -z "$(cd "$c" && ls -d [0-9]* 2> /dev/null | grep -vx 0 | grep -vx 5e-06)" ]; then
        say "$label: refused by name, nothing written" PASS
    else
        say "$label: refused by name, nothing written (it stopped on: $(grep -v NOTICE "$c/log" | tail -1 | cut -c1-80))" FAIL
    fi
}

ran()   # <label> <case> [env...]: the run must complete
{
    local label=$1 c=$2
    shift 2
    ( cd "$c" && env "$@" timeout 600 "$BIN" -case . > log 2>&1 ) && say "$label: runs" PASS \
        || say "$label: runs ($(grep -v NOTICE "$c/log" | tail -1 | cut -c1-80))" FAIL
}

start()   # <kind> <dir>: stage and run from the initial time, writing 5e-06
{
    stage "$2" "$1"
    ( cd "$2" && timeout 600 "$BIN" -case . > log 2>&1 ) && [ -d "$2/5e-06" ] \
        || { say "S0 ($1): movingCone's initial start runs and writes 5e-06 ($(grep -v NOTICE "$2/log" | tail -1 | cut -c1-80))" FAIL; echo FAIL; exit 1; }
}

M=$W/moving
start moving "$M"
[ -f "$M/5e-06/polyMesh/points" ] || { echo "FAIL: brae's moving write carries no polyMesh/points; the premise moved"; exit 1; }
say "S0: movingCone's initial start runs and writes 5e-06 with its polyMesh/points" PASS
restartFrom "$M" 5e-06 "$W/A"
rm -rf "$W/A/5e-06/polyMesh"
refused "A: a restart whose start has no polyMesh/points" "$W/A" "it has no polyMesh/points"
restartFrom "$M" 5e-06 "$W/Ac"
rm -rf "$W/Ac/5e-06/polyMesh"
ran "control MOVING_RESTART_ALLOWED: A (no refusal: it runs on constant/polyMesh, as before)" "$W/Ac" BRAE_CONTROL_MOVING_RESTART_ALLOWED=1

start backward "$W/backward"
[ -d "$W/backward/1e-05" ] || { echo "FAIL: the backward start wrote no 1e-05"; exit 1; }
restartFrom "$W/backward" 1e-05 "$W/B"
rm -f "$W/B/1e-05/Uf_0" "$W/B/1e-05/Uf_0.gz"
sed -i 's/^\(endTime *\)[^;]*;/\11.5e-05;/' "$W/B/system/controlDict"
refused "B: a backward restart from a write with U_0 but no Uf_0" "$W/B" "a backward restart of a moving mesh from a write without Uf_0"
restartFrom "$W/backward" 5e-06 "$W/B1"
ran "B1: a backward restart from the first write (meshPhi and V0, neither U_0 nor Uf_0)" "$W/B1"
[ -d "$W/B1/1e-05" ] || say "B1: the backward restart wrote 1e-05" FAIL
restartFrom "$W/backward" 1e-05 "$W/B2"
sed -i 's/^\(endTime *\)[^;]*;/\11.5e-05;/' "$W/B2/system/controlDict"
ran "B2: a backward restart from a write carrying meshPhi, V0, U_0 and Uf_0" "$W/B2"
[ -d "$W/B2/1.5e-05" ] || say "B2: the backward restart wrote 1.5e-05" FAIL

start cranknicolson "$W/cn"
for f in meshPhi V0 U_0 meshPhiCN_0 "ddtCorrDdt0(U)" "ddtCorrDdt0(Uf)"; do
    [ -f "$W/cn/5e-06/$f" ] || { echo "FAIL: the CrankNicolson start's first write holds no $f; the premise moved"; exit 1; }
done
restartFrom "$W/cn" 5e-06 "$W/N"
rm -f "$W/N/5e-06/meshPhiCN_0" "$W/N/5e-06/meshPhiCN_0.gz"
refused "N: a CrankNicolson restart from a write without meshPhiCN_0" "$W/N" \
    "a CrankNicolson restart of a moving mesh from a write without meshPhiCN_0"
restartFrom "$W/cn" 5e-06 "$W/N1"
ran "N1: a CrankNicolson restart from the first write (meshPhi, V0, U_0 and its DDt0 fields)" "$W/N1"
[ -d "$W/N1/1e-05" ] || say "N1: the CrankNicolson restart wrote 1e-05" FAIL

start solid "$W/solid"
restartFrom "$W/solid" 5e-06 "$W/C"
ran "C: a solid body's restart from its first write" "$W/C"
[ -d "$W/C/1e-05" ] || say "C: the solid body's restart wrote 1e-05" FAIL
start solidbackward "$W/solidb"
[ -d "$W/solidb/1e-05" ] || { echo "FAIL: the solid body's backward start wrote no 1e-05"; exit 1; }
restartFrom "$W/solidb" 1e-05 "$W/CB"
rm -f "$W/CB/1e-05/Uf_0" "$W/CB/1e-05/Uf_0.gz"
sed -i 's/^\(endTime *\)[^;]*;/\11.5e-05;/' "$W/CB/system/controlDict"
refused "CB: a solid body's backward restart from a write with U_0 but no Uf_0" "$W/CB" \
    "a backward restart of a moving mesh from a write without Uf_0"
stage "$W/CP0" solid
cp "$W/CP0/constant/polyMesh/points" "$W/CP0/constant/polyMesh/points0"
refusedAt "CP0: a solid body with constant/polyMesh/points0" "$W/CP0" "a solid body's motion with a points0 file (constant/polyMesh/points0)"
restartFrom "$W/solid" 5e-06 "$W/CP1"
cp "$W/CP1/5e-06/polyMesh/points" "$W/CP1/5e-06/polyMesh/points0"
refusedAt "CP1: a solid body's restart with 5e-06/polyMesh/points0" "$W/CP1" "a solid body's motion with a points0 file (5e-06/polyMesh/points0)"

S=$W/static
stage "$S" static
( cd "$S" && timeout 600 "$BIN" -case . > log 2>&1 ) || { echo "FAIL: the static case's start ($(grep -v NOTICE "$S/log" | tail -1))"; exit 1; }
restartFrom "$S" 5e-06 "$W/D"
ran "D: the same case on a static mesh restarted from brae's write" "$W/D"

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
