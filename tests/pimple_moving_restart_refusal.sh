#!/usr/bin/env bash
# A moving mesh is not restarted by brae_pimpleFoam: refused by name, until the moved mesh's state is written and read.
#
# WHAT IT HOLDS. OpenFOAM restarts a moved mesh from the start time's polyMesh/points and the state written beside them (meshPhi,
# V0, Uf and its old level, the motion solver's fields). brae_pimpleFoam reads the mesh from constant/polyMesh and restores none of
# it, so a restart would continue on the original mesh with nothing said. The driver refuses a moving mesh whose start is a
# restart: a time index past 0 (uniform/time), or a start time with its own polyMesh/points.
#
# THE FIXTURE: pimpleFoam/laminar/movingCone (velocityComponentLaplacian), every laplacian and snGrad `uncorrected` (the shipped
# mix of `corrected` with cellMotionU's `uncorrected` is refused by name), two steps written at each, ASCII.
# ARMS:
#   S0  the initial start runs;
#   R1  brae restarted from its own first write: refused, naming the restart (before, it stopped on another message: brae writes
#       no point-motion field, which velocityComponentLaplacian reads at its start);
#   R2  brae restarted from OpenFOAM's first write (which carries polyMesh/points and pointMotionUx): refused -- the case that
#       ran, on constant/polyMesh, with nothing said;
#   R3  the same case on a static mesh (staticFvMesh, the cone a fixedValue (1 0 0)) restarted from brae's write: runs.
# CONTROL, asserted to run: BRAE_CONTROL_MOVING_RESTART_ALLOWED=1 on R2 (no refusal: it runs on the original mesh, as before).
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

stage()   # <dir> <moving|static>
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
if kind == 'static':
    open(d + '/constant/dynamicMeshDict', 'w').write(
        'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      dynamicMeshDict;\n}\n\n'
        'dynamicFvMesh   staticFvMesh;\n')
    sub(d + '/0/U', r'type\s+movingWallVelocity;\s*value\s+\$internalField;', 'type            fixedValue;\n        value           uniform (1 0 0);')
EOF
    [ $? = 0 ] || { echo "FAIL: staging $1"; exit 1; }
    ( cd "$1" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh $1"; exit 1; }
}

restartFrom()   # <source case> <time> <dest>: a case holding constant, system and that one time, started from it
{
    rm -rf "$3"
    mkdir -p "$3"
    cp -r "$1/constant" "$1/system" "$1/$2" "$3/"
    sed -i 's/^\(startFrom *\)[^;]*;/\1latestTime;/' "$3/system/controlDict"
}

M=$W/moving
stage "$M" moving
( cd "$M" && timeout 600 "$BIN" -case . > log 2>&1 ) && [ -d "$M/5e-06" ] \
    && say "S0: movingCone's initial start runs and writes 5e-06" PASS \
    || { say "S0: movingCone's initial start runs ($(grep -v NOTICE "$M/log" | tail -1))" FAIL; echo FAIL; exit 1; }

refused()   # <label> <case> [env...]: the run must stop on the moving-restart refusal
{
    local label=$1 c=$2
    shift 2
    if ( cd "$c" && env "$@" timeout 600 "$BIN" -case . > log 2>&1 ); then
        say "$label: refused (it ran)" FAIL
    elif grep -q "a moving mesh restarted from" "$c/log"; then
        say "$label: refused by name" PASS
    else
        say "$label: refused by name (it stopped on: $(grep -v NOTICE "$c/log" | tail -1 | cut -c1-80))" FAIL
    fi
}

ran()   # <label> <case> [env...]: the run must complete
{
    local label=$1 c=$2
    shift 2
    ( cd "$c" && env "$@" timeout 600 "$BIN" -case . > log 2>&1 ) && say "$label: runs" PASS \
        || say "$label: runs ($(grep -v NOTICE "$c/log" | tail -1 | cut -c1-80))" FAIL
}

restartFrom "$M" 5e-06 "$W/R1"
refused "R1: brae restarted from its own moving-mesh write" "$W/R1"

O=$W/moving-of
rm -rf "$O"
stage "$O" moving
( cd "$O" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM"; tail -5 "$O/log"; exit 1; }
[ -f "$O/5e-06/polyMesh/points" ] || { echo "FAIL: OpenFOAM wrote no 5e-06/polyMesh/points; the premise moved"; exit 1; }
restartFrom "$O" 5e-06 "$W/R2"
refused "R2: brae restarted from OpenFOAM's moving-mesh write (with polyMesh/points)" "$W/R2"
restartFrom "$O" 5e-06 "$W/R2c"
ran "control MOVING_RESTART_ALLOWED: R2 (no refusal: it runs on the original mesh, as before)" "$W/R2c" BRAE_CONTROL_MOVING_RESTART_ALLOWED=1

S=$W/static
stage "$S" static
( cd "$S" && timeout 600 "$BIN" -case . > log 2>&1 ) || { echo "FAIL: the static case's start ($(grep -v NOTICE "$S/log" | tail -1))"; exit 1; }
restartFrom "$S" 5e-06 "$W/R3"
ran "R3: the same case on a static mesh restarted from brae's write" "$W/R3"

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
