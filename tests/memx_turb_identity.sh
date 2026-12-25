#!/usr/bin/env bash
# The turbulence switches of the memory profile (BRAE_MEMX_TURB_RELEASE: the kOmegaSST and kEpsilon closures' temporaries,
# BRAE_MEMX_TURB_ASM: the scalar transport's) hand each temporary back at its last read and must write what the solver wrote
# without them, byte for byte.
#   memx_turb_identity.sh <brae> <pitzDaily|pitzDailySST|pitzDailyT|rhoBox>
# Arms: off (both =0), on (the profile), and two controls that release one buffer before its last read
# (BRAE_CONTROL_TURB_ASM_EARLY=1: the laplacian's diagonal; BRAE_CONTROL_TURB_RELEASE_EARLY=1: F1, or epsilon's production):
# each must stop or write other bytes. rhoBox is laminar: its energy equation is the transport the switch reaches.
set -u
BRAE="${1:?brae binary (the front door)}"
KIND="${2:?pitzDaily, pitzDailySST, pitzDailyT or rhoBox}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
TUT=${BRAE_OF_TUTORIALS:-/usr/lib/openfoam/openfoam2412/tutorials}

[ -x "$BRAE" ] || { echo "SKIP: no brae at $BRAE"; exit 77; }
BRAE="$(cd "$(dirname "$BRAE")" && pwd)/$(basename "$BRAE")"
[ -f "$OFBASHRC" ] || { echo "SKIP: real OpenFOAM not available (its blockMesh stages the case)"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
set --
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v blockMesh > /dev/null 2>&1 || { echo "SKIP: blockMesh not on PATH"; exit 77; }

W=${BRAE_GATE_OUT:-$(mktemp -d)}
mkdir -p "$W"
[ -n "${BRAE_GATE_OUT:-}" ] || trap 'rm -rf "$W"' EXIT
export PYTHONDONTWRITEBYTECODE=1
fail=0
say() { printf '  %-110s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
SWITCHES="BRAE_MEMX_TURB_RELEASE BRAE_MEMX_TURB_ASM"
OFF=()
for s in $SWITCHES
do
    OFF+=("$s=0")
done
# edit <controlDict> key value ...: the entries set, the function objects removed
edit()
{
    python3 - "$@" << 'PY'
import re, sys
c = sys.argv[1]; s = open(c).read()
s = re.sub(r'functions\s*\{.*\n\}', 'functions\n{\n}', s, flags=re.S)
kv = sys.argv[2:]
for key, value in zip(kv[::2], kv[1::2]):
    s, n = re.subn(r'(?m)^%s\s+[^;]*;' % key, '%-15s %s;' % (key, value), s)
    if n == 0:
        s += '\n%-15s %s;\n' % (key, value)
open(c, 'w').write(s)
PY
}
# refine <blockMeshDict> <k>: every block's cell counts times k (the third only where it is more than one)
refine()
{
    python3 - "$1" "$2" << 'PY'
import re, sys
p, k = sys.argv[1], int(sys.argv[2])
s = open(p).read()
def sub(m):
    n = [int(x) for x in m.group(2).split()]
    n = [n[0]*k, n[1]*k, n[2]*k if n[2] > 1 else 1]
    return m.group(1) + '(%d %d %d)' % tuple(n)
s, c = re.subn(r'(hex\s*\([^)]*\)\s*(?:\w+\s*)?)\(\s*(\d+\s+\d+\s+\d+)\s*\)', sub, s)
if c == 0:
    sys.exit('refine: no block in ' + p)
open(p, 'w').write(s)
PY
}
residuals_off()
{
    python3 - "$1" << 'PY'
import re, sys
p = sys.argv[1]; s = open(p).read()
open(p, 'w').write(re.sub(r'residualControl\s*\{[^}]*\}', 'residualControl\n    {\n    }', s, flags=re.S))
PY
}
# arm <stage> <name> [NAME=VALUE ...]: a copy of the stage run through the front door; its exit code in <arm>/exit.txt
arm()
{
    local st=$1 a=$2
    shift 2
    rm -rf "${W:?}/$a"
    cp -r "$st" "$W/$a"
    rm -f "$W/$a"/constant/polyMesh/.brae_*
    ( cd "$W/$a" && env "$@" timeout 1500 "$BRAE" -case . > log.brae 2> err.brae
      echo $? > exit.txt )
}
timedirs()
{
    find "$1" -maxdepth 1 -mindepth 1 -type d -regextype posix-extended -regex '.*/[0-9][0-9.eE+-]*' ! -name 0 -printf '%f\n' \
        | sort -g | tr '\n' ' '
}
# same <a> <b>: every file of every written time directory of a, byte for byte in b; prints "<files> <differing>"
same()
{
    local t=0 n=0 d f
    for d in $(timedirs "$W/$1")
    do
        for f in $(cd "$W/$1/$d" && find . -type f | LC_ALL=C sort)
        do
            t=$((t + 1))
            cmp -s "$W/$1/$d/$f" "$W/$2/$d/$f" || n=$((n + 1))
        done
    done
    [ "$(timedirs "$W/$1")" = "$(timedirs "$W/$2")" ] || n=$((n + 1))
    echo "$t $n"
}
ran() { [ "$(cat "$W/$1/exit.txt" 2> /dev/null)" = 0 ]; }
said() { grep -aq -- "$2" "$W/$1/log.brae" "$W/$1/err.brae"; }
stage_pitz()
{
    local S=$1 SRC=$2 k=$3
    [ -d "$SRC" ] || { echo "SKIP: no tutorial at $SRC"; exit 77; }
    rm -rf "$S"
    mkdir -p "$S"
    cp -r "$SRC/0" "$SRC/constant" "$SRC/system" "$S/"
    [ "$k" -gt 1 ] && { refine "$S/system/blockMeshDict" "$k" || { echo "FAIL: refine"; exit 1; }; }
    ( cd "$S" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh $SRC"; exit 1; }
}


S=$W/stage
case $KIND in
    pitzDaily|pitzDailyT)
        [ "$KIND" = pitzDaily ] && SRC="$TUT/incompressible/simpleFoam/pitzDaily" \
                                || SRC="$TUT/incompressible/pimpleFoam/RAS/pitzDaily"
        # the transient case at 2x and deltaT 5e-06, a tenth of the tutorial's step for the mesh: at 5x and 2e-05 it
        # diverged by its tenth step
        [ "$KIND" = pitzDailyT ] && k=2 || k=5
        stage_pitz "$S" "$SRC" $k
        if [ "$KIND" = pitzDaily ]
        then
            edit "$S/system/controlDict" endTime 20 writeControl timeStep writeInterval 20 purgeWrite 0
            residuals_off "$S/system/fvSolution"
        else
            edit "$S/system/controlDict" deltaT 5e-06 endTime 0.0001 adjustTimeStep no writeControl timeStep \
                 writeInterval 10 purgeWrite 0
        fi
        ;;
    pitzDailySST)
        SRC="$ROOT/validation/pitzDailySST"
        [ -d "$SRC/constant/polyMesh" ] || { echo "SKIP: fixture $SRC missing"; exit 77; }
        rm -rf "$S"
        mkdir -p "$S"
        cp -r "$SRC/0" "$SRC/constant" "$SRC/system" "$S/"
        edit "$S/system/controlDict" endTime 20 writeControl timeStep writeInterval 20 purgeWrite 0
        residuals_off "$S/system/fvSolution"
        ;;
    rhoBox)
        SRC="$ROOT/validation/rhoBox"
        [ -d "$SRC" ] || { echo "SKIP: fixture $SRC missing"; exit 77; }
        rm -rf "$S"
        cp -r "$SRC" "$S"
        rm -rf "$S"/[1-9]* "$S"/log.*
        mkdir -p "$S/0" && cp "$S"/0.orig/* "$S/0/"
        refine "$S/system/blockMeshDict" 16 || { echo "FAIL: refine"; exit 1; }
        ( cd "$S" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }
        edit "$S/system/controlDict" endTime 40 writeControl timeStep writeInterval 40 purgeWrite 0
        residuals_off "$S/system/fvSolution"
        ;;
    *)
        echo "FAIL: no case $KIND"
        exit 1
        ;;
esac
cells=$(grep -a -m 1 -o 'nCells: *[0-9]*' "$S/constant/polyMesh/owner" | grep -o '[0-9]*$')
echo "== $KIND: $cells cells"

arm "$S" off "${OFF[@]}"
[ "$KIND" = pitzDailyT ] && arm "$S" off2 "${OFF[@]}"
arm "$S" on BRAE_MEMX_VERBOSE=1
arm "$S" control-asm BRAE_MEMX_VERBOSE=1 BRAE_CONTROL_TURB_ASM_EARLY=1
[ "$KIND" = rhoBox ] || arm "$S" control-rel BRAE_MEMX_VERBOSE=1 BRAE_CONTROL_TURB_RELEASE_EARLY=1
for a in off on
do
    ran "$a" && say "arm $a runs" ok || say "arm $a runs ($(tail -n 1 "$W/$a/err.brae" | cut -c1-120))" FAIL
done
[ "$fail" = 0 ] || { echo "FAIL: memx_turb_identity $KIND"; exit 1; }

# the premises: each switch says where it acts on the profile's arm, none on the off arm; the laminar case has no closure
ACTS="BRAE_MEMX_TURB_ASM BRAE_MEMX_TURB_RELEASE"
[ "$KIND" = rhoBox ] && ACTS="BRAE_MEMX_TURB_ASM"
for s in $ACTS
do
    if said on "brae: memx: $s (memory profile single):" && ! said off "brae: memx: $s"
    then
        say "PREMISE  $s acts on the profile's arm, not on the off arm" ok
    else
        say "PREMISE  $s acts on the profile's arm, not on the off arm" FAIL
    fi
done
if [ "$KIND" = pitzDailyT ]
then
    read -r t n <<< "$(same off off2)"
    [ "$t" -gt 0 ] && [ "$n" = 0 ] && say "PREMISE  the off arm twice: $t files, $n differ" ok \
        || say "PREMISE  the off arm twice: $t files, $n differ (not reproducible here: byte identity cannot be asked)" FAIL
fi

# the gate
read -r t n <<< "$(same off on)"
[ "$t" -gt 0 ] && [ "$n" = 0 ] && say "on against off: $t written files, $n differ" ok \
    || say "on against off: $t written files, $n differ" FAIL
for c in control-asm control-rel
do
    [ -d "$W/$c" ] || continue
    if ran "$c"
    then
        read -r t n <<< "$(same off "$c")"
        [ "$n" != 0 ] && say "CONTROL  $c (a buffer released before its last read): the run ends and $n of $t files differ" ok \
            || say "CONTROL  $c (a buffer released before its last read): the run ends and $n of $t files differ" FAIL
    else
        say "CONTROL  $c (a buffer released before its last read): the run stops (exit $(cat "$W/$c/exit.txt"))" ok
    fi
done
[ "$fail" = 0 ] && { echo "PASS: memx_turb_identity $KIND"; exit 0; }
echo "FAIL: memx_turb_identity $KIND"
exit 1
