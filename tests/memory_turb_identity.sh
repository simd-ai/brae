#!/usr/bin/env bash
# The turbulence closures (kOmegaSST, kEpsilon) and the scalar transport hand each temporary back at its last read, the only
# path; under the slab stress the run must write the default run's bytes, byte for byte.
#   memory_turb_identity.sh <brae> <pitzDaily|pitzDailySST|pitzDailyT|rhoBox>
# Arms: default; on pitzDailyT default twice (the premise: the case repeats itself here); stress
# (BRAE_MEMX_ALLOC_SPLIT_STRESS=1: every block given back holds 0xff, extents move); reference (optional: BRAE_REFERENCE_BRAE,
# a brae built from an earlier tree, on the same stage; NOT RUN when it is unset). rhoBox is laminar: its energy equation is
# the transport the release reaches.
# CONTROLS, against the default arm, each releasing one buffer before its last read (each must stop or write other bytes);
# they are the premise that the releases run on the case: BRAE_CONTROL_TURB_ASM_EARLY=1 (the transport laplacian's diagonal)
# and BRAE_CONTROL_TURB_RELEASE_EARLY=1 (F1, or epsilon's production; not on the laminar rhoBox).
# Not claimed: that the bytes equal the path these savings replaced: that was checked when they became the only path
# (reference arm on an older build).
set -u
BRAE="${1:?brae binary (the front door)}"
KIND="${2:?pitzDaily, pitzDailySST, pitzDailyT or rhoBox}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
TUT=${BRAE_OF_TUTORIALS:-/usr/lib/openfoam/openfoam2412/tutorials}

[ -x "$BRAE" ] || { echo "SKIP: no brae at $BRAE"; exit 77; }
BRAE="$(cd "$(dirname "$BRAE")" && pwd)/$(basename "$BRAE")"
REF=${BRAE_REFERENCE_BRAE:-}
if [ -n "$REF" ]
then
    [ -x "$REF" ] || { echo "FAIL: BRAE_REFERENCE_BRAE=$REF is not an executable"; exit 1; }
    REF="$(cd "$(dirname "$REF")" && pwd)/$(basename "$REF")"
fi
# the stress arm sets its own variable; every other arm runs without it
unset BRAE_MEMX_ALLOC_SPLIT_STRESS
BIN=$BRAE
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
# edit <controlDict> key value ...: the entries set, the function objects removed
edit()
{
    python3 - "$@" << 'PY'
import re, sys
c = sys.argv[1]; s = open(c).read()
s = re.sub(r'functions\s*\{.*\n\}', 'functions\n{\n}', s, flags=re.S)
kv = sys.argv[2:]
# 17 digits, the round trip of a double: at a tutorial's 6 a byte comparison hides any difference under 1e-06
if c.endswith('controlDict') and 'writePrecision' not in kv[::2]:
    kv += ['writePrecision', '17']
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
    ( cd "$W/$a" && env "$@" timeout 1500 "$BIN" -case . > log.brae 2> err.brae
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

arm "$S" default
[ "$KIND" = pitzDailyT ] && arm "$S" default2
arm "$S" stress BRAE_MEMX_ALLOC_SPLIT_STRESS=1
arm "$S" control-asm BRAE_CONTROL_TURB_ASM_EARLY=1
[ "$KIND" = rhoBox ] || arm "$S" control-rel BRAE_CONTROL_TURB_RELEASE_EARLY=1
if [ -n "$REF" ]
then
    echo "== reference: $REF"
    BIN=$REF
    arm "$S" ref
    BIN=$BRAE
fi
for a in default stress
do
    ran "$a" && say "arm $a runs" ok || say "arm $a runs ($(tail -n 1 "$W/$a/err.brae" | cut -c1-120))" FAIL
done
[ "$fail" = 0 ] || { echo "FAIL: memory_turb_identity $KIND"; exit 1; }

# the premise
if [ "$KIND" = pitzDailyT ]
then
    read -r t n <<< "$(same default default2)"
    [ "$t" -gt 0 ] && [ "$n" = 0 ] && say "PREMISE  the default arm twice: $t files, $n differ" ok \
        || say "PREMISE  the default arm twice: $t files, $n differ (not reproducible here: byte identity cannot be asked)" FAIL
fi

# the gate
read -r t n <<< "$(same default stress)"
[ "$t" -gt 0 ] && [ "$n" = 0 ] && say "stress against default: $t written files, $n differ" ok \
    || say "stress against default: $t written files, $n differ" FAIL
if [ -n "$REF" ]
then
    read -r t n <<< "$(same default ref)"
    what="the reference against default: exit $(cat "$W/ref/exit.txt"), $t written files, $n differ"
    ran ref && [ "$t" -gt 0 ] && [ "$n" = 0 ] && say "$what" ok || say "$what" FAIL
else
    echo "  NOT RUN  the reference arm: BRAE_REFERENCE_BRAE is unset (a brae built from an earlier tree)"
fi
for c in control-asm control-rel
do
    [ -d "$W/$c" ] || continue
    if ran "$c"
    then
        read -r t n <<< "$(same default "$c")"
        [ "$n" != 0 ] && say "CONTROL  $c (a buffer released before its last read): the run ends and $n of $t files differ" ok \
            || say "CONTROL  $c (a buffer released before its last read): the run ends and $n of $t files differ" FAIL
    else
        say "CONTROL  $c (a buffer released before its last read): the run stops (exit $(cat "$W/$c/exit.txt"))" ok
    fi
done
[ "$fail" = 0 ] && { echo "PASS: memory_turb_identity $KIND"; exit 0; }
echo "FAIL: memory_turb_identity $KIND"
exit 1
