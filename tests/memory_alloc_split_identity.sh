#!/usr/bin/env bash
# The device pool's slabs (src/cuda/device_buffer.cuh: every block of 2 MiB or more carved from a slab, the only path) under
# the slab stress must write what the default run writes, byte for byte: no buffer is read after it is given back and no
# captured graph replays a stale address.
#   memory_alloc_split_identity.sh <brae> <pitzDaily|pitzDailyT|rhoBox|damBreak|corner>
# Arms: default (no stress variable), on pitzDailyT default twice (the premise: the case repeats itself here), stress
# (BRAE_MEMX_ALLOC_SPLIT_STRESS=1: every block given back filled with 0xff, an extent cut from a slab's end on odd steps, so
# a read after release or a stale address changes the bytes), and reference (optional: BRAE_REFERENCE_BRAE, a brae built
# from an earlier tree, on the same stage; NOT RUN when it is unset).
# CONTROLS, against the default arm; they also show the slabs serve the case: BRAE_CONTROL_POOL_SPLIT_SHORT=1 (extents of
# half their request, so buffers overlap) must stop or write other bytes, and on rhoBox alphat left unset under the stress
# (BRAE_CONTROL_THERMO_ALPHAT_UNSET=1) must write other bytes. The stress arm's census counts the blocks it filled.
# Not claimed: that the bytes equal the path these savings replaced: that was checked when they became the only path
# (reference arm on an older build).
set -u
BRAE="${1:?brae binary (the front door)}"
KIND="${2:?pitzDaily, pitzDailyT, rhoBox, damBreak or corner}"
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
[ -f "$OFBASHRC" ] || { echo "SKIP: real OpenFOAM not available (its blockMesh and setFields stage the case)"; exit 77; }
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
say() { printf '  %-96s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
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

S=$W/stage
rm -rf "$S"
case $KIND in
    pitzDaily|pitzDailyT)
        [ "$KIND" = pitzDaily ] && SRC="$TUT/incompressible/simpleFoam/pitzDaily" \
                                || SRC="$TUT/incompressible/pimpleFoam/RAS/pitzDaily"
        [ -d "$SRC" ] || { echo "SKIP: no tutorial at $SRC"; exit 77; }
        mkdir -p "$S"
        cp -r "$SRC/0" "$SRC/constant" "$SRC/system" "$S/"
        refine "$S/system/blockMeshDict" 5 || { echo "FAIL: refine"; exit 1; }
        ( cd "$S" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }
        if [ "$KIND" = pitzDaily ]
        then
            edit "$S/system/controlDict" endTime 20 writeControl timeStep writeInterval 20 purgeWrite 0
            residuals_off "$S/system/fvSolution"
        else
            # 2e-05 diverges at this refinement in every arm (continuity 1e+18 by the ninth step); 5e-06 settles
            edit "$S/system/controlDict" deltaT 5e-06 endTime 5e-05 adjustTimeStep no writeControl timeStep \
                 writeInterval 10 purgeWrite 0
        fi
        ;;
    rhoBox)
        SRC="$ROOT/validation/rhoBox"
        [ -d "$SRC" ] || { echo "SKIP: fixture $SRC missing"; exit 77; }
        cp -r "$SRC" "$S"
        rm -rf "$S"/[1-9]* "$S"/log.*
        mkdir -p "$S/0" && cp "$S"/0.orig/* "$S/0/"
        refine "$S/system/blockMeshDict" 16 || { echo "FAIL: refine"; exit 1; }
        ( cd "$S" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }
        edit "$S/system/controlDict" endTime 40 writeControl timeStep writeInterval 40 purgeWrite 0
        residuals_off "$S/system/fvSolution"
        ;;
    damBreak)
        SRC="$TUT/multiphase/interFoam/laminar/damBreak/damBreak"
        [ -d "$SRC" ] || { echo "SKIP: no damBreak tutorial at $SRC"; exit 77; }
        cp -r "$SRC" "$S"
        rm -rf "$S"/[1-9]* "$S"/log.* "$S/0"
        cp -r "$S/0.orig" "$S/0"
        refine "$S/system/blockMeshDict" 12 || { echo "FAIL: refine"; exit 1; }
        ( cd "$S" && blockMesh > log.blockMesh 2>&1 && setFields > log.setFields 2>&1 ) \
            || { echo "FAIL: blockMesh/setFields"; exit 1; }
        edit "$S/system/controlDict" deltaT 8e-05 endTime 0.0008 adjustTimeStep no writeControl timeStep \
             writeInterval 10 purgeWrite 0
        ;;
    corner)
        RCF="$TUT/compressible/rhoCentralFoam"
        [ -d "$RCF/LadenburgJet60psi/system" ] || { echo "SKIP: no LadenburgJet60psi at $RCF"; exit 77; }
        python3 -c 'import numpy' 2> /dev/null || { echo "SKIP: no numpy"; exit 77; }
        mkdir -p "$S"
        cp -r "$RCF/LadenburgJet60psi/system" "$RCF/LadenburgJet60psi/constant" "$S/"
        python3 "$ROOT/tests/rho_central_3d.py" setup corner_inv "$S" 2 || { echo "FAIL: rho_central_3d.py setup"; exit 1; }
        ( cd "$S" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }
        edit "$S/system/controlDict" deltaT 2e-06 endTime 4e-05 adjustTimeStep no writeControl timeStep \
             writeInterval 20 purgeWrite 0
        ;;
    *)
        echo "FAIL: no case $KIND"
        exit 1
        ;;
esac
cells=$(grep -a -m 1 -o 'nCells: *[0-9]*' "$S/constant/polyMesh/owner" | grep -o '[0-9]*$')
echo "== $KIND: $cells cells"

# arm <name> [NAME=VALUE ...]: a copy of the stage run through the front door ($BIN); its exit code in <arm>/exit.txt
arm()
{
    local a=$1
    shift
    rm -rf "${W:?}/$a"
    cp -r "$S" "$W/$a"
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

arm default
[ "$KIND" = pitzDailyT ] && arm default2
arm stress BRAE_MEMX_ALLOC_SPLIT_STRESS=1 BRAE_POOL_STATS=1
arm control BRAE_CONTROL_POOL_SPLIT_SHORT=1
if [ -n "$REF" ]
then
    echo "== reference: $REF"
    BIN=$REF
    arm ref
    BIN=$BRAE
fi
for a in default stress
do
    ran "$a" && say "arm $a runs" ok || { say "arm $a runs ($(tail -n 1 "$W/$a/err.brae" | cut -c1-120))" FAIL; }
done
[ "$fail" = 0 ] || { echo "FAIL: memory_alloc_split_identity $KIND"; exit 1; }

# the premises
slabs=$(grep -a "^\[pool\] loop end *slabs" "$W/stress/err.brae" | sed -E 's/.*slabs ([0-9]+),.*/\1/')
stress=$(grep -a "^\[pool\] loop end *stress:" "$W/stress/err.brae")
fills=$(echo "$stress" | sed -E 's/.*stress: ([0-9]+) blocks filled.*/\1/')
skipped=$(echo "$stress" | sed -E 's/.* ([0-9]+) fills skipped.*/\1/')
ends=$(echo "$stress" | sed -E 's/.* ([0-9]+) extents cut from.*/\1/')
if [ "$KIND" = corner ]
then
    # the CUDA arm takes every buffer at start-up and gives none back, so no address can move: the stress has nothing to act on
    what="PREMISE  ${slabs:-?} slabs; the run gives no block back (${fills:-?} filled, ${skipped:-?} skipped, ${ends:-?} moved)"
    [ "${slabs:-0}" -gt 0 ] && [ "${fills:-x}" = 0 ] && [ "${skipped:-x}" = 0 ] && [ "${ends:-x}" = 0 ] \
        && say "$what" ok || say "$what" FAIL
else
    what="PREMISE  the slabs serve the case: ${slabs:-?} slabs, ${fills:-?} blocks filled, ${ends:-?} extents cut from the end"
    [ "${slabs:-0}" -gt 0 ] && [ "${fills:-0}" -gt 0 ] && [ "${ends:-0}" -gt 0 ] && say "$what" ok || say "$what" FAIL
fi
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
if ran control
then
    read -r t n <<< "$(same default control)"
    [ "$n" != 0 ] && say "CONTROL  extents of half their request: the run ends and $n of $t files differ" ok \
        || say "CONTROL  extents of half their request: the run ends and $n of $t files differ" FAIL
else
    say "CONTROL  extents of half their request: the run stops (exit $(cat "$W/control/exit.txt"))" ok
fi
# rhoBox is laminar, so nothing writes alphat, which the energy's alphaEff reads: under the stress, alphat left as its
# block held it (the defect this arm found) must write other bytes
if [ "$KIND" = rhoBox ]
then
    arm unset BRAE_MEMX_ALLOC_SPLIT_STRESS=1 BRAE_CONTROL_THERMO_ALPHAT_UNSET=1
    read -r t n <<< "$(same default unset)"
    what="CONTROL  alphat unset under the stress: exit $(cat "$W/unset/exit.txt"), $n of $t files differ"
    { ! ran unset || [ "$n" != 0 ]; } && say "$what" ok || say "$what" FAIL
fi
[ "$fail" = 0 ] && { echo "PASS: memory_alloc_split_identity $KIND"; exit 0; }
echo "FAIL: memory_alloc_split_identity $KIND"
exit 1
