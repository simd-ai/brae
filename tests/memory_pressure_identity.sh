#!/usr/bin/env bash
# The pressure AMG-PCG's lean buffers, the only path (pressure_amg_lean.cuh, and the finest rows without their source list
# where the solver does not keep it): the PCG graph on the caller's matrix and source, the work vectors no cycle reads released
# and each residual formed in its product's vector, the face restriction released once the cache is written, and between
# solves the PCG's vectors, and the cycle's values where the solver forms them before every solve, back to the pool. Under the
# slab stress the run must write the default run's bytes, byte for byte, and the same AMG disk cache; a run that reads the cache
# back must write them too.
#   memory_pressure_identity.sh <brae> <pitzDaily|pitzDailyT|rhoBox|damBreak>
# Arms: default (a cold cache written); on pitzDailyT default twice (the premise: the case repeats itself here); warm (the
# default arm's cache read back; not on rhoBox, whose rhoSimpleFoam writes none); stress (BRAE_MEMX_ALLOC_SPLIT_STRESS=1: every
# block given back holds 0xff, extents move); reference (optional: BRAE_REFERENCE_BRAE, a brae built from an earlier tree, on
# the same stage; NOT RUN when it is unset). The default arm's own AMG notice says the finest rows keep no source list, but on
# damBreak: interFoam keeps it (AMGData::fineRowsKeepSource).
# CONTROL, against the default arm, and the premise that the finest rows' fill runs on the case: BRAE_CONTROL_AMG_CSR64_STALE=1
# (the finest rows' values filled once and never again) must stop or write other bytes.
# Not claimed: that the bytes equal the path these savings replaced: that was checked when they became the only path
# (reference arm on an older build).
set -u
BRAE="${1:?brae binary (the front door)}"
KIND="${2:?pitzDaily, pitzDailyT, rhoBox or damBreak}"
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
            # the refined mesh diverges at its tenth step of 2e-05 (CFL)
            edit "$S/system/controlDict" deltaT 2e-06 endTime 2e-05 adjustTimeStep no writeControl timeStep \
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
    *)
        echo "FAIL: no case $KIND"
        exit 1
        ;;
esac
cells=$(grep -a -m 1 -o 'nCells: *[0-9]*' "$S/constant/polyMesh/owner" | grep -o '[0-9]*$')
echo "== $KIND: $cells cells"

# arm <name> [NAME=VALUE ...]: a copy of the stage run through the front door, its caches removed; its exit code in <arm>/exit.txt
arm()
{
    local a=$1
    shift
    rm -rf "${W:?}/$a"
    cp -r "$S" "$W/$a"
    rm -f "$W/$a"/constant/polyMesh/.brae_*
    run "$a" "$@"
}
# rearm <name> <from> [NAME=VALUE ...]: a copy of arm <from>, its caches kept and its written times removed, run again
rearm()
{
    local a=$1 from=$2 t
    shift 2
    rm -rf "${W:?}/$a"
    cp -r "$W/$from" "$W/$a"
    for t in $(timedirs "$W/$a")
    do
        rm -rf "${W:?}/$a/$t"
    done
    run "$a" "$@"
}
run()
{
    local a=$1
    shift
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

# rhoSimpleFoam writes no AMG cache, so it has no warm arm; its arms are asked to write none
cached=1
[ "$KIND" = rhoBox ] && cached=0
# pimpleFoam writes its AMG cache only when asked (gpuPimpleFoam.cu: BRAE_MESH_CACHE), so every pitzDailyT arm asks
ask=""
[ "$KIND" = pitzDailyT ] && ask="BRAE_MESH_CACHE=1"
# every case has its stress arm: rhoBox's laminar alphat, which the stress once found read unset, is zeroed at allocation
# (thermo_types.cuh), and memory_alloc_split_rhobox holds the stress to the default arm's bytes on the same staging
arms="default"
[ "$cached" = 1 ] && arms="$arms warm"
arms="$arms stress"
# shellcheck disable=SC2086
arm default $ask
# shellcheck disable=SC2086
[ "$KIND" = pitzDailyT ] && arm default2 $ask
# shellcheck disable=SC2086
[ "$cached" = 1 ] && rearm warm default $ask
# shellcheck disable=SC2086
arm stress $ask BRAE_MEMX_ALLOC_SPLIT_STRESS=1
# shellcheck disable=SC2086
arm control $ask BRAE_CONTROL_AMG_CSR64_STALE=1
if [ -n "$REF" ]
then
    echo "== reference: $REF"
    BIN=$REF
    # shellcheck disable=SC2086
    arm ref $ask
    BIN=$BRAE
fi
for a in $arms
do
    ran "$a" && say "arm $a runs" ok || { say "arm $a runs ($(tail -n 1 "$W/$a/err.brae" | cut -c1-120))" FAIL; }
done
[ "$fail" = 0 ] || { echo "FAIL: memory_pressure_identity $KIND"; exit 1; }

# the premises: the finest rows' source list as the solver leaves it, by the AMG's own notice; the warm arm's read
if [ "$KIND" = damBreak ]
then
    # interFoam's pressure hierarchies keep it (device_inter_pressure_step.cu, device_inter_pcorr_solve.cu)
    ! grep -aq "without its source list" "$W/default/log.brae" \
        && say "PREMISE  interFoam's finest rows keep their source list (AMGData::fineRowsKeepSource)" ok \
        || say "PREMISE  interFoam's finest rows keep their source list (AMGData::fineRowsKeepSource)" FAIL
else
    grep -aq "finest grid's row layout.*without its source list" "$W/default/log.brae" \
        && say "PREMISE  the default arm's finest rows keep no source list" ok \
        || say "PREMISE  the default arm's finest rows keep no source list" FAIL
fi
if [ "$cached" = 1 ]
then
    grep -aq "AMG hierarchy:.*\(read from\|is read from\)" "$W/warm/log.brae" \
        && say "PREMISE  the warm arm reads the hierarchy from the cache" ok \
        || say "PREMISE  the warm arm reads the hierarchy from the cache" FAIL
fi
if [ "$KIND" = pitzDailyT ]
then
    read -r t n <<< "$(same default default2)"
    [ "$t" -gt 0 ] && [ "$n" = 0 ] && say "PREMISE  the default arm twice: $t files, $n differ" ok \
        || say "PREMISE  the default arm twice: $t files, $n differ (not reproducible here: byte identity cannot be asked)" FAIL
fi

# the gate
for a in ${arms#default }
do
    read -r t n <<< "$(same default "$a")"
    [ "$t" -gt 0 ] && [ "$n" = 0 ] && say "$a against default: $t written files, $n differ" ok \
        || say "$a against default: $t written files, $n differ" FAIL
done
caches=$(cd "$W/default/constant/polyMesh" && ls -A | grep '^\.brae_amgcache' | tr '\n' ' ')
if [ "$cached" = 1 ]
then
    cs=0
    for c in $caches
    do
        cmp -s "$W/default/constant/polyMesh/$c" "$W/stress/constant/polyMesh/$c" || cs=1
    done
    [ -n "$caches" ] && [ "$cs" = 0 ] \
        && say "the AMG caches the stress arm wrote are the default arm's, byte for byte (${caches% })" ok \
        || say "the AMG caches the stress arm wrote are the default arm's, byte for byte ('${caches% }')" FAIL
else
    stresscaches=$(cd "$W/stress/constant/polyMesh" && ls -A | grep '^\.brae_amgcache' | tr '\n' ' ')
    [ -z "$caches" ] && [ -z "$stresscaches" ] \
        && say "no AMG cache written by either arm" ok \
        || say "no AMG cache written by either arm ('${caches% }' / '${stresscaches% }'): ask the cache here" FAIL
fi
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
    [ "$n" != 0 ] && say "CONTROL  the finest rows never filled again: $n of $t files differ" ok \
        || say "CONTROL  the finest rows never filled again: $n of $t files differ" FAIL
else
    say "CONTROL  the finest rows never filled again: the run stops (exit $(cat "$W/control/exit.txt"))" ok
fi
[ "$fail" = 0 ] && { echo "PASS: memory_pressure_identity $KIND"; exit 0; }
echo "FAIL: memory_pressure_identity $KIND"
exit 1
