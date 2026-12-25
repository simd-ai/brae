#!/usr/bin/env bash
# The pressure AMG-PCG's memory switches (the profile's defaults, pressure_amg_memx.cuh and the finest rows' fill) must write what
# the solver wrote without them, byte for byte, and leave the AMG disk cache byte for byte the same.
#   memx_pressure_identity.sh <brae> <pitzDaily|pitzDailyT|rhoBox|damBreak>
# Arms: off (the five switches =0, a cold cache written), on (the profile, cold), warm (on, the cache read back), stress (on,
# BRAE_MEMX_ALLOC_SPLIT_STRESS=1: addresses move, freed blocks hold 0xff). rhoBox: no warm and no stress arm (see below).
# CONTROL: BRAE_CONTROL_AMG_CSR64_STALE=1 on the on arm: the finest rows' values filled once and never again; the files must differ.
set -u
BRAE="${1:?brae binary (the front door)}"
KIND="${2:?pitzDaily, pitzDailyT, rhoBox or damBreak}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
TUT=${BRAE_OF_TUTORIALS:-/usr/lib/openfoam/openfoam2412/tutorials}

[ -x "$BRAE" ] || { echo "SKIP: no brae at $BRAE"; exit 77; }
BRAE="$(cd "$(dirname "$BRAE")" && pwd)/$(basename "$BRAE")"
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
OFF="BRAE_MEMX_PRESS_FEED=0 BRAE_MEMX_AMG_LEAN_SCRATCH=0 BRAE_MEMX_PAMG_RESIDUAL=0 BRAE_MEMX_PAMG_NO_RESTRICT=0 BRAE_MEMX_PRESS_FINE_SRC=0"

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

# rhoSimpleFoam writes no AMG cache, so it has no warm arm; its arms are asked to write none
cached=1
[ "$KIND" = rhoBox ] && cached=0
# the slab stress alone writes other bytes on rhoBox, switches or not (memx_alloc_split_rhobox)
stressed=1
[ "$KIND" = rhoBox ] && stressed=0
# pimpleFoam writes its AMG cache only when asked (gpuPimpleFoam.cu: BRAE_MESH_CACHE), so every pitzDailyT arm asks
ask=""
[ "$KIND" = pitzDailyT ] && ask="BRAE_MESH_CACHE=1"
arms="off on"
[ "$cached" = 1 ] && arms="$arms warm"
[ "$stressed" = 1 ] && arms="$arms stress"
# shellcheck disable=SC2086
arm off $ask $OFF
[ "$KIND" = pitzDailyT ] && arm off2 $ask $OFF
arm on $ask BRAE_MEMX_VERBOSE=1
[ "$cached" = 1 ] && rearm warm on $ask BRAE_MEMX_VERBOSE=1
[ "$stressed" = 1 ] && arm stress $ask BRAE_MEMX_ALLOC_SPLIT_STRESS=1
arm control $ask BRAE_CONTROL_AMG_CSR64_STALE=1
for a in $arms
do
    ran "$a" && say "arm $a runs" ok || { say "arm $a runs ($(tail -n 1 "$W/$a/err.brae" | cut -c1-120))" FAIL; }
done
[ "$fail" = 0 ] || { echo "FAIL: memx_pressure_identity $KIND"; exit 1; }

# the premises: which switches the on arm took, by their own lines (BRAE_MEMX_VERBOSE=1); none in the off arm
want="BRAE_MEMX_AMG_LEAN_SCRATCH BRAE_MEMX_PAMG_RESIDUAL BRAE_MEMX_PAMG_NO_RESTRICT"
case $KIND in pitzDaily|pitzDailyT|rhoBox) want="$want BRAE_MEMX_PRESS_FEED" ;; esac
for s in $want
do
    grep -aq "brae: memx: $s (memory profile single)" "$W/on/log.brae" && ! grep -aq "$s" "$W/off/log.brae" \
        && say "PREMISE  the on arm takes $s; the off arm does not" ok \
        || say "PREMISE  the on arm takes $s; the off arm does not" FAIL
done
if [ "$KIND" = damBreak ]
then
    # interFoam's table leaves BRAE_MEMX_PRESS_FINE_SRC out (memory_profile_single.cuh)
    ! grep -aq "without its source list" "$W/on/log.brae" \
        && say "PREMISE  interFoam's finest rows keep their source list (BRAE_MEMX_PRESS_FINE_SRC is not in its table)" ok \
        || say "PREMISE  interFoam's finest rows keep their source list (BRAE_MEMX_PRESS_FINE_SRC is not in its table)" FAIL
else
    grep -aq "finest grid's row layout.*without its source list" "$W/on/log.brae" \
        && ! grep -aq "without its source list" "$W/off/log.brae" \
        && say "PREMISE  the on arm's finest rows keep no source list (BRAE_MEMX_PRESS_FINE_SRC); the off arm's do" ok \
        || say "PREMISE  the on arm's finest rows keep no source list (BRAE_MEMX_PRESS_FINE_SRC); the off arm's do" FAIL
fi
if [ "$cached" = 1 ]
then
    grep -aq "AMG hierarchy:.*\(read from\|is read from\)" "$W/warm/log.brae" \
        && say "PREMISE  the warm arm reads the hierarchy from the cache" ok \
        || say "PREMISE  the warm arm reads the hierarchy from the cache" FAIL
fi
[ "$stressed" = 1 ] || echo "  no stress arm on $KIND: the slab stress alone does not write the off arm's bytes here"

if [ "$KIND" = pitzDailyT ]
then
    read -r t n <<< "$(same off off2)"
    [ "$t" -gt 0 ] && [ "$n" = 0 ] && say "PREMISE  the off arm twice: $t files, $n differ" ok \
        || say "PREMISE  the off arm twice: $t files, $n differ (not reproducible here: byte identity cannot be asked)" FAIL
fi

# the gate
for a in ${arms#off }
do
    read -r t n <<< "$(same off "$a")"
    [ "$t" -gt 0 ] && [ "$n" = 0 ] && say "$a against off: $t written files, $n differ" ok \
        || say "$a against off: $t written files, $n differ" FAIL
done
caches=$(cd "$W/off/constant/polyMesh" && ls -A | grep '^\.brae_amgcache' | tr '\n' ' ')
if [ "$cached" = 1 ]
then
    cs=0
    for c in $caches
    do
        cmp -s "$W/off/constant/polyMesh/$c" "$W/on/constant/polyMesh/$c" || cs=1
    done
    [ -n "$caches" ] && [ "$cs" = 0 ] \
        && say "the AMG caches the on arm wrote are the off arm's, byte for byte (${caches% })" ok \
        || say "the AMG caches the on arm wrote are the off arm's, byte for byte ('${caches% }')" FAIL
else
    oncaches=$(cd "$W/on/constant/polyMesh" && ls -A | grep '^\.brae_amgcache' | tr '\n' ' ')
    [ -z "$caches" ] && [ -z "$oncaches" ] \
        && say "no AMG cache written by either arm" ok \
        || say "no AMG cache written by either arm ('${caches% }' / '${oncaches% }'): ask the cache here" FAIL
fi
if ran control
then
    read -r t n <<< "$(same off control)"
    [ "$n" != 0 ] && say "CONTROL  the finest rows never filled again: $n of $t files differ" ok \
        || say "CONTROL  the finest rows never filled again: $n of $t files differ" FAIL
else
    say "CONTROL  the finest rows never filled again: the run stops (exit $(cat "$W/control/exit.txt"))" ok
fi
[ "$fail" = 0 ] && { echo "PASS: memx_pressure_identity $KIND"; exit 0; }
echo "FAIL: memx_pressure_identity $KIND"
exit 1
