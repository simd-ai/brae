#!/usr/bin/env bash
# The old-level and state savings, the only path wherever the case takes them: the old levels aged by swapping buffers, not by
# a copy; the second old levels and p's prevIter back to the pool after their last reader (not under CrankNicolson, whose ddt0
# recurrence is not covered); the all-zero boundary state arrays nothing writes as views of one zero block; the host heap
# trimmed at the loop's start and after its first step. Under the slab stress the run must write the default run's bytes, byte
# for byte, and a run stopped and restarted from its own write must continue as the continuous run does.
#   memory_oldlevels_identity.sh <brae> <backward|euler|crankNicolson|simple|rhoBox>
# backward, euler and crankNicolson are pimpleFoam's pitzDaily at 2x, two outer correctors and p relaxed, so that the second
# level and prevIter enter every step; 20 steps written at 10 and 20, then restarted from 10. Arms: default, twice (the
# premise: the case repeats itself here); stress (BRAE_MEMX_ALLOC_SPLIT_STRESS=1: every block given back holds 0xff, extents
# move); default and stress restarted; reference (optional: BRAE_REFERENCE_BRAE, a brae built from an earlier tree, on the
# same stage, restarted too; NOT RUN when it is unset). The gate asks stress = default on every written file, stress's restart
# = default's restart, and each restart against its own continuous run at 20 within BOUND on every entry
# (pimple_entry_compare.py), the bound pimple_backward_restart_vs_openfoam.sh holds brae's restart to.
# CONTROLS, against the default arm; they are the premise that each saving's code runs on the case: the second levels taken
# as absent while held (must write other bytes, and its restart must leave the bound), released before their readers (must
# stop by name), prevIter's baseline replaced (must write other bytes: the premise that it matters), a nonzero host write
# through a zero view (refused by name) and a corrupted zero block (stopped by the step's check).
# Not claimed: that the bytes equal the path these savings replaced: that was checked when they became the only path
# (reference arm on an older build).
set -u
BRAE="${1:?brae binary (the front door)}"
KIND="${2:?backward, euler, crankNicolson, simple or rhoBox}"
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
BOUND=1e-8
CMP="$ROOT/tests/pimple_entry_compare.py"
# edit <dict> key value ...: the entries set (added at the end where absent), the function objects removed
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
# transient <stage> <ddt scheme>: the scheme, two outer correctors and p relaxed on every iteration
transient()
{
    python3 - "$1" "$2" << 'PY'
import re, sys
st, scheme = sys.argv[1], sys.argv[2]
p = st + '/system/fvSchemes'; s = open(p).read()
s, n = re.subn(r'ddtSchemes\s*\{[^}]*\}', 'ddtSchemes\n{\n    default         %s;\n}' % scheme, s)
if n != 1:
    sys.exit('transient: fvSchemes has no ddtSchemes')
open(p, 'w').write(s)
p = st + '/system/fvSolution'; s = open(p).read()
s, n = re.subn(r'PIMPLE\s*\{[^}]*\}', 'PIMPLE\n{\n    nOuterCorrectors 2;\n    nCorrectors 2;\n'
               '    nNonOrthogonalCorrectors 0;\n}', s)
if n != 1:
    sys.exit('transient: fvSolution has no PIMPLE')
s = re.sub(r'relaxationFactors\s*\{.*?\n\}', '', s, flags=re.S)
s += '\nrelaxationFactors\n{\n    fields\n    {\n        "p.*" 0.7;\n    }\n}\n'
open(p, 'w').write(s)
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
# same <a> <b> [time]: every file of every written time directory of a (or of the one time), byte for byte in b; prints
# "<files> <differing>"
same()
{
    local t=0 n=0 d f dirs
    dirs=${3:-$(timedirs "$W/$1")}
    for d in $dirs
    do
        [ -d "$W/$2/$d" ] || n=$((n + 1))
        for f in $(cd "$W/$1/$d" && find . -type f | LC_ALL=C sort)
        do
            t=$((t + 1))
            cmp -s "$W/$1/$d/$f" "$W/$2/$d/$f" || n=$((n + 1))
        done
    done
    [ -n "${3:-}" ] || [ "$(timedirs "$W/$1")" = "$(timedirs "$W/$2")" ] || n=$((n + 1))
    echo "$t $n"
}
# restart <stage> <from arm> <name> [NAME=VALUE ...]: the stage with the from arm's first write as its start, run on to the
# same end. The write must be there: a missing one would start the run from 0 and could pass
restart()
{
    local st=$1 from=$2 a=$3 t0
    shift 3
    t0=$(timedirs "$W/$from" | cut -d' ' -f1)
    rm -rf "${W:?}/$a"
    if [ -z "$t0" ] || [ ! -f "$W/$from/$t0/U" ]
    then
        mkdir -p "$W/$a"
        echo 9 > "$W/$a/exit.txt"
        echo "no first write in $from" > "$W/$a/err.brae"
        return
    fi
    cp -r "$st" "$W/$a"
    rm -f "$W/$a"/constant/polyMesh/.brae_*
    cp -r "$W/$from/$t0" "$W/$a/"
    edit "$W/$a/system/controlDict" startFrom latestTime
    ( cd "$W/$a" && env "$@" timeout 1500 "$BIN" -case . > log.brae 2> err.brae
      echo $? > exit.txt )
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
    backward|euler|crankNicolson)
        stage_pitz "$S" "$TUT/incompressible/pimpleFoam/RAS/pitzDaily" 2
        scheme=$KIND
        [ "$KIND" = euler ] && scheme=Euler
        [ "$KIND" = crankNicolson ] && scheme="CrankNicolson 0.9"
        transient "$S" "$scheme" || { echo "FAIL: $KIND stage"; exit 1; }
        # written at 17 digits so a restart reads back the doubles the run held, its time in the directory name
        edit "$S/system/controlDict" deltaT 5e-06 endTime 0.0001 adjustTimeStep no writeControl timeStep \
             writeInterval 10 purgeWrite 0 writePrecision 17 timePrecision 18
        ;;
    simple)
        stage_pitz "$S" "$TUT/incompressible/simpleFoam/pitzDaily" 5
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
transientCase=0
case $KIND in backward|euler|crankNicolson) transientCase=1 ;; esac

arm "$S" default
arm "$S" default2
arm "$S" stress BRAE_MEMX_ALLOC_SPLIT_STRESS=1
arm "$S" control-hostwrite BRAE_CONTROL_STATE_ZERO_HOST_WRITE=1
arm "$S" control-corrupt BRAE_CONTROL_STATE_ZERO_CORRUPT=1
if [ "$transientCase" = 1 ]
then
    restart "$S" default default-r
    restart "$S" stress stress-r BRAE_MEMX_ALLOC_SPLIT_STRESS=1
    arm "$S" control-prev BRAE_CONTROL_P_RELAX_CORRECTOR_BASELINE=1
    if [ "$KIND" = backward ]
    then
        arm "$S" control-unheld BRAE_CONTROL_FIELDS_OLD2_UNHELD=1
        arm "$S" control-early BRAE_CONTROL_FIELDS_RELEASE_EARLY=1
        restart "$S" default control-unheld-r BRAE_CONTROL_FIELDS_OLD2_UNHELD=1
    fi
fi
if [ -n "$REF" ]
then
    echo "== reference: $REF"
    BIN=$REF
    arm "$S" ref
    [ "$transientCase" = 1 ] && restart "$S" ref ref-r
    BIN=$BRAE
fi
for a in default default2 stress
do
    ran "$a" && say "arm $a runs" ok || say "arm $a runs ($(tail -n 1 "$W/$a/err.brae" | cut -c1-120))" FAIL
done
[ "$fail" = 0 ] || { echo "FAIL: memory_oldlevels_identity $KIND"; exit 1; }

# the premise: the default arm repeats itself
read -r t n <<< "$(same default default2)"
[ "$t" -gt 0 ] && [ "$n" = 0 ] && say "PREMISE  the default arm twice: $t files, $n differ" ok \
    || say "PREMISE  the default arm twice: $t files, $n differ (not reproducible here: byte identity cannot be asked)" FAIL

# the gate
read -r t n <<< "$(same default stress)"
[ "$t" -gt 0 ] && [ "$n" = 0 ] && say "stress against default: $t written files, $n differ" ok \
    || say "stress against default: $t written files, $n differ" FAIL
if [ "$transientCase" = 1 ]
then
    for a in default-r stress-r
    do
        ran "$a" && say "arm $a (restarted from its run's first write) runs" ok \
            || say "arm $a (restarted from its run's first write) runs ($(tail -n 1 "$W/$a/err.brae" | cut -c1-120))" FAIL
    done
    last=$(timedirs "$W/default" | awk '{print $NF}')
    first=$(timedirs "$W/default" | awk '{print $1}')
    [ -f "$W/default/$first/U_0" ] || [ "$KIND" = euler ] && say "PREMISE  the first write holds U_0 (or the scheme has none)" ok \
        || say "PREMISE  the first write holds U_0 (or the scheme has none)" FAIL
    read -r t n <<< "$(same stress-r default-r "$last")"
    [ "$t" -gt 0 ] && [ "$n" = 0 ] && say "stress's restart against default's restart at $last: $t files, $n differ" ok \
        || say "stress's restart against default's restart at $last: $t files, $n differ" FAIL
    # worst <a> <b>: the largest entry difference of b against a at the last time, over p U k epsilon nut
    worst()
    {
        python3 "$CMP" "$W/$1" "$W/$2" "$last" p U k epsilon nut 2> /dev/null | awk '/^MAX/ {print $2}'
    }
    within() { python3 -c "import sys; sys.exit(0 if float('$1') <= float('$2') else 1)" 2> /dev/null; }
    for a in default stress
    do
        read -r t n <<< "$(same "$a-r" "$a" "$last")"
        d=$(worst "$a" "$a-r")
        [ -n "$d" ] && within "$d" "$BOUND" && say "$a: the restart against the continuous run at $last: $n of $t files differ, worst $d <= $BOUND" ok \
            || say "$a: the restart against the continuous run at $last: $n of $t files differ, worst ${d:-none} <= $BOUND" FAIL
    done
    if [ "$KIND" = backward ]
    then
        d=$(worst default control-unheld-r)
        ran control-unheld-r && [ -n "$d" ] && ! within "$d" "$BOUND" \
            && say "CONTROL  the restart with the second levels taken as absent: worst $d > $BOUND" ok \
            || say "CONTROL  the restart with the second levels taken as absent: worst ${d:-none} > $BOUND" FAIL
    fi
    if ran control-prev
    then
        read -r t n <<< "$(same default control-prev)"
        [ "$n" != 0 ] && say "PREMISE  prevIter matters here: the corrector's own p as baseline writes $n of $t files otherwise" ok \
            || say "PREMISE  prevIter matters here: the corrector's own p as baseline writes $n of $t files otherwise" FAIL
    else
        say "PREMISE  prevIter matters here (control-prev did not run: $(tail -n 1 "$W/control-prev/err.brae" | cut -c1-80))" FAIL
    fi
fi
if [ -n "$REF" ]
then
    read -r t n <<< "$(same default ref)"
    what="the reference against default: exit $(cat "$W/ref/exit.txt"), $t written files, $n differ"
    ran ref && [ "$t" -gt 0 ] && [ "$n" = 0 ] && say "$what" ok || say "$what" FAIL
    if [ "$transientCase" = 1 ]
    then
        read -r t n <<< "$(same ref-r default-r "$last")"
        what="the reference's restart against default's restart at $last: exit $(cat "$W/ref-r/exit.txt"), $t files, $n differ"
        ran ref-r && [ "$t" -gt 0 ] && [ "$n" = 0 ] && say "$what" ok || say "$what" FAIL
    fi
else
    echo "  NOT RUN  the reference arm: BRAE_REFERENCE_BRAE is unset (a brae built from an earlier tree)"
fi
if [ "$KIND" = backward ]
then
    if ran control-unheld
    then
        read -r t n <<< "$(same default control-unheld)"
        [ "$n" != 0 ] && say "CONTROL  the second levels taken as absent while held: $n of $t files differ" ok \
            || say "CONTROL  the second levels taken as absent while held: $n of $t files differ" FAIL
    else
        say "CONTROL  the second levels taken as absent while held: the run stops (exit $(cat "$W/control-unheld/exit.txt"))" ok
    fi
    ! ran control-early && said control-early "U.oldTime().oldTime() is held this step but is not on the device" \
        && say "CONTROL  the second levels released before their readers: the first reader stops by name" ok \
        || say "CONTROL  the second levels released before their readers: the first reader stops by name" FAIL
fi
! ran control-hostwrite && said control-hostwrite "(a view of the zero state block), a view of another buffer's block (DeviceBuffer::borrow): refused" \
    && say "CONTROL  a nonzero host write through a zero view is refused by name" ok \
    || say "CONTROL  a nonzero host write through a zero view is refused by name" FAIL
! ran control-corrupt && said control-corrupt "brae: 1 entries of the zero block the boundaries' unwritten state arrays view are no longer +0.0" \
    && say "CONTROL  a corrupted zero block stops the run at the step's check" ok \
    || say "CONTROL  a corrupted zero block stops the run at the step's check" FAIL
[ "$fail" = 0 ] && { echo "PASS: memory_oldlevels_identity $KIND"; exit 0; }
echo "FAIL: memory_oldlevels_identity $KIND"
exit 1
