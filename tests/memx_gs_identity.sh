#!/usr/bin/env bash
# The device Gauss-Seidel loop's memory switches (BRAE_MEMX_GS_LEAN_LEVELS, BRAE_MEMX_GS_LEAN_NORM) must write what the solver
# wrote without them, byte for byte, on pimpleFoam's pitzDaily with U swept by GaussSeidel and k, epsilon by symGaussSeidel
# (the level set grows its descending walk in place), the device loop pinned (BRAE_GS_HOST_SMOOTHER=0).
#   memx_gs_identity.sh <brae>
# Arms: off (both switches =0, twice), on (the profile), stress (on, BRAE_MEMX_ALLOC_SPLIT_STRESS=1).
# CONTROL: BRAE_CONTROL_GS_LEAN_NORM_SKIP=1 on the on arm: the initial residual left as A psi; the files must differ.
set -u
BRAE="${1:?brae binary (the front door)}"
KIND=pitzDailyT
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
SRC="$TUT/incompressible/pimpleFoam/RAS/pitzDaily"
[ -d "$SRC" ] || { echo "SKIP: no tutorial at $SRC"; exit 77; }
mkdir -p "$S"
cp -r "$SRC/0" "$SRC/constant" "$SRC/system" "$S/"
refine "$S/system/blockMeshDict" 5 || { echo "FAIL: refine"; exit 1; }
( cd "$S" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }
# the refined mesh diverges at its tenth step of 2e-05 (CFL)
edit "$S/system/controlDict" deltaT 2e-06 endTime 2e-05 adjustTimeStep no writeControl timeStep writeInterval 10 purgeWrite 0
# U and UFinal by GaussSeidel, k and epsilon by symGaussSeidel: the case's (U|k|epsilon) entries made explicit
python3 - "$S/system/fvSolution" << 'PY2'
import re, sys
p = sys.argv[1]
s = open(p).read()
ent = re.compile(r'"\(U\|(k\|epsilon[^"]*)\)(Final)?"\s*\{[^{}]*\}')
ms = list(ent.finditer(s))
if len(ms) != 2:
    sys.exit('expected the (U|k|epsilon...) entry and its Final in ' + p)
rest = ms[0].group(1)
new = ('U\n    {\n        solver          smoothSolver;\n        smoother        GaussSeidel;\n        tolerance       1e-05;\n'
       '        relTol          0.1;\n    }\n\n    UFinal\n    {\n        solver          smoothSolver;\n'
       '        smoother        GaussSeidel;\n        tolerance       1e-05;\n        relTol          0;\n    }\n\n'
       '    "(' + rest + ')"\n    {\n        solver          smoothSolver;\n        smoother        symGaussSeidel;\n'
       '        tolerance       1e-05;\n        relTol          0.1;\n    }\n\n    "(' + rest + ')Final"\n    {\n'
       '        solver          smoothSolver;\n        smoother        symGaussSeidel;\n        tolerance       1e-05;\n'
       '        relTol          0;\n    }')
s = s[:ms[0].start()] + new + s[ms[0].end():ms[1].start()] + s[ms[1].end():]
open(p, 'w').write(s)
PY2
cells=$(grep -a -m 1 -o 'nCells: *[0-9]*' "$S/constant/polyMesh/owner" | grep -o '[0-9]*$')
echo "== $KIND: $cells cells"
OFF="BRAE_MEMX_GS_LEAN_LEVELS=0 BRAE_MEMX_GS_LEAN_NORM=0"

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
run()
{
    local a=$1
    shift
    ( cd "$W/$a" && env BRAE_GS_HOST_SMOOTHER=0 "$@" timeout 1500 "$BRAE" -case . > log.brae 2> err.brae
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

# shellcheck disable=SC2086
arm off $OFF
# shellcheck disable=SC2086
arm off2 $OFF
arm on BRAE_MEMX_VERBOSE=1
arm stress BRAE_MEMX_ALLOC_SPLIT_STRESS=1
arm control BRAE_CONTROL_GS_LEAN_NORM_SKIP=1
for a in off off2 on stress
do
    ran "$a" && say "arm $a runs" ok || { say "arm $a runs ($(tail -n 1 "$W/$a/err.brae" | cut -c1-120))" FAIL; }
done
[ "$fail" = 0 ] || { echo "FAIL: memx_gs_identity"; exit 1; }

# the premises: the device loop on U (GaussSeidel) and on k and epsilon (symGaussSeidel); the switches the on arm took, by
# their own lines (BRAE_MEMX_VERBOSE=1), none in the off arm
grep -aq "smoothSolver: device loop for field" "$W/on/log.brae" && ! grep -aq "smoothSolver: host smoother" "$W/on/log.brae" \
    && say "PREMISE  every smoothSolver field takes the device loop" ok \
    || say "PREMISE  every smoothSolver field takes the device loop" FAIL
# brae's pimpleFoam prints one residual line a corrector (Ux Uy ...) and no line a solve: U is solved when that line is there,
# and k and epsilon when kEpsilon's two fields take the device loop after U's two (the 2-D pitzDaily solves no Uz)
nloop=$(grep -ac "smoothSolver: device loop for field" "$W/on/log.brae")
grep -aqE "^ +Ux [0-9]" "$W/on/log.brae" && grep -aq "turbulence=kEpsilon" "$W/on/log.brae" && [ "$nloop" -ge 4 ] \
    && say "PREMISE  U and k are solved ($nloop fields in the device loop)" ok \
    || say "PREMISE  U and k are solved ($nloop fields in the device loop)" FAIL
for v in BRAE_MEMX_GS_LEAN_LEVELS BRAE_MEMX_GS_LEAN_NORM
do
    grep -aq "brae: memx: $v (memory profile single)" "$W/on/log.brae" && ! grep -aq "$v" "$W/off/log.brae" \
        && say "PREMISE  the on arm takes $v; the off arm does not" ok \
        || say "PREMISE  the on arm takes $v; the off arm does not" FAIL
done
read -r t n <<< "$(same off off2)"
[ "$t" -gt 0 ] && [ "$n" = 0 ] && say "PREMISE  the off arm twice: $t files, $n differ" ok \
    || say "PREMISE  the off arm twice: $t files, $n differ (not reproducible here: byte identity cannot be asked)" FAIL

# the gate
for a in on stress
do
    read -r t n <<< "$(same off "$a")"
    [ "$t" -gt 0 ] && [ "$n" = 0 ] && say "$a against off: $t written files, $n differ" ok \
        || say "$a against off: $t written files, $n differ" FAIL
done
if ran control
then
    read -r t n <<< "$(same off control)"
    [ "$n" != 0 ] && say "CONTROL  the initial residual left as A psi: $n of $t files differ" ok \
        || say "CONTROL  the initial residual left as A psi: $n of $t files differ" FAIL
else
    say "CONTROL  the initial residual left as A psi: the run stops (exit $(cat "$W/control/exit.txt"))" ok
fi
[ "$fail" = 0 ] && { echo "PASS: memx_gs_identity"; exit 0; }
echo "FAIL: memx_gs_identity"
exit 1
