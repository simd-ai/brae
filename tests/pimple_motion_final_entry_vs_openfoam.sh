#!/usr/bin/env bash
# pimpleFoam's mesh motion on PIMPLE's last outer corrector against OpenFOAM v2412: the motion equation is solved on its Final
# solver entry there.
#
# WHAT IT HOLDS. velocityComponentLaplacianFvMotionSolver::solve calls TEqn.solveSegregatedOrCoupled(), whose solverDict() is
# mesh.solverDict(psi.select(mesh.data().isFinalIteration())) (fvMatrix.C:1536-1541). pimpleControl::loop sets finalIteration
# before the loop's body runs mesh.update() (pimpleControl.C:251-254), so a move on the last outer corrector solves
# cellMotionU<c> on cellMotionU<c>Final: every move when nOuterCorrectors is 1, the last one under moveMeshOuterCorrectors.
# brae read cellMotionU<c> alone, so it solved those moves on the other entry's settings and ran where OpenFOAM stops for want
# of the Final entry.
#
# THE CASE. incompressible/pimpleFoam/laminar/movingCone as shipped (Euler, velocityComponentLaplacian, the cone a
# movingWallVelocity), laplacian and snGrad uncorrected, every solve tight (tolerance 1e-12, relTol 0), three steps at deltaT
# 5e-6 written every step at writePrecision 17. The Final entry, where staged, is cellMotionUx's with maxIter 2: a motion
# solved to two PCG iterations is far from the converged one, so the entry chosen shows in every moved face.
#
# THE MEASURE. Every entry of U p phi Uf meshPhi (tests/pimple_entry_compare.py), a patch's on the larger of its own scale and
# its field's internal one, steps 1-3.
#
# ARMS
#   PR  nOuterCorrectors 1 with cellMotionUx alone: OpenFOAM stops naming cellMotionUxFinal (premise), and brae refuses by
#       the same name
#   PW  premise: with nOuterCorrectors 1, OpenFOAM with the two-iteration Final entry against OpenFOAM with a tight one
#       ("cellMotionUx.*") differs past 10 x BOUND, so the case can witness the entry
#   T   nOuterCorrectors 1, "cellMotionUx.*": brae against OpenFOAM
#   F   nOuterCorrectors 1, the two-iteration Final entry: brae against OpenFOAM (every move on the Final entry)
#   FM  nOuterCorrectors 2 with moveMeshOuterCorrectors, the same entries: the first corrector's move on cellMotionUx, the
#       second's on cellMotionUxFinal
#   T, F and FM within BOUND, 3e-8: the worst measured is 2.31e-9 (T, p at step 3; F 1.6e-9, FM 1.1e-10; Arrhenius 6200755),
#   times ten, rounded up.
# CONTROL, a run that completes and must go red past 10 x BOUND:
#   BRAE_CONTROL_MOTION_FINAL_ENTRY_IGNORED=1   F and FM: cellMotionUx's settings on every move
# NOT HELD: a corrector made final by PIMPLE's residualControl (the flag is set from the same criteria, before the move,
# as pimpleControl::loop does; not staged here).
# BRAE_MF_BOUND=report prints every figure and judges none (how the bound above was measured).
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_MF_BOUND:-3e-8}
FIELDS="U p phi Uf meshPhi"
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
ST="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}/incompressible/pimpleFoam/laminar/movingCone"
[ -d "$ST/system" ] || { echo "SKIP: no movingCone tutorial at $ST"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_MF_KEEP:-$(mktemp -d)}
[ -n "${BRAE_MF_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
le() { python3 -c "import sys; sys.exit(0 if float('$1') <= float('$2') else 1)"; }
gt() { python3 -c "import sys; sys.exit(0 if float('$1') > float('$2') else 1)"; }
ofrun() { ( cd "$1" && pimpleFoam > "log.$2" 2>&1 ) || { echo "FAIL: OpenFOAM in $1 ($2)"; tail -5 "$1/log.$2"; exit 1; }; }
brrun()
{
    local d=$1 tag=$2
    shift 2
    ( cd "$d" && env "$@" timeout 1200 "$BIN" -case . > "log.$tag" 2>&1 ) \
        || { echo "FAIL: brae in $d ($tag)"; grep -v NOTICE "$d/log.$tag" | tail -5; exit 1; }
}
tlist() { (cd "$1" && ls -d [0-9]* 2> /dev/null | grep -vx 0 | sort -g | paste -sd,); }
# "<rel> <time> <field> <entry>", the worst entry of FIELDS at <times>, a patch's on the larger of its own and its field's
# internal scale; inf when an entry is on one side only or nothing was compared, a field written by neither run skipped
worst()   # <reference case> <case> <times>
{
    python3 "$CMP" "$1" "$2" "$3" $FIELDS | python3 -c "
import sys
# a field neither run wrote at a time agrees (OpenFOAM writes no meshPhi at a step without a move); on one side only, inf
lines = [l for l in sys.stdin if l.strip() and not l.startswith('MAX') and 'missing: reference False other False' not in l]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
worst = (float('inf'), '-', '-', '-') if len(rows) != len(lines) or not rows else (0.0, '-', '-', '-')
for r in rows:
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[2] != 'internal':
        sc = max(sc, internal.get((r[0], r[1]), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    if rel > worst[0]:
        worst = (rel, r[0], r[1], r[2])
print('%.3e %s %s %s' % worst)"
}
judge()   # <label> <reference case> <case> <times>
{
    local w
    w=$(worst "$2" "$3" "$4")
    if [ "$BOUND" = report ]; then say "$1 (worst $w)" INFO; return; fi
    le "${w%% *}" "$BOUND" && say "$1 within $BOUND (worst $w)" PASS || say "$1 within $BOUND (worst $w)" FAIL
}
red()   # <label> <reference case> <case> <times>: past 10 x BOUND
{
    local w
    w=$(worst "$2" "$3" "$4")
    if [ "$BOUND" = report ]; then say "$1 (worst $w)" INFO; return; fi
    gt "${w%% *}" "$(python3 -c "print(10*float('$BOUND'))")" && say "$1 red: worst $w, above 10 x $BOUND" PASS \
        || say "$1 red: worst $w, not above 10 x $BOUND" FAIL
}

# ---- staging -----------------------------------------------------------------------------------------------------------
mkdir -p "$W/base"
cp -r "$ST/0" "$ST/constant" "$ST/system" "$W/base/"
python3 - "$W/base" <<'EOF' || { echo "FAIL: staging"; exit 1; }
import re, sys
d = sys.argv[1]

def sub(path, pat, rep):
    s = open(path).read()
    s2, n = re.subn(pat, rep, s, flags=re.M)
    assert n == 1, (path, pat)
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
for key, v in (('deltaT', '5e-06'), ('endTime', '1.5e-05'), ('writeControl', 'timeStep'), ('writeInterval', '1'),
               ('writeFormat', 'ascii'), ('writePrecision', '17'), ('timePrecision', '18')):
    c, n = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', c)
    assert n == 1, key
open(p, 'w').write(c)
sub(d + '/system/fvSchemes', r'(laplacianSchemes\s*\{\s*default\s+)Gauss linear corrected;', r'\1Gauss linear uncorrected;')
sub(d + '/system/fvSchemes', r'(snGradSchemes\s*\{\s*default\s+)corrected;', r'\1uncorrected;')
sub(d + '/system/fvSchemes', r'(ddtSchemes\s*\{\s*default\s+)Euler;', r'\1Euler;')
p = d + '/system/fvSolution'
s = open(p).read()
s = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', s)
s = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', s)
open(p, 'w').write(s)
EOF
( cd "$W/base" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }
grep -q -E 'velocityComponentLaplacian' "$W/base/constant/dynamicMeshDict" || { echo "FAIL: the case does not move"; exit 1; }

variant()   # <dest> <nOuterCorrectors> <moveMeshOuterCorrectors> <final: none | tight | two>
{
    rm -rf "$1"
    cp -r "$W/base" "$1"
    python3 - "$1" "$2" "$3" "$4" <<'EOF' || { echo "FAIL: staging $1"; exit 1; }
import re, sys
d, nOuter, moveOuter, final = sys.argv[1:5]
p = d + '/system/fvSolution'
s = open(p).read()
s, n = re.subn(r'(?m)^(\s*nOuterCorrectors\s+)[^;]*;', r'\g<1>' + nOuter + ';', s)
assert n == 1, 'nOuterCorrectors'
if moveOuter == 'yes':
    s, n = re.subn(r'(PIMPLE\s*\{)', r'\1\n    moveMeshOuterCorrectors yes;', s)
    assert n == 1, 'PIMPLE'
if final == 'tight':
    s, n = re.subn(r'(?m)^([ \t]*)cellMotionUx[ \t]*$', r'\g<1>"cellMotionUx.*"', s)
    assert n == 1, 'cellMotionUx'
elif final == 'two':
    m = re.search(r'(?ms)^([ \t]*)cellMotionUx[ \t]*\n[ \t]*\{(.*?)\n[ \t]*\}', s)
    assert m, 'cellMotionUx'
    body = m.group(2)
    assert 'maxIter' not in body
    s = s[:m.end()] + '\n\n%scellMotionUxFinal\n%s{%s\n%s    maxIter         2;\n%s}' % (
        m.group(1), m.group(1), body, m.group(1), m.group(1)) + s[m.end():]
open(p, 'w').write(s)
EOF
}

# ---- PR: the refusal, OpenFOAM's and brae's ------------------------------------------------------------------------------
variant "$W/pr" 1 no none
cp -r "$W/pr" "$W/pr_b"
( cd "$W/pr" && pimpleFoam > log.of 2>&1 ) && say "PR: OpenFOAM ran with nOuterCorrectors 1 and no cellMotionUxFinal" FAIL
grep -q "cellMotionUxFinal" "$W/pr/log.of" && say "PR: OpenFOAM stops naming cellMotionUxFinal (premise)" PASS \
    || say "PR: OpenFOAM stops naming cellMotionUxFinal (premise)" FAIL
if ( cd "$W/pr_b" && timeout 600 "$BIN" -case . > log.brae 2>&1 ); then
    say "PR: brae refuses nOuterCorrectors 1 without cellMotionUxFinal (it ran)" FAIL
elif grep -q "cellMotionUxFinal" "$W/pr_b/log.brae"; then
    say "PR: brae refuses nOuterCorrectors 1 without cellMotionUxFinal, by name" PASS
else
    say "PR: brae refuses nOuterCorrectors 1 without cellMotionUxFinal, by name (its log does not name it)" FAIL
    grep -v NOTICE "$W/pr_b/log.brae" | tail -3
fi

# ---- OpenFOAM ------------------------------------------------------------------------------------------------------------
variant "$W/of_t" 1 no tight
ofrun "$W/of_t" cont
T=$(tlist "$W/of_t")
[ "$(echo "$T" | tr ',' '\n' | wc -l)" = 3 ] || { echo "FAIL: OpenFOAM wrote $T, not three steps"; exit 1; }
variant "$W/of_f" 1 no two
ofrun "$W/of_f" cont
variant "$W/of_fm" 2 yes two
ofrun "$W/of_fm" cont
grep -q "cellMotionUx.*No Iterations 2$" "$W/of_f/log.cont" || { echo "FAIL: OpenFOAM's F did not stop its motion at 2 iterations"; exit 1; }
w=$(worst "$W/of_t" "$W/of_f" "$T")
if [ "$BOUND" = report ]; then
    say "PW: OpenFOAM with the two-iteration Final entry against a tight one (worst $w)" INFO
else
    gt "${w%% *}" "$(python3 -c "print(10*float('$BOUND'))")" \
        && say "PW: OpenFOAM's answer depends on the Final entry: worst $w, above 10 x $BOUND" PASS \
        || say "PW: OpenFOAM's answer depends on the Final entry: worst $w, not above 10 x $BOUND" FAIL
fi

# ---- brae ----------------------------------------------------------------------------------------------------------------
for a in t f fm; do
    variant "$W/b_$a" $(case $a in t) echo 1 no tight;; f) echo 1 no two;; fm) echo 2 yes two;; esac)
    brrun "$W/b_$a" cont
done
judge "T: nOuterCorrectors 1, cellMotionUx.*, brae against OpenFOAM" "$W/of_t" "$W/b_t" "$T"
judge "F: nOuterCorrectors 1, every move on the two-iteration Final entry, brae against OpenFOAM" "$W/of_f" "$W/b_f" "$T"
judge "FM: moveMeshOuterCorrectors, the second move on the Final entry, brae against OpenFOAM" "$W/of_fm" "$W/b_fm" "$T"

# ---- control -------------------------------------------------------------------------------------------------------------
for a in f fm; do
    variant "$W/c_$a" $(case $a in f) echo 1 no two;; fm) echo 2 yes two;; esac)
    brrun "$W/c_$a" cont BRAE_CONTROL_MOTION_FINAL_ENTRY_IGNORED=1
done
red "control MOTION_FINAL_ENTRY_IGNORED on F" "$W/of_f" "$W/c_f" "$T"
red "control MOTION_FINAL_ENTRY_IGNORED on FM" "$W/of_fm" "$W/c_fm" "$T"

[ "$fail" = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
