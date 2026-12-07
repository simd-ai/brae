#!/usr/bin/env bash
# pimpleFoam's CorrectPhi on its Final solver entry against OpenFOAM v2412: pcorrFinal on the last non-orthogonal pass.
#
# WHAT IT HOLDS. CorrectPhi solves pcorrEqn.solve(pcorr.select(pimple.finalNonOrthogonalIter())) (CorrectPhi.C:108-110):
# its last non-orthogonal pass, the only one under nNonOrthogonalCorrectors 0, on pcorrFinal, the passes before it on pcorr,
# and solution::solverDict looks each up with a mandatory subDict (solution.C:474-478). brae read pcorr alone: it solved
# every pass on pcorr's settings and ran where OpenFOAM stops for want of an entry. rotatingFanInRoom as shipped is such a
# case: its `(p|pcorr)` entry takes relTol 0.1, and OpenFOAM's only pass takes `(p|pcorr)Final`'s relTol 0.
#
# THE CASE. incompressible/pimpleFoam/laminar/movingCone as shipped (correctPhi yes, nOuterCorrectors 2, the cone moved by
# velocityComponentLaplacian), laplacian and snGrad uncorrected, every solve tight (tolerance 1e-12, relTol 0), three steps
# at deltaT 5e-6 written every step at writePrecision 17. Its `"pcorr.*"` entry is staged as each arm says; LOOSE is relTol
# 0.1, the stock rotatingFanInRoom's.
#
# THE MEASURE. Every entry of U p phi Uf meshPhi (tests/pimple_entry_compare.py), a patch's on the larger of its own scale and
# its field's internal one, steps 1-3.
#
# ARMS
#   R1  pcorr alone, nNonOrthogonalCorrectors 0: OpenFOAM stops naming pcorrFinal (premise), and brae refuses by the same name
#       with nothing written
#   R2  pcorrFinal alone, nNonOrthogonalCorrectors 1: OpenFOAM stops naming pcorr (premise), and brae refuses by that name
#   PW  premise: OpenFOAM with `"pcorr.*"` LOOSE against tight differs past 10 x BOUND, so the case sees pcorr's settings
#   PF  premise: OpenFOAM with pcorr LOOSE and pcorrFinal tight against tight, within BOUND: it never asks for pcorr
#   T   `"pcorr.*"` tight: brae against OpenFOAM
#   F   pcorr LOOSE, pcorrFinal tight: brae against OpenFOAM (the only pass on pcorrFinal)
#   F0  pcorrFinal alone: brae runs where OpenFOAM does, against OpenFOAM
#   FN  F's entries under nNonOrthogonalCorrectors 1: the first pass on pcorr, the second on pcorrFinal
# CONTROL, BRAE_CONTROL_PCORR_FINAL_UNREAD=1 (pcorr's settings on every pass, its defaults without the entry, as before):
#   on F and FN a run that completes and must go red past 10 x BOUND; on R1 brae runs (as before)
# MEASURED (Arrhenius 6267225), the worst entry of each arm: T 1.9e-9, F 1.9e-9, F0 1.9e-9, FN 1.3e-9 (p, step 2); BOUND 2e-8,
# ten times the worst, rounded up. PW 3.3e-5, PF 0. Red: the control 3.0e-5 (F) and 1.8e-6 (FN), as the binary before the
# change (F 3.0e-5, FN 1.8e-6, and R1 and R2 run where OpenFOAM stops).
# BRAE_PCF_BOUND=report prints every figure and judges none (how the bound is measured).
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_PCF_BOUND:-2e-8}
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
W=${BRAE_PCF_KEEP:-$(mktemp -d)}
[ -n "${BRAE_PCF_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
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

variant()   # <dest> <nNonOrthogonalCorrectors> <pcorr: tight | loose | split | finalonly | baseonly>
{
    rm -rf "$1"
    cp -r "$W/base" "$1"
    python3 - "$1" "$2" "$3" <<'EOF' || { echo "FAIL: staging $1"; exit 1; }
import re, sys
d, nNonOrth, kind = sys.argv[1:4]
p = d + '/system/fvSolution'
s = open(p).read()
s, n = re.subn(r'(?m)^(\s*nNonOrthogonalCorrectors\s+)[^;]*;', r'\g<1>' + nNonOrth + ';', s)
assert n == 1, 'nNonOrthogonalCorrectors'
m = re.search(r'(?ms)^([ \t]*)"pcorr\.\*"[ \t]*\n[ \t]*\{.*?\n[ \t]*\}', s)
assert m, '"pcorr.*"'
ind = m.group(1)
def entry(key, relTol):
    return '%s%s\n%s{\n%s    $p;\n%s    tolerance       1e-12;\n%s    relTol          %s;\n%s}' % (
        ind, key, ind, ind, ind, ind, relTol, ind)
blocks = {
    'tight': None,
    'loose': [entry('"pcorr.*"', '0.1')],
    'split': [entry('pcorr', '0.1'), entry('pcorrFinal', '0')],
    'finalonly': [entry('pcorrFinal', '0')],
    'baseonly': [entry('pcorr', '0')],
}[kind]
if blocks is not None:
    s = s[:m.start()] + '\n\n'.join(blocks) + s[m.end():]
open(p, 'w').write(s)
EOF
}
# <label> <dir> <log> <name>: a refusal by name, brae's, nothing written
refused()
{
    if ( cd "$2" && timeout 600 "$BIN" -case . > "$3" 2>&1 ); then
        say "$1 (it ran)" FAIL
    elif grep -q -F "no solver entry for \`$4\`" "$2/$3" && [ -z "$(tlist "$2")" ]; then
        say "$1, nothing written" PASS
    else
        say "$1 ($(grep -v NOTICE "$2/$3" | tail -1 | cut -c1-70))" FAIL
    fi
}
# <label> <dir> <name>: OpenFOAM stops naming the entry
ofstops()
{
    ( cd "$2" && pimpleFoam > log.of 2>&1 ) && { say "$1 (it ran)" FAIL; return; }
    grep -q -F "Entry '$3' not found" "$2/log.of" && say "$1" PASS || say "$1 ($(grep -m1 -E 'Entry|FOAM FATAL' "$2/log.of"))" FAIL
}

# ---- R1, R2: OpenFOAM stops, brae refuses by the same name ----------------------------------------------------------------
variant "$W/r1" 0 baseonly
cp -r "$W/r1" "$W/r1_b"
cp -r "$W/r1" "$W/r1_c"
ofstops "R1: pcorr alone, nNonOrthogonalCorrectors 0: OpenFOAM stops naming pcorrFinal (premise)" "$W/r1" pcorrFinal
refused "R1: pcorr alone, nNonOrthogonalCorrectors 0: brae refuses naming pcorrFinal" "$W/r1_b" log.brae pcorrFinal
variant "$W/r2" 1 finalonly
cp -r "$W/r2" "$W/r2_b"
ofstops "R2: pcorrFinal alone, nNonOrthogonalCorrectors 1: OpenFOAM stops naming pcorr (premise)" "$W/r2" pcorr
refused "R2: pcorrFinal alone, nNonOrthogonalCorrectors 1: brae refuses naming pcorr" "$W/r2_b" log.brae pcorr

# ---- OpenFOAM ------------------------------------------------------------------------------------------------------------
for a in t:0:tight loose:0:loose f:0:split f0:0:finalonly fn:1:split; do
    IFS=: read -r tag nno kind <<< "$a"
    variant "$W/of_$tag" "$nno" "$kind"
    ofrun "$W/of_$tag" cont
done
T=$(tlist "$W/of_t")
[ "$(echo "$T" | tr ',' '\n' | wc -l)" = 3 ] || { echo "FAIL: OpenFOAM wrote $T, not three steps"; exit 1; }
grep -q -E 'Solving for pcorr' "$W/of_f/log.cont" || { echo "FAIL: OpenFOAM's F solved no pcorr (no correctPhi)"; exit 1; }
red "PW: OpenFOAM's answer depends on pcorr's settings, LOOSE against tight" "$W/of_t" "$W/of_loose" "$T"
judge "PF: OpenFOAM with pcorr LOOSE and pcorrFinal tight against tight (pcorr never asked for)" "$W/of_t" "$W/of_f" "$T"

# ---- brae ----------------------------------------------------------------------------------------------------------------
for a in t:0:tight f:0:split f0:0:finalonly fn:1:split; do
    IFS=: read -r tag nno kind <<< "$a"
    variant "$W/b_$tag" "$nno" "$kind"
    brrun "$W/b_$tag" cont
done
judge "T: \"pcorr.*\" tight, brae against OpenFOAM" "$W/of_t" "$W/b_t" "$T"
judge "F: pcorr LOOSE, pcorrFinal tight, the only pass on pcorrFinal, brae against OpenFOAM" "$W/of_f" "$W/b_f" "$T"
judge "F0: pcorrFinal alone, brae against OpenFOAM" "$W/of_f0" "$W/b_f0" "$T"
judge "FN: nNonOrthogonalCorrectors 1, the last pass on pcorrFinal, brae against OpenFOAM" "$W/of_fn" "$W/b_fn" "$T"

# ---- control -------------------------------------------------------------------------------------------------------------
for a in f:0:split fn:1:split; do
    IFS=: read -r tag nno kind <<< "$a"
    variant "$W/c_$tag" "$nno" "$kind"
    brrun "$W/c_$tag" cont BRAE_CONTROL_PCORR_FINAL_UNREAD=1
done
red "control PCORR_FINAL_UNREAD on F" "$W/of_f" "$W/c_f" "$T"
red "control PCORR_FINAL_UNREAD on FN" "$W/of_fn" "$W/c_fn" "$T"
( cd "$W/r1_c" && BRAE_CONTROL_PCORR_FINAL_UNREAD=1 timeout 600 "$BIN" -case . > log.ctl 2>&1 ) \
    && say "control PCORR_FINAL_UNREAD on R1: brae runs without pcorrFinal (as before)" PASS \
    || say "control PCORR_FINAL_UNREAD on R1: brae runs without pcorrFinal ($(grep -v NOTICE "$W/r1_c/log.ctl" | tail -1 | cut -c1-70))" FAIL

[ "$fail" = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
