#!/usr/bin/env bash
# pimpleFoam's p and U solves on their Final entries against OpenFOAM v2412: a key the entry omits, and an entry it lacks.
#
# WHAT IT HOLDS. pEqn.solve(p.select(pimple.finalInnerIter())) (pimpleFoam pEqn.H:48) and solve(UEqn == -grad(p)), whose
# entry is U.select(isFinalIteration()) (fvMatrix.C:1536-1541), solve on pFinal and UFinal in PIMPLE's final iteration.
# lduMatrix::solver reads tolerance, relTol, maxIter and minIter from that entry, with its own defaults where it is silent
# (lduMatrixSolver.C:193-207), and solution::solverDict looks it up with a mandatory subDict (solution.C:474-478). brae took
# every key the Final entry omits from the base entry (a pFinal without maxIter stopped at p's cap), and solved on the base
# entry where OpenFOAM stops for want of the Final one.
#
# THE CASE. incompressible/pimpleFoam/laminar/movingCone (correctPhi yes, the cone moved by velocityComponentLaplacian) with
# nOuterCorrectors 1 and `"cellMotionUx.*"`, so every p and U solve is on its Final entry; laplacian and snGrad uncorrected,
# every solve tight (tolerance 1e-12, relTol 0), three steps at deltaT 5e-6 written every step at writePrecision 17.
#
# THE MEASURE. Every entry of U p phi Uf meshPhi (tests/pimple_entry_compare.py), a patch's on the larger of its own scale and
# its field's internal one, steps 1-3.
#
# ARMS
#   RP  no pFinal: OpenFOAM stops naming it (premise), and brae refuses by the same name with nothing written
#   RU  no UFinal: the same
#   RU0 no UFinal under momentumPredictor no: OpenFOAM never asks for it, and brae runs, against OpenFOAM
#   T   the entries tight: brae against OpenFOAM
#   FP  p capped at maxIter 1, pFinal tight with no maxIter of its own (no $p): brae against OpenFOAM, which caps it at 1000
#   FU  the same for U and UFinal
#   PP, PU  premises: OpenFOAM with the Final entry inheriting the cap ($p, $U) against T, past 10 x BOUND
# CONTROL, BRAE_CONTROL_FINAL_FROM_BASE=1 (every key the Final entry omits, and a missing entry, from the base, as before):
#   on FP and FU a run that completes and must go red past 10 x BOUND; on RP brae runs (as before)
# MEASURED (Arrhenius 6267663), the worst entry of each arm: T 2.3e-9, FP 2.3e-9, FU 2.3e-9, RU0 2.7e-9 (p); BOUND 3e-8, ten
# times the worst, rounded up. PP 1.1e+1, PU 5.2e-3. Red: the control 1.9e+1 (FP) and 5.2e-3 (FU), as the binary before
# the change (FP 1.9e+1, FU 5.2e-3, and RP and RU run where OpenFOAM stops).
# BRAE_FED_BOUND=report prints every figure and judges none (how the bound is measured).
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_FED_BOUND:-3e-8}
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
W=${BRAE_FED_KEEP:-$(mktemp -d)}
[ -n "${BRAE_FED_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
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

variant()   # <dest> <kind: tight | pcap | pcapboth | ucap | ucapboth | nopfinal | noufinal | noufinal0>
{
    rm -rf "$1"
    cp -r "$W/base" "$1"
    python3 - "$1" "$2" <<'EOF' || { echo "FAIL: staging $1"; exit 1; }
import re, sys
d, kind = sys.argv[1:3]
p = d + '/system/fvSolution'
s = open(p).read()
s, n = re.subn(r'(?m)^(\s*nOuterCorrectors\s+)[^;]*;', r'\g<1>1;', s)
assert n == 1, 'nOuterCorrectors'
s, n = re.subn(r'(?m)^([ \t]*)cellMotionUx[ \t]*$', r'\g<1>"cellMotionUx.*"', s)
assert n == 1, 'cellMotionUx'
def block(key):
    m = re.search(r'(?ms)^([ \t]*)' + key + r'[ \t]*\n[ \t]*\{(.*?)\n[ \t]*\}', s)
    assert m, key
    return m
def cap(key):   # maxIter 1 in the base entry; "pcorr.*" inherits $p, so it keeps lduMatrix's own cap
    global s
    for k, v in ((key, '1'),) + ((('"pcorr\\.\\*"', '1000'),) if key == 'p' else ()):
        m = block(k)
        assert 'maxIter' not in m.group(2), k
        s = s[:m.end() - 1] + '    maxIter         %s;\n' % v + m.group(1) + s[m.end() - 1:]
def own(key, body):   # the Final entry, its own keys, none inherited
    global s
    m = block(key)
    ind = m.group(1)
    s = s[:m.start()] + ind + key + '\n' + ind + '{\n' + ''.join('%s    %s;\n' % (ind, l) for l in body) + ind + '}' + s[m.end():]
def drop(key):
    global s
    m = block(key)
    s = s[:m.start()] + s[m.end():]
tight = ['tolerance       1e-12', 'relTol          0']
if kind == 'pcap':
    cap('p')
    own('pFinal', ['solver          GAMG', 'smoother        GaussSeidel'] + tight)
elif kind == 'pcapboth':
    cap('p')
elif kind == 'ucap':
    cap('U')
    own('UFinal', ['solver          smoothSolver', 'smoother        symGaussSeidel'] + tight)
elif kind == 'ucapboth':
    cap('U')
elif kind == 'nopfinal':
    drop('pFinal')
elif kind in ('noufinal', 'noufinal0'):
    drop('UFinal')
    if kind == 'noufinal0':
        s, n = re.subn(r'(PIMPLE\s*\{)', r'\1\n    momentumPredictor no;', s)
        assert n == 1, 'PIMPLE'
else:
    assert kind == 'tight', kind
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

# ---- RP, RU: OpenFOAM stops, brae refuses by the same name ----------------------------------------------------------------
for a in rp:nopfinal:pFinal ru:noufinal:UFinal; do
    IFS=: read -r tag kind name <<< "$a"
    variant "$W/$tag" "$kind"
    cp -r "$W/$tag" "$W/${tag}_b"
    ofstops "${tag^^}: no $name: OpenFOAM stops naming it (premise)" "$W/$tag" "$name"
    refused "${tag^^}: no $name: brae refuses naming it" "$W/${tag}_b" log.brae "$name"
done
cp -r "$W/rp_b" "$W/rp_c"
rm -f "$W/rp_c/log.brae"

# ---- OpenFOAM ------------------------------------------------------------------------------------------------------------
for a in t:tight pcap:pcap pcapboth:pcapboth ucap:ucap ucapboth:ucapboth ru0:noufinal0; do
    IFS=: read -r tag kind <<< "$a"
    variant "$W/of_$tag" "$kind"
    ofrun "$W/of_$tag" cont
done
T=$(tlist "$W/of_t")
[ "$(echo "$T" | tr ',' '\n' | wc -l)" = 3 ] || { echo "FAIL: OpenFOAM wrote $T, not three steps"; exit 1; }
grep -q -E 'Solving for Ux' "$W/of_ru0/log.cont" && { echo "FAIL: OpenFOAM's RU0 solved U (momentumPredictor not off)"; exit 1; }
red "PP: OpenFOAM's answer depends on pFinal's maxIter, the cap inherited against T" "$W/of_t" "$W/of_pcapboth" "$T"
red "PU: OpenFOAM's answer depends on UFinal's maxIter, the cap inherited against T" "$W/of_t" "$W/of_ucapboth" "$T"

# ---- brae ----------------------------------------------------------------------------------------------------------------
for a in t:tight pcap:pcap ucap:ucap ru0:noufinal0; do
    IFS=: read -r tag kind <<< "$a"
    variant "$W/b_$tag" "$kind"
    brrun "$W/b_$tag" cont
done
judge "T: the entries tight, brae against OpenFOAM" "$W/of_t" "$W/b_t" "$T"
judge "FP: p capped, pFinal with no maxIter, brae against OpenFOAM" "$W/of_pcap" "$W/b_pcap" "$T"
judge "FU: U capped, UFinal with no maxIter, brae against OpenFOAM" "$W/of_ucap" "$W/b_ucap" "$T"
judge "RU0: no UFinal under momentumPredictor no, brae against OpenFOAM" "$W/of_ru0" "$W/b_ru0" "$T"

# ---- control -------------------------------------------------------------------------------------------------------------
for a in pcap:pcap ucap:ucap; do
    IFS=: read -r tag kind <<< "$a"
    variant "$W/c_$tag" "$kind"
    brrun "$W/c_$tag" cont BRAE_CONTROL_FINAL_FROM_BASE=1
done
red "control FINAL_FROM_BASE on FP" "$W/of_pcap" "$W/c_pcap" "$T"
red "control FINAL_FROM_BASE on FU" "$W/of_ucap" "$W/c_ucap" "$T"
( cd "$W/rp_c" && BRAE_CONTROL_FINAL_FROM_BASE=1 timeout 600 "$BIN" -case . > log.ctl 2>&1 ) \
    && say "control FINAL_FROM_BASE on RP: brae runs without pFinal (as before)" PASS \
    || say "control FINAL_FROM_BASE on RP: brae runs without pFinal ($(grep -v NOTICE "$W/rp_c/log.ctl" | tail -1 | cut -c1-70))" FAIL

[ "$fail" = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
