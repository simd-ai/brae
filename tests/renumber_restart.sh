#!/usr/bin/env bash
# BRAE_RENUMBER on the transient driver: the renumbered run is the run of OpenFOAM's renumbered mesh, its files are in the
# case's order, and a restart reads them in either order.
#
# WHAT IS RENUMBERED. BRAE_RENUMBER=cm puts the mesh into OpenFOAM's CuthillMcKee order at the mesh read
# (src/renumber/renumberMesh/case_renumbering.cuh) and maps every field in on read and back on write (case_order.cuh).
# The files stay the case's; the solve runs on the mesh `renumberMesh -overwrite` would write.
#
# THE CASE: the committed pitzDaily made transient (Euler, PIMPLE 2 x 2) from its developed state (simpleFoam's time 100:
# from the uniform start the turbulence limiter is decided by rounding signs, and two cell orders round differently), every
# solve converged hard (tolerance 1e-13, relTol 0); 2N steps, written at N and 2N with 17 digits. Variant `ref`: the
# outlet's p zeroGradient, p referenced at a cell away from 0, so pRefCell has to name the same cell in the run's numbering.
#
# THE ARMS (brae_pimpleFoam throughout; OpenFOAM's pimpleFoam for the bound):
#   A      the case, its own order, 0 -> 2N
#   B      BRAE_RENUMBER=cm, 0 -> 2N
#   C      the case after OpenFOAM's `renumberMesh -overwrite` (CuthillMcKee; pRefCell renumbered with it), its own order,
#          0 -> 2N, mapped back through renumberMesh's cellMap and faceMap (a flux negated on a flipped face)
#   RA RB  the case's order restarted from A's and from B's write at N, to 2N
#   RBB    BRAE_RENUMBER=cm restarted from B's own write at N, to 2N
#   OA OC  OpenFOAM on A and on C: OpenFOAM's own difference between the two orders
# THE CHECKS:
#   B = C       the renumbered run is the renumbered mesh's run and its files are that run's, mapped back: within SEAMF
#               times the run-to-run floor (RA's distance from A), and SAME where that floor is 0
#   RBB = B     a renumbered run restarts from its own case-order files as the case-order run does from its own (the
#               same bound)
#   RB = RA     a restart from the renumbered run's files is a restart from the case-order run's, and B = A: within TOLF
#               times OpenFOAM's own distance between its two orders (OA, OC), the bound of the developed-start gates
#   layout      B's files hold A's lists, patches and classes
# THE CONTROLS, which must fail by FAILBY times the bound they break: BRAE_CONTROL_RENUMBER_WRITE_UNMAPPED=1 (the lists
# written in the run's order: the case-order restart from them against RA) and, on `ref`, BRAE_CONTROL_RENUMBER_PREF_UNMAPPED=1
# (pRefCell taken as the run's cell: against A).
set -u
BIN="${1:?brae_pimpleFoam binary}"
SRC="${2:?committed pitzDaily case dir}"
W="${3:?work dir}"
OFBASHRC=${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}
N=${N:-5}
DT=${DT:-2e-5}
# The bounds, from the first passing run (one GH200, 2026-12-18): B = C was 0 on `plain` and 9.5e-13 on `ref`, whose
# pressure reference is not bit-reproducible run to run (RA = A 5.7e-13 there, 0 on `plain`): B = C and RBB = B are held
# to SEAMF times that floor, or SAME where the floor is 0. brae's two orders differed by 3.296226e-08, OpenFOAM's
# by 3.296226e-08 (the ratio 1.000000 on both variants): TOLF 2. The controls failed by 2.9e1 and 8.5e-1, 1e7 times their bound.
SAME=${SAME:-1e-12}
SEAMF=${SEAMF:-10}
TOLF=${TOLF:-2}
FAILBY=${FAILBY:-100}

[ -f "$SRC/constant/polyMesh/points" ] || { echo "SKIP: fixture '$SRC' not present"; exit 125; }
[ -f "$OFBASHRC" ] || { echo "SKIP: real OpenFOAM not available"; exit 125; }
set +u
# shellcheck disable=SC1091
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v renumberMesh > /dev/null 2>&1 || { echo "SKIP: renumberMesh not on PATH"; exit 125; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 125; }

T1=$(python3 -c "print('%.10g' % ($N*float('$DT')))")
T2=$(python3 -c "print('%.10g' % (2*$N*float('$DT')))")
H=$(cd "$(dirname "$0")" && pwd)

stage()   # stage <dir> <variant>
{
    rm -rf "$1"
    mkdir -p "$1"
    cp -r "$SRC/constant" "$SRC/system" "$1/"
    mkdir -p "$1/0"
    for f in U p k epsilon nut phi
    do
        cp "$SRC/100/$f" "$1/0/$f" || return 1
    done
    sed -i -E 's/^(\s*location\s+)"100";/\1"0";/' "$1"/0/*
    rm -rf "$1"/log.* "$1"/constant/polyMesh/.brae_*
    cat > "$1/system/controlDict" <<EOF
FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }
application     pimpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         $T2;
deltaT          $DT;
writeControl    timeStep;
writeInterval   $N;
purgeWrite      0;
writeFormat     ascii;
writePrecision  17;
writeCompression off;
timeFormat      general;
timePrecision   8;
runTimeModifiable false;
adjustTimeStep  no;
EOF
    python3 - "$1" "$2" <<'PYEOF' || return 1
import re, sys
d, variant = sys.argv[1], sys.argv[2]
s = open(d + '/system/fvSchemes').read()
s = re.sub(r'ddtSchemes\s*\{[^}]*\}', 'ddtSchemes\n{\n    default         Euler;\n}', s, flags=re.S)
open(d + '/system/fvSchemes', 'w').write(s)
def cut(text, key):
    m = re.search(r'\n%s\s*\{' % key, text)
    if not m:
        return text
    i, depth = m.end() - 1, 0
    while i < len(text):
        depth += {'{': 1, '}': -1}.get(text[i], 0)
        if depth == 0:
            break
        i += 1
    return text[:m.start()] + text[i + 1:]
s = open(d + '/system/fvSolution').read()
for key in ('SIMPLE', 'PIMPLE', 'solvers', 'relaxationFactors'):
    s = cut(s, key)
ref = '    pRefCell        %d;\n    pRefValue       0;\n' % (7000 if variant == 'ref' else 0)
s += ('\nsolvers\n{\n'
      '    "(p|pFinal)"\n    {\n        solver GAMG;\n        smoother GaussSeidel;\n        tolerance 1e-13;\n        relTol 0;\n'
      '        maxIter 1000;\n    }\n'
      '    "(U|k|epsilon|UFinal|kFinal|epsilonFinal)"\n    {\n        solver smoothSolver;\n        smoother GaussSeidel;\n'
      '        tolerance 1e-13;\n        relTol 0;\n        maxIter 1000;\n    }\n}\n'
      '\nPIMPLE\n{\n    nOuterCorrectors 2;\n    nCorrectors     2;\n    nNonOrthogonalCorrectors 0;\n' + ref + '}\n')
open(d + '/system/fvSolution', 'w').write(s)
if variant == 'ref':
    path = d + '/0/p'
    t = open(path).read()
    m = re.search(r'(\n    outlet\s*\{)([^}]*)(\})', t, re.S)
    assert m, 'the fixture has no outlet patch in 0/p'
    t = t[:m.start(2)] + '\n        type            zeroGradient;\n    ' + t[m.end(2):]
    open(path, 'w').write(t)
    assert 'fixedValue' not in open(path).read(), 'a p patch still fixes a value'
PYEOF
}

run()   # run <dir> <log> [ENV=VALUE...]
{
    local d=$1
    local log=$2
    shift 2
    ( cd "$d" && env "$@" "$BIN" -case . > "$log" 2>&1 )
}

restart_from()   # restart_from <from case> <time> <new dir>
{
    rm -rf "$3"
    mkdir -p "$3"
    cp -r "$1/constant" "$1/system" "$1/$2" "$3/"
    rm -f "$3"/constant/polyMesh/.brae_*
}

compare()   # compare <case A> <time A> <case B> <time B> [mapped]: prints the largest relative difference over U p k epsilon nut phi
{
    python3 - "$@" <<'PYEOF'
import re, sys
a, ta, b, tb = sys.argv[1:5]
mapped = len(sys.argv) > 5
def labels(path):
    s = open(path).read()
    s = s[s.index('}', s.index('FoamFile')) + 1:]
    m = re.search(r'(\d+)\s*\((.*?)\)', s, re.S)
    return [int(x) for x in m.group(2).split()]
def internal(path):
    s = open(path).read()
    m = re.search(r'internalField\s+nonuniform\s+List<(scalar|vector)>\s*(\d+)\s*\((.*?)\n\)\s*;', s, re.S)
    if not m:
        raise SystemExit('FAIL: %s has no nonuniform internalField' % path)
    if m.group(1) == 'vector':
        return [tuple(float(x) for x in v.split()) for v in re.findall(r'\(([^()]*)\)', m.group(3))]
    return [(float(x),) for x in m.group(3).split()]
cellMap = faceMap = flip = None
if mapped:
    cellMap = labels(b + '/constant/polyMesh/cellMap')
    faceMap = labels(b + '/constant/polyMesh/faceMap')
    ownA = labels(a + '/constant/polyMesh/owner')
    ownB = labels(b + '/constant/polyMesh/owner')
import os
for d, t in ((a, ta), (b, tb)):
    if not os.path.isfile('%s/%s/U' % (d, t)) or not os.path.isfile('%s/%s/p' % (d, t)):
        raise SystemExit('FAIL: %s wrote no %s/U and p' % (d, t))
worst = 0.0
out = []
for f in ('U', 'p', 'k', 'epsilon', 'nut', 'phi'):
    if not os.path.isfile('%s/%s/%s' % (a, ta, f)):
        continue
    va = internal('%s/%s/%s' % (a, ta, f))
    vb = internal('%s/%s/%s' % (b, tb, f))
    if len(va) != len(vb):
        raise SystemExit('FAIL: %s sizes differ (%d vs %d)' % (f, len(va), len(vb)))
    if mapped:
        r = [None] * len(va)
        if f == 'phi':
            for i, v in enumerate(vb):
                o = faceMap[i]
                s = -1.0 if cellMap[ownB[i]] != ownA[o] else 1.0
                r[o] = tuple(s * x for x in v)
        else:
            for i, v in enumerate(vb):
                r[cellMap[i]] = v
        vb = r
    d = max(max(abs(x - y) for x, y in zip(u, v)) for u, v in zip(va, vb))
    ref = max(max(abs(x) for x in u) for u in va)
    rel = d / ref if ref > 0 else d
    worst = max(worst, rel)
    out.append('%s %.3e' % (f, rel))
print('%.6e %s' % (worst, ' '.join(out)))
PYEOF
}

layout()   # layout <case A> <case B> <time>: the same lists, classes and patches in both writes
{
    python3 - "$@" <<'PYEOF'
import os, re, sys
a, b, t = sys.argv[1:4]
fa = sorted(f for f in os.listdir('%s/%s' % (a, t)) if os.path.isfile('%s/%s/%s' % (a, t, f)))
fb = sorted(f for f in os.listdir('%s/%s' % (b, t)) if os.path.isfile('%s/%s/%s' % (b, t, f)))
if fa != fb:
    raise SystemExit('FAIL: the writes hold other files: %s vs %s' % (fa, fb))
def shape(path):
    s = open(path).read()
    cls = re.search(r'class\s+(\S+);', s).group(1)
    sizes = re.findall(r'nonuniform\s+List<\w+>\s*(\d+)', s)
    patches = re.findall(r'\n    (\w+)\n    \{\s*\n\s*type\s+(\S+);', s)
    oriented = 'oriented' in s
    return cls, sizes, patches, oriented
bad = [f for f in fa if shape('%s/%s/%s' % (a, t, f)) != shape('%s/%s/%s' % (b, t, f))]
if bad:
    raise SystemExit('FAIL: laid out otherwise: %s' % bad)
print('layout: %d files, the same classes, list sizes and patches' % len(fa))
PYEOF
}

rc=0
fail() { echo "FAIL: $*"; rc=1; }
below() { python3 -c "import sys; sys.exit(0 if float('$1') <= float('$2') else 1)" 2> /dev/null; }
beyond() { python3 -c "import sys; sys.exit(0 if float('$1') >= float('$2') * float('$3') else 1)" 2> /dev/null; }
times() { python3 -c "print('%.6e' % max(float('$1') * float('$2'), float('${3:-0}')))"; }

of_run()   # of_run <dir>: OpenFOAM's pimpleFoam on a copy of the case
{
    ( cd "$1" && pimpleFoam > log.pimpleFoam 2>&1 )
}

for V in plain ref
do
    D=$W/$V
    # A rerun in the same build tree must start from nothing: `cp -r A B` into an existing B copies A inside it,
    # and renumberMesh on a left-over C renumbers an already renumbered mesh, so B = C read 1.8 (Arrhenius 6920308)
    rm -rf "$D"
    mkdir -p "$D"
    stage "$D/A" "$V" || { fail "staging $V"; continue; }
    cp -r "$D/A" "$D/B"
    cp -r "$D/A" "$D/C"
    printf 'FoamFile { version 2.0; format ascii; class dictionary; object renumberMeshDict; }\nwriteMaps true;\nmethod CuthillMcKee;\n' \
        > "$D/C/system/renumberMeshDict"
    ( cd "$D/C" && renumberMesh -overwrite -dict system/renumberMeshDict > log.renumberMesh 2>&1 ) || { fail "$V: renumberMesh"; continue; }
    rm -f "$D/C/0/cellID" "$D/C/0/origCellID"
    # C's pRefCell names the case's cell in C's numbering, as BRAE_RENUMBER maps it
    python3 - "$D/C" << 'PYEOF' || { fail "$V: C's pRefCell"; continue; }
import re, sys
d = sys.argv[1]
s = open(d + '/constant/polyMesh/cellMap').read()
s = s[s.index('}', s.index('FoamFile')) + 1:]
cellMap = [int(x) for x in re.search(r'\d+\s*\((.*?)\)', s, re.S).group(1).split()]
f = open(d + '/system/fvSolution').read()
m = re.search(r'pRefCell\s+(\d+);', f)
new = cellMap.index(int(m.group(1)))
open(d + '/system/fvSolution', 'w').write(f[:m.start(1)] + str(new) + f[m.end(1):])
PYEOF
    cp -r "$D/A" "$D/OA"
    cp -r "$D/C" "$D/OC"
    of_run "$D/OA" || { fail "$V: OpenFOAM on A"; tail -5 "$D/OA/log.pimpleFoam"; continue; }
    of_run "$D/OC" || { fail "$V: OpenFOAM on C"; tail -5 "$D/OC/log.pimpleFoam"; continue; }
    run "$D/A" log.brae || { fail "$V: A"; tail -5 "$D/A/log.brae"; continue; }
    run "$D/B" log.brae BRAE_RENUMBER=cm || { fail "$V: B"; tail -5 "$D/B/log.brae"; continue; }
    run "$D/C" log.brae || { fail "$V: C"; tail -5 "$D/C/log.brae"; continue; }
    grep -q "BRAE_RENUMBER=cm" "$D/B/log.brae" || fail "$V: B's log carries no renumbering notice"
    grep -o "Gauss-Seidel levels [0-9]* -> [0-9]*, bandwidth [0-9]* -> [0-9]*" "$D/B/log.brae" | head -1 | sed "s/^/   $V B: /"
    restart_from "$D/A" "$T1" "$D/RA"
    restart_from "$D/B" "$T1" "$D/RB"
    restart_from "$D/B" "$T1" "$D/RBB"
    run "$D/RA" log.brae || fail "$V: RA"
    run "$D/RB" log.brae || fail "$V: RB"
    run "$D/RBB" log.brae BRAE_RENUMBER=cm || fail "$V: RBB"

    # the run-to-run floor: RA repeats A's second half from A's own files
    dRA=$(compare "$D/A" "$T2" "$D/RA" "$T2") || fail "$V: RA = A: $dRA"
    floor=$(times "${dRA%% *}" "$SEAMF" "$SAME")
    echo "   $V floor: RA = A $dRA (bound $SEAMF x, at least $SAME: $floor)"
    # B = C, exactly but for that floor
    for t in "$T1" "$T2"
    do
        dBC=$(compare "$D/B" "$t" "$D/C" "$t" mapped) || { fail "$V: B = C at $t: $dBC"; continue; }
        echo "   $V B = C at $t: $dBC"
        below "${dBC%% *}" "$floor" || fail "$V: B and the renumbered mesh's run differ by ${dBC%% *} at $t (bound $floor)"
    done
    # the renumbered restart seam
    dRBB=$(compare "$D/B" "$T2" "$D/RBB" "$T2") || fail "$V: RBB = B: $dRBB"
    seam=$floor
    echo "   $V seam: RBB = B $dRBB (bound $seam)"
    below "${dRBB%% *}" "$seam" || fail "$V: the renumbered restart from its own files is ${dRBB%% *} from B (bound $seam)"
    # the orders' effect, OpenFOAM's and brae's
    dOF=$(compare "$D/OA" "$T2" "$D/OC" "$T2" mapped) || fail "$V: OA = OC: $dOF"
    tol=$(times "${dOF%% *}" "$TOLF")
    dRB=$(compare "$D/RA" "$T2" "$D/RB" "$T2") || fail "$V: RB = RA: $dRB"
    dBA=$(compare "$D/A" "$T2" "$D/B" "$T2") || fail "$V: B = A: $dBA"
    echo "   $V OpenFOAM's two orders: OA = OC $dOF (bound $TOLF x: $tol)"
    echo "   $V RB = RA $dRB"
    echo "   $V B = A   $dBA"
    below "${dRB%% *}" "$tol" || fail "$V: a restart from B's files is ${dRB%% *} from one from A's (bound $tol)"
    below "${dBA%% *}" "$tol" || fail "$V: B is ${dBA%% *} from A (bound $tol)"
    layout "$D/A" "$D/B" "$T2" || fail "$V: B's write is laid out otherwise than A's"

    # the controls
    stage "$D/X" "$V" || { fail "staging $V control"; continue; }
    sed -i -E "s/^endTime .*/endTime         $T1;/" "$D/X/system/controlDict"
    run "$D/X" log.brae BRAE_RENUMBER=cm BRAE_CONTROL_RENUMBER_WRITE_UNMAPPED=1 || fail "$V: the write control's run"
    restart_from "$D/X" "$T1" "$D/RX"
    sed -i -E "s/^endTime .*/endTime         $T2;/" "$D/RX/system/controlDict"
    if run "$D/RX" log.brae
    then
        dX=$(compare "$D/RA" "$T2" "$D/RX" "$T2")
        echo "   $V control, the lists written unmapped: RX = RA by $dX"
        beyond "${dX%% *}" "$tol" "$FAILBY" || fail "$V: the unmapped write's restart is only ${dX%% *} from RA: the arm cannot see the map"
    else
        echo "   $V control, the lists written unmapped: the restart from them stops ($(tail -n 1 "$D/RX/log.brae" | cut -c1-120))"
    fi
    if [ "$V" = ref ]
    then
        stage "$D/Y" "$V" || { fail "staging the reference control"; continue; }
        run "$D/Y" log.brae BRAE_RENUMBER=cm BRAE_CONTROL_RENUMBER_PREF_UNMAPPED=1 || fail "ref: the reference control's run"
        dY=$(compare "$D/A" "$T2" "$D/Y" "$T2")
        echo "   ref control, pRefCell unmapped: Y = A by $dY"
        beyond "${dY%% *}" "$tol" "$FAILBY" || fail "ref: pRefCell unmapped is only ${dY%% *} from A: the arm cannot see pRefCell"
    fi
done
[ $rc -eq 0 ] && echo "PASS" || echo "FAIL"
exit $rc
