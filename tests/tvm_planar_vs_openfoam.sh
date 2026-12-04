#!/usr/bin/env bash
# timeVaryingMappedFixedValue's default mapping, planar, against OpenFOAM v2412.
#
# WHAT IT HOLDS. pointToPointPlanarInterpolation (calcCoordinateSystem, then calcWeights' planar branch) perturbs the
# boundaryData points in the local frame by perturb*(Random(123456).position(bb.min, bb.max) - bb.centre), perturb the MappedFile
# entry (default 1e-5, MappedFile.C:48), triangulates them with geompack's dtris2 (triSurfaceTools::delaunay2D) and weights
# each face centre by triSurfaceTools::calcInterpolationWeights: the nearest point on the nearest triangle. brae triangulated
# the points unperturbed with a Bowyer-Watson of its own and clamped barycentrics outside a triangle. On simpleFoam/
# pitzDailyExptInlet -- 35 y-stations at z 0 and again at z 0.173, the faces on the first row -- that put OpenFOAM's first
# inlet faces' epsilon 9635.5, 8539.8, 3886.0 at 9813.8, 8629.2, 2008.5, every field 2.6e-01 off by the first iteration
# (Arrhenius 6021107, 6021717). planar_interpolation.cuh now transcribes OpenFOAM's pipeline.
#
# THE ARMS, each OpenFOAM and brae on the same bytes, every solve tight, every entry compared -- the inlet's, which carry the
# mapped values, included:
#   P1  simpleFoam/pitzDailyExptInlet as shipped (U, k, epsilon mapped, no `value`), 3 iterations
#   P2  pimpleFoam/RAS/pitzDaily with the same inlet (U, k, epsilon mapped from pitzDailyExptInlet's boundaryData, no `value`),
#       deltaT 1e-4 fixed, 3 steps
# CHECKS: each entry of every field at each step on its own scale (nut's patch entries on nut's internal one): rel <= BOUND,
# 2e-9, a decade above the worst measured (Arrhenius 6023307: P1 4.67e-11, P2 1.36e-10). BRAE_TVM_PLANAR_BOUND=report reports.
# CONTROL, on P1 and P2: BRAE_CONTROL_PLANAR_PERTURB_OFF=1 (the points triangulated unperturbed) must exceed BOUND: 2.7e-01
# and 2.6e-01 (6023307) -- the perturbation is what makes geompack's answer OpenFOAM's on this ladder of cocircular quads.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binaries.

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PBIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
SBIN="${BRAE_SIMPLE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_TVM_PLANAR_BOUND:-2e-9}

[ -x "$PBIN" ] || { echo "SKIP: no brae_pimpleFoam at $PBIN"; exit 77; }
[ -x "$SBIN" ] || { echo "SKIP: no brae at $SBIN"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TROOT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
PITZ="$TROOT/incompressible/pimpleFoam/RAS/pitzDaily"
EXPT="$TROOT/incompressible/simpleFoam/pitzDailyExptInlet"
[ -d "$PITZ/system" ] || { echo "SKIP: no pimpleFoam/RAS/pitzDaily at $PITZ"; exit 77; }
[ -d "$EXPT/constant/boundaryData/inlet" ] || { echo "SKIP: no simpleFoam/pitzDailyExptInlet at $EXPT"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 && command -v simpleFoam > /dev/null 2>&1 || { echo "SKIP: OpenFOAM not on PATH"; exit 77; }
W=${BRAE_TVM_PLANAR_KEEP:-$(mktemp -d)}
[ -n "${BRAE_TVM_PLANAR_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

# controlDict: <n> steps or iterations of <deltaT>, each written at full precision, no function objects; fvSolution: every
# solve tight, no residualControl
tighten()   # <case> <deltaT> <n> <algorithm dict>
{
    python3 - "$1" "$2" "$3" "$4" <<'EOF'
import re, sys
c, dt, n, algo = sys.argv[1:5]
p = c + '/system/controlDict'
s = open(p).read()
if '\nfunctions' in s:
    i = s.index('\nfunctions')
    j = s.index('{', i)
    d = 0
    for k in range(j, len(s)):
        d += {'{': 1, '}': -1}.get(s[k], 0)
        if d == 0:
            break
    s = s[:i] + s[k + 1:]
end = '%.10g' % (int(n) * float(dt))
for key, v in (('startFrom', 'startTime'), ('startTime', '0'), ('endTime', end), ('deltaT', dt), ('writeControl', 'timeStep'),
               ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17')):
    s, m = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', s)
    assert m == 1, key
s = re.sub(r'(?m)^adjustTimeStep\s[^;]*;', 'adjustTimeStep  no;', s)
open(p, 'w').write(s)
f = c + '/system/fvSolution'
t = open(f).read()
i = t.index('solvers')
j = t.index(algo)
blk = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', t[i:j])
blk = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', blk)
blk = re.sub(r'(\bsolver\s+[^;]+;)', r'\g<1>\n        maxIter         5000;', blk)
rest = re.sub(r'residualControl\s*\{[^}]*\}', '', t[j:])
open(f, 'w').write(t[:i] + blk + rest)
EOF
}
# the inlet of <field> made timeVaryingMappedFixedValue, with `value $internalField` when <withValue> is 1
mapinlet()   # <case> <field> <offset> <withValue>
{
    python3 - "$1/0/$2" "$3" "$4" <<'EOF'
import re, sys
p, off, wv = sys.argv[1:4]
s = open(p).read()
m = re.search(r'\n(\s*)inlet\s*\{[^}]*\}', s)
assert m
ind = m.group(1)
body = ['type            timeVaryingMappedFixedValue;', 'offset          %s;' % off, 'setAverage      off;']
if wv == '1':
    body.append('value           $internalField;')
s = s[:m.start()] + '\n' + ind + 'inlet\n' + ind + '{\n' + ''.join(ind + '    ' + b + '\n' for b in body) + ind + '}' + s[m.end():]
open(p, 'w').write(s)
EOF
}
# ---- P1: simpleFoam's pitzDailyExptInlet as shipped
mkdir -p "$W/P1"
cp -r "$EXPT/0" "$EXPT/constant" "$EXPT/system" "$W/P1/"
( cd "$W/P1" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh (P1)"; exit 1; }
tighten "$W/P1" 1 3 SIMPLE
! grep -q "mapMethod" "$W/P1/0/U" || { echo "FAIL: pitzDailyExptInlet now names a mapMethod -- the premise moved"; exit 1; }

# ---- P2: pimpleFoam pitzDaily with the experimental inlet
mkdir -p "$W/P2"
cp -r "$PITZ/0" "$PITZ/constant" "$PITZ/system" "$W/P2/"
mkdir -p "$W/P2/constant/boundaryData"
cp -r "$EXPT/constant/boundaryData/inlet" "$W/P2/constant/boundaryData/"
( cd "$W/P2" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh (P2)"; exit 1; }
tighten "$W/P2" 1e-4 3 PIMPLE
mapinlet "$W/P2" U '(0 0 0)' 0
mapinlet "$W/P2" k 0 0
mapinlet "$W/P2" epsilon 0 0

ofrun() { ( cd "$1" && nice -n 10 "$2" > log 2>&1 ); }
brrun() { local d=$1 b=$2; shift 2; ( cd "$d" && env "$@" "$b" -case . > log 2>&1 ); }
times() { ( cd "$1" && ls -d [0-9]* | grep -E '^[0-9.e+-]+$' | grep -v '^0$' | sort -g | head -3 | paste -sd, ); }
worst()
{
    python3 - "$1" <<'EOF'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
worst = float('inf') if len(rows) != len(lines) or not rows else 0.0
for r in rows:
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[1] == 'nut' and r[2] != 'internal':
        sc = max(sc, internal.get((r[0], 'nut'), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    worst = max(worst, rel)
print('%.3e' % worst)
EOF
}
judge()   # <label> <worst>
{
    if [ "$BOUND" = report ]; then
        say "$1, rel $2 (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$2') <= float('$BOUND') else 1)" \
            && say "$1 within $BOUND (worst $2)" PASS || say "$1 within $BOUND (worst $2)" FAIL
    fi
}
control()   # <label> <worst>
{
    if [ "$BOUND" = report ]; then
        say "control $1: rel $2 (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$2') > float('$BOUND') else 1)" \
            && say "control $1 goes red (rel $2)" PASS || say "control $1 goes red (rel $2)" FAIL
    fi
}

for a in P1 P2; do
    case $a in P1) of=simpleFoam; bin=$SBIN;; *) of=pimpleFoam; bin=$PBIN;; esac
    cp -r "$W/$a" "$W/$a-of"
    cp -r "$W/$a" "$W/$a-br"
    ofrun "$W/$a-of" $of || { echo "FAIL: OpenFOAM $a"; tail -5 "$W/$a-of/log"; exit 1; }
    brrun "$W/$a-br" "$bin" || { say "$a: brae runs" FAIL; grep -v NOTICE "$W/$a-br/log" | tail -3 | sed 's/^/      /'; continue; }
    T=$(times "$W/$a-of")
    python3 "$CMP" "$W/$a-of" "$W/$a-br" "$T" p U k epsilon nut > "$W/$a.cmp"
    judge "$a: every entry of p,U,k,epsilon,nut at $T" "$(worst "$W/$a.cmp")"
    rm -rf "$W/$a-ctl"
    cp -r "$W/$a" "$W/$a-ctl"
    brrun "$W/$a-ctl" "$bin" BRAE_CONTROL_PLANAR_PERTURB_OFF=1 || { say "control on $a: brae ran" FAIL; continue; }
    python3 "$CMP" "$W/$a-of" "$W/$a-ctl" "$T" p U k epsilon nut > "$W/$a-ctl.cmp"
    control "PLANAR_PERTURB_OFF on $a" "$(worst "$W/$a-ctl.cmp")"
done

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
