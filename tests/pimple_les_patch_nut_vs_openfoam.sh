#!/usr/bin/env bash
# Pure LES on pimpleFoam -- Smagorinsky and WALE -- against OpenFOAM v2412, on incompressible/pimpleFoam/LES/vortexShed (2-D).
#
# WHAT IT HOLDS. The model's correctNut assigns nut = Ck*sqrt(k)*delta (WALE: Ck*delta*sqrt(k)) on every face, and a
# `calculated` nut patch keeps it. LESdelta's field has calculated patches at SMALL that cubeRootVol and maxDeltaxyz never set
# (their calcDelta assigns the cells), so there the value is the expression at delta_b = SMALL with fvc::grad(U)'s boundary
# values, ~1e-35, and nuEff_b is nu. brae took the cells' nuEff on every patch but a Spalding wall, and wrote the file's value
# there: on this case's fixed-value inlet that was nu + nut_P. Now each patch takes its nut type's value, a calculated one the
# model's expression (lesCalculatedNut). With that, vanDriest is no longer refused under these models.
#
# THE CASE. As tests/pimple_les_delta_vs_openfoam.sh stages it (deltaT 0.001, 3 steps, every solve tight, relaxationFactors
# removed with nOuterCorrectors 1, U's outlet value set to its cells').
#   L1  Smagorinsky, cubeRootVol deltaCoeff 2         L2  WALE, cubeRootVol deltaCoeff 2
#   L3  Smagorinsky with vortexShed's vanDriest (around cubeRootVol, deltaCoeff 2)
#
# CHECKS, each entry of p, U and nut at 0.001, 0.002, 0.003 on its own scale (nut's patch entries on the larger of theirs and
# nut's internal one): rel <= BOUND. Controls, which must exceed it:
#   BRAE_CONTROL_LES_PATCH_NUT_EXTRAPOLATED=1   L1, nut internal at 0.003 (the cells' nuEff on every patch, as before)
#   BRAE_CONTROL_VANDRIEST_GEOMETRIC=1          L3, nut internal at 0.001 (the geometric delta, never damped)
# MEASURED: see the first run's log; the bound is set from it.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, m4, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_LP_BOUND:-1e-8}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
command -v m4 > /dev/null 2>&1 || { echo "SKIP: no m4 (the tutorial's blockMeshDict is an m4 template)"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TUT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}/incompressible/pimpleFoam/LES/vortexShed"
[ -d "$TUT/system" ] || { echo "SKIP: no pimpleFoam/LES/vortexShed tutorial at $TUT"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_LP_KEEP:-$(mktemp -d)}
[ -n "${BRAE_LP_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-96s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
CB=$BOUND
[ "$CB" = report ] && CB=1e-8
over() { python3 -c "import sys; sys.exit(0 if '$1' and float('$1') > float('$CB') else 1)"; }

mkdir -p "$W/base"
cp -r "$TUT/0.orig" "$W/base/0"
cp -r "$TUT/constant" "$TUT/system" "$W/base/"
grep -q 'nCorrectors     2;' "$W/base/system/fvSolution" \
    && grep -q 'type            inletOutlet;' "$W/base/0/U" \
    || { echo "FAIL: the tutorial's PIMPLE, relaxation or outlet moved -- the gate's premise moved"; exit 1; }
( cd "$W/base" && m4 system/blockMeshDict.m4 > system/blockMeshDict && blockMesh > log.blockMesh 2>&1 ) \
    || { echo "FAIL: blockMesh"; tail -5 "$W/base/log.blockMesh"; exit 1; }
python3 - "$W/base" <<'EOF'
import re, sys
c = sys.argv[1]
p = c + '/system/controlDict'
s = open(p).read()
i = s.index('\nfunctions')
j = s.index('{', i)
d = 0
for k in range(j, len(s)):
    d += {'{': 1, '}': -1}.get(s[k], 0)
    if d == 0:
        break
s = s[:i] + s[k + 1:]
for key, v in (('endTime', '0.003'), ('deltaT', '0.001'), ('writeControl', 'timeStep'), ('writeInterval', '1'),
               ('writeFormat', 'ascii'), ('writePrecision', '17')):
    s, n = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', s)
    assert n == 1, key
if not re.search(r'(?m)^adjustTimeStep', s):
    s += '\nadjustTimeStep  no;\n'
open(p, 'w').write(s)
f = c + '/system/fvSolution'
t = open(f).read()
i = t.index('solvers')
j = t.index('PIMPLE')
blk = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', t[i:j])
blk = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', blk)
blk = re.sub(r'(\bsolver\s+[^;]+;)', r'\g<1>\n        maxIter         5000;', blk)
r = t[:i] + blk + t[j:]
k0 = r.index('relaxationFactors')
k1 = r.index('{', k0)
d = 0
for k2 in range(k1, len(r)):
    d += {'{': 1, '}': -1}.get(r[k2], 0)
    if d == 0:
        break
r = r[:k0] + r[k2 + 1:]
r, n = re.subn(r'(nOuterCorrectors\s+)5;', r'\g<1>1;', r)
assert n == 1
open(f, 'w').write(r)
up = c + '/0/U'
u = open(up).read()
oi = u.index('\n    outlet')
oj = u.index('}', oi)
blk2, n = re.subn(r'value\s+uniform \(0 0 0\);', 'value           uniform (0.025 0 0);', u[oi:oj])
assert n == 1
open(up, 'w').write(u[:oi] + blk2 + u[oj:])
EOF
stage() { mkdir -p "$1"; cp -r "$W/base/0" "$W/base/constant" "$W/base/system" "$1/"; }
les()   # <case> <model> <delta> <coeffs line>
{
    python3 - "$1/constant/turbulenceProperties" "$2" "$3" "$4" <<'EOF'
import re, sys
p, model, delta, coeffs = sys.argv[1:5]
s = open(p).read()
i = s.index('\nLES')
j = s.index('{', i)
d = 0
for k in range(j, len(s)):
    d += {'{': 1, '}': -1}.get(s[k], 0)
    if d == 0:
        break
new = '\nLES\n{\n    LESModel        %s;\n    turbulence      on;\n    printCoeffs     on;\n    delta           %s;\n%s\n}\n' % (model, delta, coeffs)
open(p, 'w').write(s[:i] + new + s[k + 1:])
EOF
}
stage "$W/L1"
les "$W/L1" Smagorinsky cubeRootVol '    cubeRootVolCoeffs { deltaCoeff 2.0; }'
stage "$W/L2"
les "$W/L2" WALE cubeRootVol '    cubeRootVolCoeffs { deltaCoeff 2.0; }'
stage "$W/L3"
les "$W/L3" Smagorinsky vanDriest '    vanDriestCoeffs { delta cubeRootVol; cubeRootVolCoeffs { deltaCoeff 2.0; } }'
grep -q '^simulationType\s*LES;' "$W/base/constant/turbulenceProperties" || { echo "FAIL: the case is not LES"; exit 1; }
! grep -q relaxationFactors "$W/base/system/fvSolution" || { echo "FAIL: relaxationFactors still there"; exit 1; }
ofrun() { ( cd "$1" && nice -n 10 pimpleFoam > log 2>&1 ); }
brrun() { local d=$1; shift; ( cd "$d" && env "$@" "$BIN" -case . > log 2>&1 ); }
entry() { python3 "$CMP" "$1" "$2" "$3" "$4" | awk -v e="$5" '$3 == e {print $10}'; }
TIMES=0.001,0.002,0.003

fields() { echo "p U nut"; }

for a in L1 L2 L3; do
    cp -r "$W/$a" "$W/$a-of"
    cp -r "$W/$a" "$W/$a-br"
    ofrun "$W/$a-of" || { echo "FAIL: OpenFOAM $a"; tail -5 "$W/$a-of/log"; exit 1; }
    brrun "$W/$a-br" || { say "$a: brae runs" FAIL; grep -v NOTICE "$W/$a-br/log" | tail -3 | sed 's/^/      /'; continue; }
    # shellcheck disable=SC2046
    python3 "$CMP" "$W/$a-of" "$W/$a-br" "$TIMES" $(fields $a) > "$W/$a.cmp"
    sed 's/^/      /' "$W/$a.cmp"
    # nut's patch entries on the larger of their own scale and nut's internal one (header)
    m=$(python3 - "$W/$a.cmp" <<'EOF'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
# a missing file, an entry written on one side only, sizes that differ: no rel, and never a pass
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
)
    if [ "$BOUND" = report ]; then
        say "$a: worst entry over steps 1-3, rel $m (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$m') <= float('$BOUND') else 1)" \
            && say "$a: every entry of $(fields $a | tr ' ' ',') at steps 1-3 within $BOUND (worst $m)" PASS \
            || say "$a: every entry of $(fields $a | tr ' ' ',') at steps 1-3 within $BOUND (worst $m)" FAIL
    fi
done

control()   # <name> <arm> <time> <field> <entry>
{
    local name=$1 arm=$2 t=$3 f=$4 e=$5
    rm -rf "$W/$arm-$name"
    cp -r "$W/$arm" "$W/$arm-$name"
    brrun "$W/$arm-$name" "BRAE_CONTROL_$name=1" || { say "control $name: brae ran" FAIL; return; }
    local r
    r=$(entry "$W/$arm-of" "$W/$arm-$name" "$t" "$f" "$e")
    over "$r" && say "control $name: $arm $f $e at $t goes red (rel $r)" PASS \
              || say "control $name: $arm $f $e at $t goes red (rel ${r:-none})" FAIL
}
control LES_PATCH_NUT_EXTRAPOLATED L1 0.003 nut internal
control VANDRIEST_GEOMETRIC L3 0.001 nut internal

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
