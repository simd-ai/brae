#!/usr/bin/env bash
# pimpleFoam's LES filter width against OpenFOAM v2412, on incompressible/pimpleFoam/LES/vortexShed (2-D).
#
# WHAT IT HOLDS. cubeRootVolDelta is deltaCoeff*cbrt(V) on a 3-D mesh and deltaCoeff*sqrt(V/thickness) on a 2-D one, the
# thickness the bounding-box span in the direction an empty (or wedge) patch knocks out (cubeRootVolDelta.C:48-75), and
# deltaCoeff comes from optionalSubDict("cubeRootVolCoeffs"), default 1 (:101-108). brae's device took cbrt(V) for
# cubeRootVol whatever the coefficient and the mesh. It also set maxDeltaxyz for the SA and SST families only, so a
# Smagorinsky or WALE case naming it ran cbrt(V): that pair is refused by name now, because those models' nut on a
# `calculated` patch is not yet OpenFOAM's (LESdelta's boundary is SMALL there, so OpenFOAM's nut_b is ~1e-35 and its
# nuEff_b is nu; brae's is the cells' nuEff), which holds a Smagorinsky staging of this case 2.4e-05 off by step 3 whatever
# the delta (Arrhenius 5899516) -- a gate for the pair cannot pass until that is ported.
#
# THE CASE. The tutorial meshed as its Allrun does (m4, blockMesh; serial), function objects removed, fixed deltaT 0.001 for
# 3 steps (the tutorial's 0.01 starts at a Courant number of 10, at which the unrelaxed staging below runs away in OpenFOAM
# itself: Smagorinsky's Courant number reached 26 by step 3, Arrhenius 5899481), every step written at writePrecision 17,
# every linear solve tight (tolerance 1e-12, relTol 0, maxIter 5000). Two
# things are staged out because they are not what this gate is about and each holds the flow off OpenFOAM by itself
# (tests/pimple_vortexshed_laminar_vs_openfoam.sh): relaxationFactors removed, and U's outlet `value` set to the cells'
# (0.025 0 0), so the first assembly's gradient sees the same patch value in both codes. And nOuterCorrectors 1: without
# the relaxation, the tutorial's five outer correctors at its Courant number of 10 diverge in OpenFOAM itself (Smagorinsky
# with maxDeltaxyz: U's solve at 1e+18 in the fifth outer iteration of step 1, Arrhenius 5899403).
#   D1  the tutorial's SpalartAllmarasDDES, with the geometric delta its vanDriest wraps: cubeRootVol, deltaCoeff 2
#   D2  Smagorinsky, delta maxDeltaxyz: refused by name at start-up, nothing written
#
# CHECKS on D1, each entry of p, U, nut and nuTilda at 0.001, 0.002, 0.003 on its own scale (tests/pimple_entry_compare.py):
# rel <= BOUND -- but nut's patch entries on the larger of their own scale and nut's internal one: on the cylinder the
# Spalding wall function gives nut ~1e-14 at the start, where a difference of 1e-17 reads 3.5e-03 on its own scale
# (Arrhenius 5899481; of-patterns 15). Control, which must make nut's internal field exceed the bound:
#   BRAE_CONTROL_LES_DELTA_CBRT=1   cbrt(V) under cubeRootVol, and maxDeltaxyz for SA and SST only, as before
# MEASURED (Arrhenius, one GH200, OpenFOAM v2412 serial, 2026-11-29, jobs 5899516 and 5899635, identical): D1 worst entry over
# steps 1-3 1.7e-09 (develop b739ee0a 1.2e-03), so BOUND 1e-8 is six times above; control 4.5e-04. D2: develop runs it on
# cbrt(V), this change refuses it by name.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, m4, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_LD_BOUND:-1e-8}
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
W=${BRAE_LD_KEEP:-$(mktemp -d)}
[ -n "${BRAE_LD_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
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
stage "$W/D1"
les "$W/D1" SpalartAllmarasDDES cubeRootVol '    cubeRootVolCoeffs { deltaCoeff 2.0; }'
stage "$W/D2"
les "$W/D2" Smagorinsky maxDeltaxyz ''
grep -q '^simulationType\s*LES;' "$W/base/constant/turbulenceProperties" || { echo "FAIL: the case is not LES"; exit 1; }
! grep -q relaxationFactors "$W/base/system/fvSolution" || { echo "FAIL: relaxationFactors still there"; exit 1; }
ofrun() { ( cd "$1" && nice -n 10 pimpleFoam > log 2>&1 ); }
brrun() { local d=$1; shift; ( cd "$d" && env "$@" "$BIN" -case . > log 2>&1 ); }
entry() { python3 "$CMP" "$1" "$2" "$3" "$4" | awk -v e="$5" '$3 == e {print $10}'; }
TIMES=0.001,0.002,0.003

fields() { echo "p U nut nuTilda"; }

for a in D1; do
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
control LES_DELTA_CBRT D1 0.001 nut internal

# D2: refused by name before anything is written
rm -rf "$W/D2-br"
cp -r "$W/D2" "$W/D2-br"
if brrun "$W/D2-br"; then
    say "D2: brae refuses maxDeltaxyz under Smagorinsky" FAIL
elif grep -q "LES delta 'maxDeltaxyz' under Smagorinsky is not ported" "$W/D2-br/log" && [ ! -d "$W/D2-br/0.001" ]; then
    say "D2: brae refuses maxDeltaxyz under Smagorinsky by name, writing nothing" PASS
else
    say "D2: brae refuses maxDeltaxyz under Smagorinsky by name, writing nothing" FAIL
    grep -v NOTICE "$W/D2-br/log" | tail -3 | sed 's/^/      /'
fi

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
