#!/usr/bin/env bash
# pimpleFoam's outer loop on incompressible/pimpleFoam/LES/vortexShed run laminar, step by step against OpenFOAM v2412.
#
# WHAT IT HOLDS. Two things the loop does between and inside its outer iterations:
#   (a) p.relax() blends p with prevIter() (GeometricField::relax, GeometricField.C:1099-1114), which storePrevIterFields
#       stores ONCE an outer iteration, before the momentum predictor (pimpleControl.C:243, 259). With two pressure
#       correctors the second relaxes toward the iteration's start. brae relaxed toward p as each corrector found it.
#   (b) fvc::grad(U) inside the momentum assembly reads U's patch values as the last evaluate left them, after the
#       assembly's updateCoeffs has switched an inletOutlet's valueFraction; at the first assembly after a read that is
#       the file's `value` (inletOutletFvPatchField's constructor keeps it). brae re-derived the faces from the new
#       valueFraction and the cells.
# vortexShed carries both: relaxationFactors { nuTilda 0.8; U 0.8; p 0.8; ".*Final" 1.0; } (the old flat form: p is
# field-relaxed on the non-final correctors only, solution.C:82-104), nCorrectors 2, and an outlet `inletOutlet` with
# value (0 0 0) over cells at 0.025.
#
# THE CASE. The tutorial meshed as its Allrun does (m4, blockMesh; serial), laminar, function objects removed, fixed
# deltaT 0.01 for 3 steps, every step written at writePrecision 17, every linear solve tight (tolerance 1e-12, relTol 0,
# maxIter 5000). brae's pressure solve is its AMG-PCG, OpenFOAM's GAMG.
#   R1  as shipped but laminar: nOuterCorrectors 5, nCorrectors 2, the flat relaxationFactors
#   R2  nOuterCorrectors 1 and no relaxationFactors: one pass of the loop, which nothing later corrects
#
# CHECKS, each entry of p and U (the internal field and every patch's value) at 0.01, 0.02, 0.03 on its own scale
# (tests/pimple_entry_compare.py): rel <= BOUND. Premise: OpenFOAM's 0/U outlet `value` differs from its cells.
# Controls, each must make its entry exceed the bound:
#   BRAE_CONTROL_P_RELAX_CORRECTOR_BASELINE=1   R1, p internal at 0.01 (p relaxed toward each corrector's start)
#   BRAE_CONTROL_IO_GRAD_REDERIVED=1             R2, U internal at 0.01 (the outlet re-derived at the assembly)
# MEASURED (Arrhenius, one GH200, OpenFOAM v2412 serial, 2026-11-29, job 5899337): worst entry over steps 1-3 R1 3.9e-10,
# R2 2.6e-10, so BOUND 1e-8 is 25 times above; develop b739ee0a R1 1.8e+01, R2 3.7e-03. Controls: P_RELAX_CORRECTOR_BASELINE
# 9.8e-01, IO_GRAD_REDERIVED 3.7e-03. 42 s.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, m4, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_VS_BOUND:-1e-8}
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
W=${BRAE_VS_KEEP:-$(mktemp -d)}
[ -n "${BRAE_VS_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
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
    && grep -q '".\*Final"        1.0;' "$W/base/system/fvSolution" \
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
for key, v in (('endTime', '0.03'), ('deltaT', '0.01'), ('writeControl', 'timeStep'), ('writeInterval', '1'),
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
open(f, 'w').write(t[:i] + blk + t[j:])
tp = c + '/constant/turbulenceProperties'
u = open(tp).read()
u2, n = re.subn(r'(?m)^simulationType\s+LES;', 'simulationType laminar;', u)
assert n == 1
open(tp, 'w').write(u2)
EOF
stage() { mkdir -p "$1"; cp -r "$W/base/0" "$W/base/constant" "$W/base/system" "$1/"; }
stage "$W/R1"
stage "$W/R2"
sed -i -E 's/(nOuterCorrectors\s+)5;/\11;/' "$W/R2/system/fvSolution"
python3 - "$W/R2/system/fvSolution" <<'EOF'
import sys
p = sys.argv[1]
s = open(p).read()
i = s.index('relaxationFactors')
j = s.index('{', i)
d = 0
for k in range(j, len(s)):
    d += {'{': 1, '}': -1}.get(s[k], 0)
    if d == 0:
        break
open(p, 'w').write(s[:i] + s[k + 1:])
EOF
grep -q 'nOuterCorrectors 1;' "$W/R2/system/fvSolution" && ! grep -q relaxationFactors "$W/R2/system/fvSolution" \
    || { echo "FAIL: R2 staging"; exit 1; }
ofrun() { ( cd "$1" && nice -n 10 pimpleFoam > log 2>&1 ); }
brrun() { local d=$1; shift; ( cd "$d" && env "$@" "$BIN" -case . > log 2>&1 ); }
entry() { python3 "$CMP" "$1" "$2" "$3" "$4" | awk -v e="$5" '$3 == e {print $10}'; }
TIMES=0.01,0.02,0.03

# Premise: the outlet's file value is not the cells'
if grep -A3 -E '^\s*outlet' "$W/base/0/U" | grep -q 'value           uniform (0 0 0);' \
    && grep -q '^internalField   uniform (0.025 0 0);' "$W/base/0/U"; then
    say "premise: 0/U's outlet value (0 0 0) is not its cells' (0.025 0 0)" PASS
else
    say "premise: 0/U's outlet value (0 0 0) is not its cells' (0.025 0 0)" FAIL
fi

for a in R1 R2; do
    cp -r "$W/$a" "$W/$a-of"
    cp -r "$W/$a" "$W/$a-br"
    ofrun "$W/$a-of" || { echo "FAIL: OpenFOAM $a"; tail -5 "$W/$a-of/log"; exit 1; }
    brrun "$W/$a-br" || { say "$a: brae runs" FAIL; grep -v NOTICE "$W/$a-br/log" | tail -3 | sed 's/^/      /'; continue; }
    python3 "$CMP" "$W/$a-of" "$W/$a-br" "$TIMES" p U > "$W/$a.cmp"
    sed 's/^/      /' "$W/$a.cmp"
    m=$(awk '/^MAX/{print $2}' "$W/$a.cmp")
    if [ "$BOUND" = report ]; then
        say "$a: worst entry of p,U over steps 1-3, rel $m (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$m') <= float('$BOUND') else 1)" \
            && say "$a: every entry of p,U at steps 1-3 within $BOUND (worst $m)" PASS \
            || say "$a: every entry of p,U at steps 1-3 within $BOUND (worst $m)" FAIL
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
control P_RELAX_CORRECTOR_BASELINE R1 0.01 p internal
control IO_GRAD_REDERIVED R2 0.01 U internal

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
