#!/usr/bin/env bash
# kOmegaSST's first SIMPLE iteration against real OpenFOAM v2412 on incompressible/simpleFoam/squareBend, whose k inlet is a
# turbulentIntensityKineticEnergyInlet: where k's updateCoeffs runs against F1.
#
# WHAT IT HOLDS. kOmegaSSTBase::correct takes CDkOmega and F1 (kOmegaSSTBase.C:556-560) before kEqn's fvMatrix constructor
# runs k's updateCoeffs (:600). F1's patch half reads k's snGrad through fvc::grad(k)'s patch value
# (gaussGrad::correctBoundaryConditions) under the coefficients the LAST updateCoeffs left: on the first iteration the
# dictionary constructor's, valueFraction 0, so snGrad 0 on the intensity inlet. brae's steady step switched k's inlet first
# (valueFraction 1, refValue 1.5 (0.05 |U|)^2 = 0.375), so F1 there read (0.375 - 1) deltaCoeffs: 0.033 on the inlet face
# of cell 6020 where OpenFOAM's is 0.996, and through alphaK and alphaOmega the two equations' boundary diffusivities on the
# inlet. Now k's update runs where kEqn is constructed (device_simple_foam.cu, deviceKOmegaSSTCorrect's kUpdateAtKEqn).
#
# THE FIXTURE, squareBend as Allrun.pre leaves it (blockMesh, topoSet), with each change said here:
#   - kOmegaSST in place of kEpsilon: omega uniform 2222.2222222222222 (epsilon 200 over 0.09 k), its inlet a
#     turbulentMixingLengthFrequencyInlet with the epsilon inlet's mixingLength 0.005, outlet inletOutlet, walls
#     omegaWallFunction; wallDist meshWave. k, U, p and nut as shipped;
#   - div(phi,U) Gauss linearUpwind grad(U) for limitedLinearV 1: from rest the limiter's ratio is 0/0 in every cell, and
#     its round-off ties are not a comparison;
#   - one iteration (endTime 1), ASCII at writePrecision 17, the function objects removed;
#   - every linear solve tight (tolerance 1e-12, relTol 0, maxIter 5000) and residualControl emptied. ddtSchemes as shipped
#     (Euler, which simpleFoam's turbulence equations take; ruled out as a cause: the same with steadyState).
# ARMS, every entry of p, U, k, omega and nut after iteration 1, each on its own scale (pimple_entry_compare.py):
#   S1  k's inlet as shipped;
#   SK  k's inlet a fixedValue at its intensity value 0.375: nothing to switch, so both orders hold it.
# Judged at iteration 1: from rest this case grows any difference about 100-fold an iteration.
# BOUND: 2e-10 on both arms, a decade above the worst measured. MEASURED (Arrhenius 6030523): S1 1.23e-11 (k), SK 1.74e-11
# (nut). CONTROL, asserted red: BRAE_CONTROL_SST_K_UPDATE_BEFORE_F1=1 on S1, the old order: 2.08e-04 (k).
# BRAE_SST_ORDER_REPORT=1 reports the numbers without judging them.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=2e-10
REPORT=${BRAE_SST_ORDER_REPORT:-}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: OpenFOAM not found at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
source "$OFBASHRC" > /dev/null 2>&1
set -u
command -v simpleFoam > /dev/null 2>&1 || { echo "SKIP: simpleFoam not on the PATH"; exit 77; }
# OpenFOAM's sweep order on U, k and omega (the colour rule's own gate is simple_colour_vs_openfoam)
export BRAE_SIMPLE_CASE_SOLVER=${BRAE_SIMPLE_CASE_SOLVER:-1}
ST=$FOAM_TUTORIALS/incompressible/simpleFoam/squareBend
[ -d "$ST" ] || { echo "SKIP: no squareBend tutorial"; exit 77; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT
fail=0
say()   # <text> <PASS|FAIL|INFO>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}

# the staging's premise: what squareBend's inlets are
grep -q 'type            turbulentIntensityKineticEnergyInlet;' "$ST/0.orig/k" \
    && grep -q 'intensity       0.05;' "$ST/0.orig/k" \
    && grep -q 'mixingLength    0.005;' "$ST/0.orig/epsilon" \
    && grep -q 'value uniform (10 0 0);' "$ST/0.orig/U" \
    || { echo "FAIL: squareBend's inlets moved; the staging's premise moved"; exit 1; }

stage()   # <dir> [sk]
{
    local d=$1
    mkdir -p "$d/constant/triSurface"
    cp -r "$ST/0.orig" "$d/0"
    cp -r "$ST/constant/." "$d/constant/"
    cp -r "$ST/system" "$d/"
    cp -f "$FOAM_TUTORIALS/resources/geometry/angledPlane.obj.gz" "$d/constant/triSurface/"
    python3 - "$d" "${2:-}" <<'EOF'
import os, re, sys
d, arm = sys.argv[1], sys.argv[2]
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
for key, v in (('startFrom', 'startTime'), ('endTime', '1'), ('writeControl', 'timeStep'), ('writeInterval', '1'),
               ('writeFormat', 'ascii'), ('writePrecision', '17'), ('writeCompression', 'off'), ('timePrecision', '6')):
    c, n = re.subn(r'(?m)^%s\s+[^;]*;' % key, key.ljust(15) + ' ' + v + ';', c)
    assert n == 1, key
open(p, 'w').write(c)
p = d + '/system/fvSchemes'
f = open(p).read()
f, n = re.subn(r'div\(phi,U\)\s+Gauss limitedLinearV 1;', 'div(phi,U)      Gauss linearUpwind grad(U);', f)
assert n == 1
assert 'div(phi,omega)' in f and 'wallDist' not in f
f += '\nwallDist\n{\n    method          meshWave;\n}\n'
open(p, 'w').write(f)
p = d + '/system/fvSolution'
s = open(p).read()
i, j = s.index('solvers'), s.index('SIMPLE')
blk = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', s[i:j])
blk = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', blk)
blk = re.sub(r'(\bsolver\s+[^;]+;)', r'\g<1>\n        maxIter         5000;', blk)
s = s[:i] + blk + s[j:]
s = re.sub(r'residualControl\s*\{[^{}]*\}', 'residualControl\n    {\n    }', s)
assert '"(epsilon|omega)"' in s
open(p, 'w').write(s)
def patch(name, body):
    return '    %s\n    {\n%s    }\n' % (name, ''.join('        %s %s;\n' % (k.ljust(15), v) for k, v in body))
om = [patch('inlet', [('type', 'turbulentMixingLengthFrequencyInlet'), ('mixingLength', '0.005'), ('value', '$internalField')]),
      patch('outlet', [('type', 'inletOutlet'), ('inletValue', '$internalField'), ('value', '$internalField')]),
      patch('walls', [('type', 'omegaWallFunction'), ('value', '$internalField')])]
open(d + '/0/omega', 'w').write(
    'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       volScalarField;\n    object      omega;\n}\n\n'
    'dimensions      [0 0 -1 0 0 0 0];\n\ninternalField   uniform 2222.2222222222222;\n\nboundaryField\n{\n%s}\n' % ''.join(om))
os.remove(d + '/0/epsilon')
p = d + '/constant/turbulenceProperties'
s, n = re.subn(r'RASModel\s+kEpsilon;', 'RASModel        kOmegaSST;', open(p).read())
assert n == 1
open(p, 'w').write(s)
if arm == 'sk':
    p = d + '/0/k'
    t = open(p).read()
    b = t.index('boundaryField')
    m = re.compile(r'\n(\s*)inlet\s*\{(.*?)\n\1\}', re.S).search(t, b)
    assert m, 'inlet'
    s0 = m.group(1)
    t = t[:m.start()] + '\n%sinlet\n%s{\n%s    type            fixedValue;\n%s    value           uniform 0.375;\n%s}' % (s0, s0, s0, s0, s0) + t[m.end():]
    open(p, 'w').write(t)
EOF
    [ $? = 0 ] || { echo "FAIL: staging $d"; exit 1; }
    ( cd "$d" && blockMesh > log.blockMesh 2>&1 && topoSet > log.topoSet 2>&1 ) || { echo "FAIL: meshing $d"; exit 1; }
}

worst()   # <oracle> <brae>: the worst entry of p U k omega nut at iteration 1, "<rel> <field> <entry>"
{
    python3 "$CMP" "$1" "$2" 1 p U k omega nut | awk '$1 == "MAX" { print $2, $4, $5 }'
}

arm()   # <label> <dir> [env...]: brae on a fresh copy of the staged arm, judged against the arm's OpenFOAM
{
    local label=$1 d=$2
    shift 2
    rm -rf "$d-br"
    cp -r "$d" "$d-br"
    if ! ( cd "$d-br" && env "$@" timeout 1800 "$BIN" -case . > log 2>&1 ); then
        echo "RUN $(grep -v NOTICE "$d-br/log" | tail -1)"
        return
    fi
    worst "$d-of" "$d-br"
}

for a in S1 SK; do
    stage "$W/$a" $([ $a = SK ] && echo sk)
    cp -r "$W/$a" "$W/$a-of"
    ( cd "$W/$a-of" && simpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM on $a"; tail -5 "$W/$a-of/log"; exit 1; }
done

judge()   # <label> <"rel field entry" | "RUN ..."> <hold|red>
{
    set -- "$1" $2 "${3}"
    local label=$1
    if [ "$2" = RUN ]; then
        say "$label: brae runs" FAIL
        return
    fi
    local rel=$2 where="$3 $4" want=${!#}
    if [ -n "$REPORT" ]; then
        say "$label: worst rel $rel ($where) (report only)" INFO
    elif [ "$want" = hold ]; then
        python3 -c "import sys; sys.exit(0 if float('$rel') <= float('$BOUND') else 1)" \
            && say "$label within $BOUND (worst $rel, $where)" PASS || say "$label within $BOUND (worst $rel, $where)" FAIL
    else
        python3 -c "import sys; sys.exit(0 if float('$rel') > float('$BOUND') else 1)" \
            && say "control $label goes red (worst $rel, $where)" PASS || say "control $label goes red (worst $rel, $where)" FAIL
    fi
}

judge "S1: squareBend, kOmegaSST, k's intensity inlet, every entry at iteration 1" "$(arm S1 "$W/S1")" hold
judge "SK: the same with k's inlet fixed at 0.375" "$(arm SK "$W/SK")" hold
judge "SST_K_UPDATE_BEFORE_F1: S1" "$(arm S1c "$W/S1" BRAE_CONTROL_SST_K_UPDATE_BEFORE_F1=1)" red

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
