#!/bin/bash
# Gradient schemes, a convection scheme and two kOmegaSST switches that DeviceSimpleSolver's drivers (simpleFoam,
# pimpleFoam, rhoSimpleFoam's default path) ran past as something else, now refused BY NAME at start-up, each with a
# control that the same case without the setting still runs:
#
#   G1-G4  grad(U) `faceLimited Gauss linear 1`, `cellMDLimited Gauss linear 1`, `Gauss pointLinear`, and grad(p)
#          `cellLimited Gauss linear 1`: the driver's Gauss gradient is Gauss linear, limited by `cellLimited <k>` alone
#          and grad(p) not at all, so each ran as the plain gradient (cellMDLimited under a warning, the rest silently).
#   G5     the gradient div(phi,U)'s LUST names, resolving to `faceLimited Gauss linear 1`: the same, on the correction.
#   D1     div(phi,U) `bounded Gauss limitedLinear 1`: no flag selects OpenFOAM's vector limitedLinear (limitedLinear.C:36,
#          LimitedScheme.H:186-189, the limiter of magSqr(U)); it ran as plain upwind under a "near-equivalent" warning.
#   S1-S3  kOmegaSSTCoeffs `F3 true` (and `F3 on` in the RAS dictionary itself, which OpenFOAM's optionalSubDict reads when
#          there is no kOmegaSSTCoeffs, RASModel.C:72) and `decayControl yes`: read, or unread, and never applied
#          (kOmegaSSTBase.C:103-113, :584, :609).
#   R1     D1 on rhoSimpleFoam's default driver (validation/sbMatched); the OF-mirror arm, which computes it, still runs.
#   P1-P3  pimpleFoam/RAS/pitzDaily: G1, D1 and S1 through the transient driver.
# MEASURED (simpleFoam pitzDaily, 50 iterations, the release build main 96c7f9dd): each of G1-G4, D1 against upwind, S1
# and S3 gave fields byte-identical to the run without the setting, where OpenFOAM's moved U by 2.4e-02, 2.1e-02, 1.0e-02,
# 5.7e-03, 2.4e-01, 1.9e-02 and 8.4e-03; and every arm below ran on that build (Arrhenius 6919370). Refused by the user's
# decision of 2026-12-18. No OpenFOAM oracle: a refusal either names itself before anything is written, or it does not.
# CONTROLS: the base cases run; `grad(U) cellLimited Gauss linear 1` with grad(p) Gauss linear runs (the accepted pair of
# G1-G4); `F3 false; decayControl no;` runs; BRAE_CONTROL_GAUSS_GRAD_UNREFUSED=1 runs G1 (the old path: the refusal, and
# nothing else, is what stopped it).
# Honours BRAE_BIN and OFBASHRC (blockMesh for the pimpleFoam fixture); exits 77 without the binary, a GPU or OpenFOAM.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BRAE="${BRAE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
INC="$ROOT/validation/backwardFacingStep2D"
[ -x "$BRAE" ] || { echo "SKIP: no brae binary"; exit 77; }
[ -d "$INC/constant/polyMesh" ] && [ -d "$ROOT/validation/sbMatched/constant/polyMesh" ] || { echo "SKIP: fixture missing"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: OpenFOAM not found at $OFBASHRC"; exit 77; }
set +u
set --
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v blockMesh > /dev/null 2>&1 || { echo "SKIP: blockMesh not on the PATH"; exit 77; }
PIMPLE=$FOAM_TUTORIALS/incompressible/pimpleFoam/RAS/pitzDaily
[ -d "$PIMPLE" ] || { echo "SKIP: no pimpleFoam/RAS/pitzDaily tutorial"; exit 77; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT

fail=0
say()
{
    printf '  %-96s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}

# stage <dir> <source>: one iteration (simpleFoam) or one step (pimpleFoam), written at the end, no function objects
stage()
{
    rm -rf "$1"
    mkdir -p "$1"
    cp -r "$2/constant" "$2/system" "$1/"
    if [ -d "$2/0" ]; then cp -r "$2/0" "$1/0"; else cp -r "$2/0.orig" "$1/0"; fi
    python3 - "$1" <<'PYEOF'
import re, sys
c = sys.argv[1] + '/system/controlDict'
s = open(c).read()
s = re.sub(r'functions\s*\{.*', '', s, flags=re.S)
if re.search(r'application\s+pimpleFoam', s):
    s = re.sub(r'\bendTime\s+[^;]*;', 'endTime 0.0001;', s)
    s = re.sub(r'\bdeltaT\s+[^;]*;', 'deltaT 0.0001;', s)
    s = re.sub(r'\bwriteControl\s+[^;]*;', 'writeControl timeStep;', s)
    s = re.sub(r'\bwriteInterval\s+[^;]*;', 'writeInterval 1;', s)
    s = re.sub(r'\badjustTimeStep\s+[^;]*;', 'adjustTimeStep no;', s)
else:
    s = re.sub(r'\bendTime\s+[^;]*;', 'endTime 1;', s)
    s = re.sub(r'\bwriteInterval\s+[^;]*;', 'writeInterval 1;', s)
open(c, 'w').write(s + '\n')
PYEOF
}
# edit <file> <python regex> <replacement>: exactly one substitution
edit()
{
    python3 - "$1" "$2" "$3" <<'PYEOF'
import re, sys
f, pat, rep = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(f).read()
s2, n = re.subn(pat, rep.replace('\\n', '\n'), s, count=1, flags=re.S)
assert n == 1, (f, pat)
open(f, 'w').write(s2)
PYEOF
}
grads()   # grads <dir> <gradSchemes body>
{
    edit "$1/system/fvSchemes" 'gradSchemes\s*\{[^}]*\}' "gradSchemes\n{\n$2\n}"
}
# refused <label> <dir> <end-time> <pattern>...: a non-zero exit, every pattern on the output, nothing written
refused()
{
    local label=$1 d=$2 t=$3
    shift 3
    local out rc ok=1
    rm -rf "${d:?}/$t"
    out=$(cd "$d" && "$BRAE" -case "$d" 2>&1)
    rc=$?
    [ $rc -ne 0 ] || ok=0
    for p in "$@"
    do
        echo "$out" | grep -q -F -- "$p" || ok=0
    done
    [ -d "$d/$t" ] && ok=0
    if [ $ok = 1 ]
    then
        say "$label" ok
    else
        echo "$out" | grep -a 'brae' | tail -3
        say "$label (exit $rc)" FAIL
    fi
}
runs()   # runs <label> <dir> <end-time> [env...]: the case runs and writes its end time
{
    local label=$1 d=$2 t=$3
    shift 3
    local out
    rm -rf "${d:?}/$t"
    out=$(cd "$d" && env "$@" "$BRAE" -case "$d" 2>&1) && [ -d "$d/$t" ] && say "$label" ok \
        || { echo "$out" | grep -a 'brae' | tail -4; say "$label" FAIL; }
}

echo "== simpleFoam, validation/backwardFacingStep2D (kOmegaSST, div(phi,U) LUST grad(U))"
D="$W/base"
stage "$D" "$INC"
runs "base case runs (control)" "$D" 1

D="$W/g1"
stage "$D" "$INC"
grads "$D" '    default         Gauss linear;\n    grad(U)         faceLimited Gauss linear 1;'
refused "G1 grad(U) faceLimited Gauss linear 1 refused by name" "$D" 1 \
    'grad(U) resolves to `faceLimited Gauss linear 1`' "cellLimited <k>"
runs "G1 runs under BRAE_CONTROL_GAUSS_GRAD_UNREFUSED=1 (control: the refusal stopped it)" "$D" 1 \
    BRAE_CONTROL_GAUSS_GRAD_UNREFUSED=1

D="$W/g2"
stage "$D" "$INC"
grads "$D" '    default         Gauss linear;\n    grad(U)         cellMDLimited Gauss linear 1;'
refused "G2 grad(U) cellMDLimited Gauss linear 1 refused by name" "$D" 1 \
    'grad(U) resolves to `cellMDLimited Gauss linear 1`'

D="$W/g3"
stage "$D" "$INC"
grads "$D" '    default         Gauss linear;\n    grad(U)         Gauss pointLinear;'
refused "G3 grad(U) Gauss pointLinear refused by name" "$D" 1 \
    'grad(U) resolves to `Gauss pointLinear`' "as Gauss linear"

D="$W/g4"
stage "$D" "$INC"
grads "$D" '    default         Gauss linear;\n    grad(p)         cellLimited Gauss linear 1;'
refused "G4 grad(p) cellLimited Gauss linear 1 refused by name" "$D" 1 \
    'grad(p) resolves to `cellLimited Gauss linear 1`' "no limiter to that gradient"

D="$W/g4c"
stage "$D" "$INC"
grads "$D" '    default         Gauss linear;\n    grad(U)         cellLimited Gauss linear 1;\n    grad(p)         Gauss linear;'
runs "grad(U) cellLimited Gauss linear 1, grad(p) Gauss linear runs (control)" "$D" 1

D="$W/g5"
stage "$D" "$INC"
grads "$D" '    default         Gauss linear;\n    luGrad          faceLimited Gauss linear 1;'
edit "$D/system/fvSchemes" 'div\(phi,U\)[^;]*;' 'div(phi,U)      bounded Gauss LUST luGrad;'
refused "G5 LUST's named gradient faceLimited refused by name" "$D" 1 \
    'luGrad resolves to `faceLimited Gauss linear 1`'

D="$W/d1"
stage "$D" "$INC"
edit "$D/system/fvSchemes" 'div\(phi,U\)[^;]*;' 'div(phi,U)      bounded Gauss limitedLinear 1;'
refused "D1 div(phi,U) Gauss limitedLinear 1 refused by name" "$D" 1 \
    'div(phi,U) resolves to `bounded Gauss limitedLinear 1`' "LimitedScheme.H:186-189"

D="$W/s1"
stage "$D" "$INC"
edit "$D/constant/turbulenceProperties" '(RASModel\s+kOmegaSST;)' '\1\n    kOmegaSSTCoeffs { F3 true; }'
refused "S1 kOmegaSSTCoeffs F3 true refused by name" "$D" 1 'kOmegaSSTCoeffs sets `F3 true`' "kOmegaSSTBase.C:103-113"

D="$W/s2"
stage "$D" "$INC"
edit "$D/constant/turbulenceProperties" '(RASModel\s+kOmegaSST;)' '\1\n    F3 on;'
refused "S2 F3 on in the RAS dictionary (no kOmegaSSTCoeffs) refused by name" "$D" 1 'sets `F3 on`'

D="$W/s3"
stage "$D" "$INC"
edit "$D/constant/turbulenceProperties" '(RASModel\s+kOmegaSST;)' \
    '\1\n    kOmegaSSTCoeffs { decayControl yes; kInf 0.1; omegaInf 100; }'
refused "S3 kOmegaSSTCoeffs decayControl yes refused by name" "$D" 1 'sets `decayControl yes`' "kOmegaSSTBase.C:584"

D="$W/s3c"
stage "$D" "$INC"
edit "$D/constant/turbulenceProperties" '(RASModel\s+kOmegaSST;)' \
    '\1\n    kOmegaSSTCoeffs { F3 false; decayControl no; kInf 0; omegaInf 0; }'
runs "F3 false, decayControl no runs (control)" "$D" 1

echo "== rhoSimpleFoam, validation/sbMatched: the default driver refuses U's limitedLinear, the OF-mirror computes it"
R="$W/r1"
stage "$R" "$ROOT/validation/sbMatched"
edit "$R/system/fvSchemes" 'div\(phi,U\)[^;]*;' 'div(phi,U)      bounded Gauss limitedLinear 1;'
refused "R1 rhoSimpleFoam default driver: div(phi,U) Gauss limitedLinear 1 refused by name" "$R" 1 \
    'div(phi,U) resolves to `bounded Gauss limitedLinear 1`'
runs "R1 runs on the OF-mirror, BRAE_RHOSIMPLEFOAM_MIRROR=1 (control: the shared parse still takes it)" "$R" 1 \
    BRAE_RHOSIMPLEFOAM_MIRROR=1

echo "== pimpleFoam, pimpleFoam/RAS/pitzDaily (kEpsilon, div(phi,U) linearUpwind grad(U))"
P="$W/pbase"
cp -r "$PIMPLE" "$W/psrc"
( cd "$W/psrc" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh on the pimpleFoam fixture"; exit 1; }
stage "$P" "$W/psrc"
runs "base case runs (control)" "$P" 0.0001

P="$W/p1"
stage "$P" "$W/psrc"
grads "$P" '    default         Gauss linear;\n    grad(U)         faceLimited Gauss linear 1;'
refused "P1 grad(U) faceLimited Gauss linear 1 refused by name" "$P" 0.0001 \
    'grad(U) resolves to `faceLimited Gauss linear 1`'

P="$W/p2"
stage "$P" "$W/psrc"
edit "$P/system/fvSchemes" 'div\(phi,U\)[^;]*;' 'div(phi,U)      Gauss limitedLinear 1;'
refused "P2 div(phi,U) Gauss limitedLinear 1 refused by name" "$P" 0.0001 'div(phi,U) resolves to `Gauss limitedLinear 1`'

P="$W/p3"
stage "$P" "$W/psrc"
sed 's/epsilon/omega/g' "$P/0/epsilon" > "$P/0/omega"
edit "$P/constant/turbulenceProperties" 'RASModel\s+kEpsilon;' 'RASModel        kOmegaSST;\n    kOmegaSSTCoeffs { F3 yes; }'
refused "P3 kOmegaSST F3 yes refused by name" "$P" 0.0001 'kOmegaSSTCoeffs sets `F3 yes`'

[ $fail = 0 ] && echo PASS || echo FAIL
exit $fail
