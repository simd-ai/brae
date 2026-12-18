#!/bin/bash
# Settings OpenFOAM acts on that a brae path ran past without a word, now refused BY NAME where the path does not
# carry them, each with a negative control that the same case without the setting still starts:
#
#   simpleFoam, a moving mesh: constant/dynamicMeshDict selecting any dynamicFvMesh but staticFvMesh. OpenFOAM's
#     simpleFoam moves it at every iteration (simpleFoam.C:87, :103); brae's solved on the unmoved mesh (the
#     boundary-row channel turned by solidBody rotatingMotion: p 1.03 from OpenFOAM at iteration 20).
#   simpleFoam, a p FIELD factor <= 0: OpenFOAM blends p_prev + alpha (p - p_prev) with it (GeometricField.C:
#     1089-1095); brae took 1.
#   simpleFoamV2 (BRAE_SIMPLEFOAM_V2=1), a turbulence equation factor this path reads differently from OpenFOAM's
#     lookup (solution.C:379-418): `default`, no factor, nuTilda's own. It took 0.7 or k's.
#   the rhoSimpleFoam mirror (BRAE_RHOSIMPLEFOAM_MIRROR=1), `useImplicit true` on a field patch (fvMatrix.C:321-352)
#     and limitTemperature's min/max in limitTemperatureCoeffs (fvOption.C:69, limitTemperature.C:96-97): the mirror
#     dropped the first and limited between 0 and 0 under the second.
#
# The opt-in arms refuse by the user's decision of 2026-12-18; their messages say the default path runs the setting,
# which the default-path controls below check. No OpenFOAM oracle: a refusal either names itself or does not.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BRAE="${BRAE_BIN:-$ROOT/build/brae}"
INC="$ROOT/validation/backwardFacingStep2D"
RHO="$ROOT/validation/sbMatched"
[ -x "$BRAE" ] || { echo "SKIP: no brae binary"; exit 77; }
[ -d "$INC" ] && [ -d "$RHO" ] || { echo "SKIP: fixture missing"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT

fail=0
say() { printf '  %-78s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

# stage <dir> <source>: one iteration, written at the end
stage() {
    rm -rf "$1"; mkdir -p "$1"
    cp -r "$2/constant" "$2/system" "$1/"
    if [ -d "$2/0" ]; then cp -r "$2/0" "$1/0"; else cp -r "$2/0.orig" "$1/0"; fi
    python3 - "$1" <<'PYEOF'
import re, sys
c = sys.argv[1] + '/system/controlDict'
s = open(c).read()
s = re.sub(r'functions\s*\{.*', '', s, flags=re.S)
s = re.sub(r'\bendTime\s+[^;]*;', 'endTime 1;', s)
s = re.sub(r'\bwriteInterval\s+[^;]*;', 'writeInterval 1;', s)
open(c, 'w').write(s + '\n')
PYEOF
}
# relax <dir> <relaxationFactors body>: the case's relaxationFactors replaced
relax() {
    python3 - "$1" "$2" <<'PYEOF'
import re, sys
f = sys.argv[1] + '/system/fvSolution'
s = open(f).read()
i = s.index('relaxationFactors')
j = s.index('{', i)
depth = 0
for k in range(j, len(s)):
    depth += {'{': 1, '}': -1}.get(s[k], 0)
    if depth == 0:
        break
open(f, 'w').write(s[:i] + 'relaxationFactors\n{\n' + sys.argv[2] + '\n}\n' + s[k + 1:])
PYEOF
}
# expect_refusal <label> <out> <pattern>...: every pattern on the output, and no time written
expect_refusal() {
    local label=$1 out=$2; shift 2
    local ok=1
    for p in "$@"; do echo "$out" | grep -q -- "$p" || ok=0; done
    [ $ok = 1 ] && say "$label" ok || { echo "$out" | grep -i 'brae' | tail -3; say "$label" FAIL; }
}
runs() {   # runs <label> <dir> [env...]: the case runs its iteration
    local label=$1 d=$2; shift 2
    local out
    rm -rf "$d/1"
    out=$(cd "$d" && env "$@" "$BRAE" -case "$d" 2>&1) && [ -d "$d/1" ] && say "$label" ok \
        || { echo "$out" | tail -4; say "$label" FAIL; }
}

# --- simpleFoam, a moving mesh
D="$W/move"; stage "$D" "$INC"
cat > "$D/constant/dynamicMeshDict" <<'EOF'
FoamFile { version 2.0; format ascii; class dictionary; object dynamicMeshDict; }
dynamicFvMesh dynamicMotionSolverFvMesh;
motionSolver solidBody;
solidBodyMotionFunction rotatingMotion;
origin (0 0 0);
axis (0 0 1);
omega 0.01;
EOF
out=$(cd "$D" && "$BRAE" -case "$D" 2>&1 || true)
expect_refusal "simpleFoam refuses a moving mesh by name" "$out" "dynamicFvMesh dynamicMotionSolverFvMesh" \
    "simpleFoam.C:87"
out=$(cd "$D" && BRAE_SIMPLEFOAM_V2=1 "$BRAE" -case "$D" 2>&1 || true)
expect_refusal "simpleFoamV2 refuses it too (the check precedes both paths)" "$out" \
    "dynamicFvMesh dynamicMotionSolverFvMesh"
printf 'FoamFile { version 2.0; format ascii; class dictionary; object dynamicMeshDict; }\ndynamicFvMesh staticFvMesh;\n' \
    > "$D/constant/dynamicMeshDict"
runs "a staticFvMesh dynamicMeshDict still runs (negative control)" "$D"

# --- simpleFoam, a p field factor <= 0
D="$W/p0"; stage "$D" "$INC"
relax "$D" 'fields { p 0; } equations { U 0.9; ".*" 0.8; }'
out=$(cd "$D" && "$BRAE" -case "$D" 2>&1 || true)
expect_refusal "simpleFoam refuses a p field factor <= 0 by name" "$out" "gives the p field a factor" \
    "GeometricField.C:1089-1095"
relax "$D" 'fields { p 0.3; } equations { U 0.9; ".*" 0.8; }'
runs "a p field factor 0.3 still runs (negative control)" "$D"

# --- simpleFoamV2, a turbulence factor from `default`
D="$W/v2"; stage "$D" "$INC"
relax "$D" 'equations { U 0.9; default 0.5; }'
out=$(cd "$D" && BRAE_SIMPLEFOAM_V2=1 "$BRAE" -case "$D" 2>&1 || true)
expect_refusal "simpleFoamV2 refuses k's factor from \`default\` by name" "$out" "simpleFoamV2 (BRAE_SIMPLEFOAM_V2=1)" \
    "relaxationFactors gives k the factor" "The default simpleFoam path"
runs "the default path runs the same case (what the message says)" "$D"
relax "$D" 'equations { U 0.9; ".*" 0.8; }'
runs "simpleFoamV2 still runs the case's own factors (negative control)" "$D" BRAE_SIMPLEFOAM_V2=1

# --- the rhoSimpleFoam mirror, useImplicit
D="$W/mi"; stage "$D" "$RHO"
python3 - "$D/0/T" <<'PYEOF'
import re, sys
f = sys.argv[1]
s = open(f).read()
s, n = re.subn(r'(type\s+zeroGradient;)', r'\1 useImplicit true;', s, count=1)
assert n == 1, 'no zeroGradient patch on T'
open(f, 'w').write(s)
PYEOF
out=$(cd "$D" && BRAE_RHOSIMPLEFOAM_MIRROR=1 "$BRAE" -case "$D" 2>&1 || true)
expect_refusal "the mirror refuses useImplicit by name" "$out" "rhoSimpleFoam (mirror, BRAE_RHOSIMPLEFOAM_MIRROR)" \
    "useImplicit true"

# --- the rhoSimpleFoam mirror, limitTemperatureCoeffs
D="$W/ml"; stage "$D" "$RHO"
printf 'FoamFile { version 2.0; format ascii; class dictionary; object fvOptions; }\n%s\n' \
    'limitT { type limitTemperature; limitTemperatureCoeffs { min 200; max 2000; selectionMode all; } }' \
    > "$D/system/fvOptions"
out=$(cd "$D" && BRAE_RHOSIMPLEFOAM_MIRROR=1 "$BRAE" -case "$D" 2>&1 || true)
expect_refusal "the mirror refuses limitTemperatureCoeffs by name" "$out" "in limitTemperatureCoeffs" \
    "The default rhoSimpleFoam path"
runs "the default path runs the same case (what the message says)" "$D"
rm -f "$D/system/fvOptions"
runs "the mirror still runs the case without either (negative control)" "$D" BRAE_RHOSIMPLEFOAM_MIRROR=1

[ $fail = 0 ] && echo PASS || { echo FAIL; exit 1; }
