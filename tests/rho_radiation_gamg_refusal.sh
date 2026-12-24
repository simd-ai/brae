#!/usr/bin/env bash
# brae's rhoSimpleFoam REFUSES radiation together with a GAMG entry on U, the energy or the turbulence, and names
# the field. brae runs a GAMG entry on those fields as PBiCGStab with a diagonal preconditioner; with radiation that
# substitution diverges where OpenFOAM's GAMG converges. MEASURED on squareBend with P1 and qr-coupled walls, the
# case's own tolerances, 50 iterations: OpenFOAM v2412 with GAMG converges; OpenFOAM with U/e/k/epsilon on
# PBiCGStab diagonal fails at iteration 17 (FOAM FATAL ERROR), and brae diverges the same way; with every solve tight
# the two codes agree to 2.6e-6. See gpuRhoSimpleFoam.cu at the refusal.
#
# ARMS, on the P1 fixture of tests/radiation/p1_case.py (arm orth), one iteration each:
#   control   the fixture as built (smoothSolver on U/e/k/epsilon)    runs, no refusal
#   all       "(U|e|k|omega|epsilon)" on GAMG                          refused, naming U
#   energy    e alone on GAMG, the rest as built                       refused, naming e
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BRAE="${BRAE_BIN:-${BUILD:-$ROOT/build}/brae_rhoSimpleFoam}"
OFBASHRC=${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}
[ -x "$BRAE" ] || { echo "SKIP: $BRAE not built"; exit 77; }
set +u
# shellcheck disable=SC1091
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v blockMesh > /dev/null 2>&1 || { echo "SKIP: OpenFOAM's meshers not on PATH"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
rc=0

python3 -B "$ROOT/tests/radiation/p1_case.py" orth "$W/base" P1 || { echo "FAIL: staging the P1 fixture"; exit 1; }
( cd "$W/base" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }
sed -i -E 's/^endTime\s.*/endTime 1;/; s/^writeInterval\s.*/writeInterval 1;/' "$W/base/system/controlDict"

# stage <arm> <python edit of fvSolution's text s>
stage()
{
    cp -r "$W/base" "$W/$1"
    python3 - "$W/$1/system/fvSolution" "$2" <<'PY' || return 1
import sys
p, edit = sys.argv[1], sys.argv[2]
s = open(p).read()
key = '"(U|e|k|omega|epsilon)" { solver smoothSolver; smoother symGaussSeidel; nSweeps 1;'
assert s.count(key) == 1, 'the fixture changed: expected one smoothSolver entry on (U|e|k|omega|epsilon)'
exec(edit)
open(p, 'w').write(s)
PY
}

# arm <name> <expected: runs | refused> <field the refusal names>
arm()
{
    ( cd "$W/$1" && "$BRAE" -case "$W/$1" > log.brae 2>&1 )
    local code=$?
    local pat="solves $3 with GAMG, and the case runs radiation"
    if [ "$2" = runs ]
    then
        if [ $code -eq 0 ] && ! grep -q "with GAMG, and the case runs radiation" "$W/$1/log.brae"
        then
            echo "  ok:   $1 runs (exit 0, no refusal)"
        else
            echo "  FAIL: $1 should run: exit $code"
            tail -5 "$W/$1/log.brae"
            rc=1
        fi
    elif [ $code -ne 0 ] && grep -q "$pat" "$W/$1/log.brae"
    then
        echo "  ok:   $1 refused, naming $3"
    else
        echo "  FAIL: $1 should be refused naming $3: exit $code"
        tail -5 "$W/$1/log.brae"
        rc=1
    fi
}

stage control "pass" || { echo "FAIL: staging control"; exit 1; }
stage all "s = s.replace(key, '\"(U|e|k|omega|epsilon)\" { solver GAMG; smoother GaussSeidel;')" \
    || { echo "FAIL: staging all"; exit 1; }
stage energy "s = s.replace(key, 'e { solver GAMG; smoother GaussSeidel; tolerance 1e-8; relTol 0.1; }\n    ' + key)" \
    || { echo "FAIL: staging energy"; exit 1; }

echo "rho_radiation_gamg_refusal: radiation with a GAMG entry on U, the energy or the turbulence"
arm control runs -
arm all refused U
arm energy refused e
exit $rc
