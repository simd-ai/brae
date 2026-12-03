#!/usr/bin/env bash
# The rebuilt simpleFoam (BRAE_SIMPLEFOAM_V2=1) refuses a transported turbulence field's gradient it does not
# compute, by name, and runs the ones it does.
#
# WHY THIS EXISTS. The rebuilt driver computes grad(k) and grad(epsilon|omega) as `Gauss linear` or `cellLimited Gauss
# linear <k>`, with ONE coefficient for the pair, and takes that coefficient for the gradient a `linearUpwind` on the
# field names; its SpalartAllmaras takes no limiter at all. Its envelope checked grad(U) and each div entry's scheme,
# and nothing else: `grad(k) leastSquares` ran as Gauss linear, a linearUpwind gradient limited otherwise than
# grad(k) ran with grad(k)'s coefficient, and a cellLimited grad(nuTilda) ran unlimited -- each under the case's name
# for it. tools/default_audit.py found the site (the least-squares flags #143 added to TurbScalarGradLimits, left
# false at simpleFoamV2.cu's v2GradLim); the envelope now refuses all three by name, which is what makes false the
# case's value there (tools/default_audit_allow.txt).
#
#   ARM A  pitzDaily (kEpsilon), `grad(k) leastSquares`             -> refused, naming grad(k) and leastSquares
#   ARM B  pitzDaily, div(phi,k) linearUpwind on `limitedK`, that entry `cellLimited Gauss linear 1` and grad(k)
#          Gauss linear                                             -> refused, naming the two coefficients
#   ARM C  airFoil2D (SpalartAllmaras), `grad(nuTilda) cellLimited Gauss linear 1` -> refused, naming nuTilda
#   PAIR   pitzDaily with grad(k) and grad(epsilon) both `cellLimited Gauss linear 1` -> RUNS: the refusal is the
#          gradient V2 does not compute, not every gradient entry
#   PAIR   airFoil2D as shipped (linearUpwind grad(nuTilda), default Gauss linear) -> RUNS
#   CONTROL BRAE_CONTROL_V2_TURB_GRAD_UNCHECKED=1 (the check skipped, as before): arm A RUNS -- the arm's refusal is
#          this check and nothing else
#
# Every mutation is checked to have applied: a substitution that matches nothing turns a refusal test into a test
# that the case runs.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILDDIR="${BUILD:-$ROOT/build}"
BIN="$BUILDDIR/brae"
PITZ="$ROOT/validation/pitzDaily"
AIRFOIL="$ROOT/validation/airFoil2D"

[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -d "$PITZ/constant/polyMesh" ] || { echo "SKIP: fixture $PITZ missing"; exit 77; }
[ -d "$AIRFOIL/constant/polyMesh" ] || { echo "SKIP: fixture $AIRFOIL missing"; exit 77; }

W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
fail=0
say()
{
    printf '  %-86s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1 || true
}

stage()   # $1 source, $2 destination: two iterations, nothing written
{
    rm -rf "$2"
    cp -r "$1" "$2"
    rm -rf "$2"/[1-9]* "$2"/log* "$2"/processor*
    sed -i -e 's/^endTime .*/endTime         2;/' -e 's/^writeInterval .*/writeInterval   1000;/' "$2/system/controlDict"
}

# edit FILE OLD NEW: replace the one occurrence of OLD, or stop the test
edit()
{
    python3 - "$1" "$2" "$3" << 'PYEDIT'
import sys
f, old, new = sys.argv[1:4]
s = open(f).read()
if s.count(old) != 1:
    raise SystemExit("edit: %r occurs %d times in %s" % (old, s.count(old), f))
open(f, 'w').write(s.replace(old, new))
PYEDIT
}

GRAD_DEFAULT='    default         Gauss linear;'

run_v2()   # $1 case dir, extra env as further arguments
{
    local d="$1"
    shift
    ( cd "$d" && env BRAE_SIMPLEFOAM_V2=1 "$@" "$BIN" -case . > log 2>&1 )
}

refused()   # $1 label, $2 case dir, $3 text the refusal must carry
{
    run_v2 "$2"
    local rc=$?
    if [ $rc -eq 0 ]
    then
        say "$1: refused" FAIL
        tail -3 "$2/log"
        return
    fi
    if grep -qF -- "$3" "$2/log"
    then
        say "$1: refused by name (exit $rc)" ok
    else
        say "$1: refused by name (exit $rc)" FAIL
        grep -i "blocker\|brae:" "$2/log" | head -4
    fi
}

runs()   # $1 label, $2 case dir, further arguments: env
{
    local label="$1"
    local d="$2"
    shift 2
    run_v2 "$d" "$@"
    if [ $? -eq 0 ] && grep -qE "initial residual = [1-9]" "$d/log"
    then
        say "$label: runs" ok
    else
        say "$label: runs" FAIL
        grep -i "blocker\|brae:\|error" "$d/log" | head -4
    fi
}

# ---- ARM A: grad(k) leastSquares ------------------------------------------------------------------------------
stage "$PITZ" "$W/a"
edit "$W/a/system/fvSchemes" "$GRAD_DEFAULT" "$GRAD_DEFAULT
    grad(k)         leastSquares;" || exit 1
refused "A: grad(k) leastSquares" "$W/a" "resolves \`grad(k)\` to \`leastSquares\`"

# ---- ARM B: a linearUpwind gradient limited otherwise than grad(k) -------------------------------------------
stage "$PITZ" "$W/b"
edit "$W/b/system/fvSchemes" "$GRAD_DEFAULT" "$GRAD_DEFAULT
    limitedK        cellLimited Gauss linear 1;" || exit 1
edit "$W/b/system/fvSchemes" 'div(phi,k)      $turbulence;' 'div(phi,k)      bounded Gauss linearUpwind limitedK;' || exit 1
refused "B: div(phi,k) linearUpwind on a cellLimited gradient, grad(k) unlimited" "$W/b" "applies grad(k)'s coefficient to both"

# ---- ARM C: SpalartAllmaras with a limited grad(nuTilda) ------------------------------------------------------
stage "$AIRFOIL" "$W/c"
edit "$W/c/system/fvSchemes" "$GRAD_DEFAULT" "$GRAD_DEFAULT
    grad(nuTilda)   cellLimited Gauss linear 1;" || exit 1
refused "C: SpalartAllmaras, grad(nuTilda) cellLimited" "$W/c" "computes grad(nuTilda) unlimited"

# ---- PAIRS: what V2 computes still runs ---------------------------------------------------------------------
stage "$PITZ" "$W/p1"
edit "$W/p1/system/fvSchemes" "$GRAD_DEFAULT" "$GRAD_DEFAULT
    grad(k)         cellLimited Gauss linear 1;
    grad(epsilon)   cellLimited Gauss linear 1;" || exit 1
runs "pair: pitzDaily, grad(k) and grad(epsilon) cellLimited Gauss linear 1" "$W/p1"
grep -q "cellLimited Gauss linear 1" "$W/p1/log" \
    && say "pair: ...and the driver reports the coefficient it applies" ok \
    || say "pair: ...and the driver reports the coefficient it applies" FAIL

stage "$AIRFOIL" "$W/p2"
runs "pair: airFoil2D as shipped (linearUpwind grad(nuTilda), default Gauss linear)" "$W/p2"

# ---- CONTROL: without the check, arm A runs ------------------------------------------------------------------
stage "$PITZ" "$W/ctl"
edit "$W/ctl/system/fvSchemes" "$GRAD_DEFAULT" "$GRAD_DEFAULT
    grad(k)         leastSquares;" || exit 1
runs "control V2_TURB_GRAD_UNCHECKED: arm A" "$W/ctl" BRAE_CONTROL_V2_TURB_GRAD_UNCHECKED=1

[ $fail = 0 ] && echo PASS || { echo FAIL; exit 1; }
