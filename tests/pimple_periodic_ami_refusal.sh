#!/usr/bin/env bash
# brae_pimpleFoam across a cyclicPeriodicAMI with a translational period, against OpenFOAM v2412; the projected tiling it
# replaced is gone from the default path.
#
# WHAT IT HOLDS. A cyclicPeriodicAMI's two sides need not span the same sector; OpenFOAM tiles the shortfall by moving copies
# of one side a period at a time with the transform of its periodicPatch and appending their faceAreaWeightAMI weights,
# requireMatch false (cyclicPeriodicAMIPolyPatch::resetAMI, :225-515, :321). brae took its own projected-polygon overlap for
# that tiling, up to 3.0e-02 off OpenFOAM's weights on rotatingFanInRoom's AMI, and the shared constructor (DeviceSimpleSolver,
# device_simple_foam.cu) refused the type by name. The tiling is now transcribed on the port of faceAreaWeightAMI
# (periodicAMIWeights, ami_interface.cuh) for a translational period; a rotational one is still refused by name. Before the
# port this script held the refusal (R1) and its control (C1); the refusal's case is now A1.
# The fixture: pimpleFoam/RAS/oscillatingInletPeriodicAMI2D with its inlet channel's solidBody motion removed (staticFvMesh),
# one fixed step of 0.005, every solve to 1e-12 (relTol 0) in both codes, the laplacian and snGrad `corrected` in both (the
# tutorial's `limited corrected 0.33` is refused on the momentum laplacian by name); kEpsilon as shipped.
#   A1  p, U, k, epsilon and nut, every entry (the AMI patches' own included), within BOUND of OpenFOAM;
#   C1  CONTROL BRAE_CONTROL_AMI_PERIODIC_UNTILED=1, the weights of the two sides as they sit with no periodic copies: refused
#       by the coverage check (ami_interface.cuh) or off OpenFOAM by more than BOUND;
#   C2  the same mesh with its two periodic patches retyped cyclicAMI: the plain pair's port stops on a face the other side
#       does not cover ("brae AMI: source face ... overlaps no target face", Arrhenius 6288872), so the periodic type is what
#       A1 takes;
#   C3  CONTROL BRAE_CONTROL_CYCLIC_AMI_ONE_INTERFACE=1: the momentum and the transported scalars solved across the cyclic
#       pair alone (the periodicPatch) or the AMI alone, as before both were carried: A1 red.
# MEASURED (Arrhenius 6725474, GH200): A1 worst 1.527e-10 (nut internal), p 1e-10 and below; C1 refused by the coverage check
# (mean face coverage 0.6667). BOUND 1e-8, the bc_rows bound, two orders over the measurement.
# Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary. BRAE_PAMI_REPORT=1 prints A1 and C1 without judging them.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=1e-8
REPORT=${BRAE_PAMI_REPORT:-}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: OpenFOAM not found at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
source "$OFBASHRC" > /dev/null 2>&1
set -u
command -v blockMesh > /dev/null 2>&1 || { echo "SKIP: blockMesh not on the PATH"; exit 77; }
ST=$FOAM_TUTORIALS/incompressible/pimpleFoam/RAS/oscillatingInletPeriodicAMI2D
[ -d "$ST" ] || { echo "SKIP: no oscillatingInletPeriodicAMI2D tutorial"; exit 77; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT
fail=0
say()   # <text> <PASS|FAIL|INFO>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}
FIELDS="p U k epsilon nut"

# the gate's measure over a comparison file: the worst rel and where, each patch entry on the larger of its own scale and its
# field's internal one; a missing file, an entry on one side only, sizes that differ: no rel, and never a pass
worst()
{
    python3 - "$1" <<'EOF'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
worst = float('inf') if len(rows) != len(lines) or not rows else 0.0
where = 'none'
for r in rows:
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[2] != 'internal':
        sc = max(sc, internal.get((r[0], r[1]), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    if rel >= worst:
        where = '%s/%s' % (r[1], r[2])
    worst = max(worst, rel)
print('%.3e %s' % (worst, where))
EOF
}

stage()   # stage <dir> [sed program for blockMeshDict]
{
    cp -r "$ST" "$1" || return 1
    [ -n "${2:-}" ] && sed -i "$2" "$1/system/blockMeshDict"
    printf 'FoamFile { version 2.0; format ascii; class dictionary; object dynamicMeshDict; }\ndynamicFvMesh staticFvMesh;\n' \
        > "$1/constant/dynamicMeshDict"
    sed -i -e 's/^endTime .*/endTime         0.005;/' -e 's/^adjustTimeStep .*/adjustTimeStep  no;/' \
           -e 's/^writeControl .*/writeControl    timeStep;/' -e 's/^writeInterval .*/writeInterval   1;/' \
           -e 's/^writePrecision .*/writePrecision  17;/' -e 's/^startFrom .*/startFrom       startTime;/' \
           "$1/system/controlDict"
    grep -q '^endTime         0.005;' "$1/system/controlDict" && grep -q '^writePrecision  17;' "$1/system/controlDict" \
        || { echo "FAIL: staging the controlDict in $1"; exit 1; }
    # the tutorial's `limited corrected 0.33` laplacian and snGrad, which brae's pimpleFoam refuses on the momentum
    # laplacian by name, made `corrected` in both codes (the mesh is orthogonal: 2-D blocks of rectangles)
    sed -i -e 's/Gauss linear limited corrected 0.33;/Gauss linear corrected;/' \
           -e 's/^\( *default *\)limited corrected 0.33;/\1corrected;/' "$1/system/fvSchemes"
    grep -q 'limited' "$1/system/fvSchemes" && { echo "FAIL: staging the fvSchemes in $1"; exit 1; }
    # every solve to 1e-12, relTol 0, in both codes (brae's pressure is its AMG-PCG whatever the entry names); the
    # tutorial's PIMPLE controls kept
    python3 - "$1/system/fvSolution" <<'EOF'
import sys
path = sys.argv[1]
s = open(path).read()
i = s.index('solvers')
j = s.index('PIMPLE')
tight = 'tolerance 1e-12; relTol 0; maxIter 5000;'
s = s[:i] + '''solvers
{
    "(p|pFinal|pcorr)" { solver GAMG; smoother GaussSeidel; %s }
    "(U|k|epsilon)(|Final)" { solver smoothSolver; smoother symGaussSeidel; %s }
}

''' % (tight, tight) + s[j:]
open(path, 'w').write(s)
EOF
    ( cd "$1" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh in $1"; tail -3 "$1/log.blockMesh"; exit 1; }
}

echo "== A1: oscillatingInletPeriodicAMI2D, static, one step, against OpenFOAM"
stage "$W/a1"
grep -q "cyclicPeriodicAMI" "$W/a1/constant/polyMesh/boundary" \
    && say "premise: the mesh carries cyclicPeriodicAMI patches" PASS \
    || say "premise: the mesh carries cyclicPeriodicAMI patches" FAIL
cp -r "$W/a1" "$W/of"
( cd "$W/of" && pimpleFoam > log.pimpleFoam 2>&1 ) || { echo "FAIL: OpenFOAM on the staged tutorial"; tail -5 "$W/of/log.pimpleFoam"; exit 1; }
[ -d "$W/of/0.005" ] || { echo "FAIL: OpenFOAM wrote no 0.005"; exit 1; }
grep -q "Patch ami1 sum(weights)" "$W/of/log.pimpleFoam" \
    && say "premise: OpenFOAM tiled the pair ($(grep -m1 'Patch ami1 sum(weights)' "$W/of/log.pimpleFoam" | sed 's/^ *//'))" PASS \
    || say "premise: OpenFOAM tiled the pair" FAIL
if ( cd "$W/a1" && "$BIN" -case . > log.brae 2>&1 ) && [ -d "$W/a1/0.005" ]; then
    # shellcheck disable=SC2086
    python3 "$CMP" "$W/of" "$W/a1" 0.005 $FIELDS > "$W/a1.cmp"
    read -r m where < <(worst "$W/a1.cmp")
    if [ -n "$REPORT" ]; then
        sed 's/^/      /' "$W/a1.cmp"
        say "A1: every entry of $FIELDS at 0.005, rel $m ($where) (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$m') <= float('$BOUND') else 1)" \
            && say "A1: every entry of $FIELDS at 0.005 within $BOUND (worst $m, $where)" PASS \
            || say "A1: every entry of $FIELDS at 0.005 within $BOUND (worst $m, $where)" FAIL
    fi
else
    say "A1: brae runs the step ($(grep -v NOTICE "$W/a1/log.brae" | tail -1 | cut -c1-90))" FAIL
fi

echo "== C1: CONTROL BRAE_CONTROL_AMI_PERIODIC_UNTILED=1"
stage "$W/c1"
if ( cd "$W/c1" && env BRAE_CONTROL_AMI_PERIODIC_UNTILED=1 "$BIN" -case . > log.brae 2>&1 ) && [ -d "$W/c1/0.005" ]; then
    # shellcheck disable=SC2086
    python3 "$CMP" "$W/of" "$W/c1" 0.005 $FIELDS > "$W/c1.cmp"
    read -r r where < <(worst "$W/c1.cmp")
    if [ -n "$REPORT" ]; then
        say "C1: ran, rel $r ($where) (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$r') > float('$BOUND') else 1)" \
            && say "C1: A1 goes red (rel $r, $where)" PASS \
            || say "C1: A1 goes red (rel $r, $where)" FAIL
    fi
elif grep -q 'source faces are less than 99% covered' "$W/c1/log.brae"; then
    say "C1: refused by the coverage check ($(grep -o 'mean face coverage [0-9.]*' "$W/c1/log.brae" | head -1))" PASS
else
    say "C1: red ($(grep -v NOTICE "$W/c1/log.brae" | tail -1 | cut -c1-90))" FAIL
fi

echo "== C3: CONTROL BRAE_CONTROL_CYCLIC_AMI_ONE_INTERFACE=1"
stage "$W/c3"
if ( cd "$W/c3" && env BRAE_CONTROL_CYCLIC_AMI_ONE_INTERFACE=1 "$BIN" -case . > log.brae 2>&1 ) && [ -d "$W/c3/0.005" ]; then
    # shellcheck disable=SC2086
    python3 "$CMP" "$W/of" "$W/c3" 0.005 $FIELDS > "$W/c3.cmp"
    read -r r where < <(worst "$W/c3.cmp")
    if [ -n "$REPORT" ]; then
        say "C3: ran, rel $r ($where) (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$r') > float('$BOUND') else 1)" \
            && say "C3: A1 goes red (rel $r, $where)" PASS \
            || say "C3: A1 goes red (rel $r, $where)" FAIL
    fi
else
    say "C3: brae runs the step under the control ($(grep -v NOTICE "$W/c3/log.brae" | tail -1 | cut -c1-80))" FAIL
fi

echo "== C2: the two periodic patches retyped cyclicAMI"
stage "$W/c2" 's/type cyclicPeriodicAMI;/type cyclicAMI;/'
grep -q "cyclicPeriodicAMI" "$W/c2/constant/polyMesh/boundary" \
    && say "C2 staging: no cyclicPeriodicAMI left in the mesh" FAIL \
    || say "C2 staging: no cyclicPeriodicAMI left in the mesh" PASS
( cd "$W/c2" && timeout 600 "$BIN" -case . > log.brae 2>&1 )
if grep -q "brae AMI: source face .* overlaps no target face" "$W/c2/log.brae" && [ ! -d "$W/c2/0.005" ]; then
    say "C2: the plain pair's port stops on the face the other side does not cover" PASS
else
    say "C2: the plain pair's port stops on an uncovered face ($(grep -v NOTICE "$W/c2/log.brae" | tail -1 | cut -c1-70))" FAIL
fi

[ "$fail" -eq 0 ] && echo "PASS: a translational cyclicPeriodicAMI runs on OpenFOAM's tiling" || echo "FAIL"
exit "$fail"
