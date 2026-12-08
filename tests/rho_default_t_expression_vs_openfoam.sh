#!/usr/bin/env bash
# An `expression` uniformValue on T -- uniformFixedValue's `uniformValue { type expression; ... }` -- on rhoSimpleFoam's
# DEFAULT device path (no BRAE_RHOSIMPLEFOAM_MIRROR), against OpenFOAM v2412 iteration by iteration.
#
# WHERE OPENFOAM EVALUATES IT. Once per SIMPLE iteration, at the energy equation. EEqn.H's fvm::div(phi, he) constructs an
# fvMatrix, whose constructor updates he's patches (fvMatrix.C:396); fixedEnergy::updateCoeffs evaluates T's patch
# (Tw.evaluate(), fixedEnergyFvPatchScalarField.C:105-109), which runs uniformFixedValue::updateCoeffs,
# operator==(refValueFunc_->value(t)) at t = timeOutputValue() (uniformFixedValueFvPatchField.C:171-182), and then sets
# he_b = HE(p_b, T_b). thermo.correct() keeps the fixesValue T_b and recomputes he_b from it (hePsiThermo.C:106-119), and
# nothing else in the iteration evaluates T's patch. So the expression reads U's cells after the momentum predictor, T's
# cells from the last thermo.correct(), T's patch value from the last evaluation (the file `value` at iteration 1: the
# dictionary constructor evaluates only without one, uniformFixedValueFvPatchField.C:57-75), and time() = start + n*deltaT.
# brae: DeviceSimpleSolver::evaluateTExpressions, between the momentum predictor and the energy assembly, at the time the
# driver hands it (gpuRhoSimpleFoam.cu, setExpressionTime).
#
# THE CASE. validation/rhoBox (laminar heated duct, 60x20, hConst perfect gas), its 700 K hotWall made
#     uniformFixedValue; uniformValue { type expression; variables ( "Tw0 = 700" "uc = mag(internalField(U))" );
#         expression #{ Tw0 + 5*time()*deltaT() + 2*uc + 0.1*(internalField(T) - 300) + 0.01*(T - Tw0) + 1e-4*snGrad(T) #}; }
# which varies in space through U's and T's cells and snGrad(T), and in time through time() and the patch value it reads
# back. Every linear solve pinned (tolerance 1e-12, relTol 0, maxIter 2000), residualControl off, N iterations, written
# every iteration at writePrecision 15, the mesh made once by OpenFOAM's blockMesh and shared.
#
# ARMS, every entry of p U T on its own scale (tests/pimple_entry_compare.py) at iterations 1..N:
#   E         the expression case, brae's default path against OpenFOAM: within BOUND; its hotWall T entry printed apart
#   F         the same case with hotWall the plain fixedValue 700: within BOUND. This fixture's default-path floor, taken in
#             the same run, so a red E can be told from a red floor
#   PREMISE   OpenFOAM's hotWall at iteration 1 is above the file value 700 (the expression was evaluated), at 2 it is
#             non-uniform (over space), and at N it is off its iteration-1 value by more than CONTROL_MIN (over time)
#   CONTROL   BRAE_CONTROL_EXPRESSION_FROZEN=1, the patch held at its file `value` as this path did before: its hotWall T
#             stays at 700 (within 1e-12 of arm F's OpenFOAM wall) and misses OpenFOAM's expression wall by more than
#             BOUND at every iteration -- red where the gate is green
#   REFUSAL   the expression reading internalField(p), which this path's registry does not carry: refused by name at
#             the first evaluation, nothing written
# Every brae run is the default driver: BRAE_RHOSIMPLEFOAM_MIRROR is removed from its environment, and its log must carry
# the default driver's last line ("brae_rhoSimpleFoam: wrote", gpuRhoSimpleFoam.cu).
#
# BOUND 1e-9 is simple_update_points_vs_openfoam's -- the same DeviceSimpleSolver steps, every solve pinned, the same
# per-entry measure (its worst 5.3e-11, its basis OpenFOAM's own GAMG-against-PCG spread 9.4e-11). MEASURED (Arrhenius, one
# GH200, 2026-12-07, job 6291525): E 1.5e-11 (U at 5; the hotWall T entry 8.7e-13), F 1.9e-11; the control's held wall
# 3.2e-02 at 1 growing to 6.0e-02 at 5.
# Labels: slow. Honours OFBASHRC and BRAE_BIN; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-${BUILD:-$ROOT/build}/brae_rhoSimpleFoam}"
SRC="$ROOT/validation/rhoBox"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
N=${N:-5}
BOUND=${BOUND:-1e-9}
CONTROL_MIN=${CONTROL_MIN:-1e-6}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -d "$SRC" ] || { echo "SKIP: fixture $SRC missing"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v rhoSimpleFoam > /dev/null 2>&1 || { echo "SKIP: rhoSimpleFoam not on PATH"; exit 77; }
command -v blockMesh > /dev/null 2>&1 || { echo "SKIP: blockMesh not on PATH"; exit 77; }
W=${KEEP_W:-$(mktemp -d)}
[ -n "${KEEP_W:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
le() { python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)" "$1" "$2"; }
gt() { python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)" "$1" "$2"; }
TIMES=$(seq -s, 1 "$N")
echo "rho_default_t_expression_vs_openfoam: T expression on rhoSimpleFoam's default path, $N pinned iterations"

# The mesh, made once and shared by every run of both codes
rm -rf "$W/base"
cp -r "$SRC" "$W/base"
rm -rf "$W"/base/[1-9]* "$W/base/0" "$W"/base/log.*
cp -r "$W/base/0.orig" "$W/base/0"
( cd "$W/base" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh on rhoBox"; exit 1; }

# stage <dir> <hotWall: expr | fixed | readsP>
stage()
{
    rm -rf "$1"
    cp -r "$W/base" "$1"
    rm -f "$1"/log.*
    N="$N" VARIANT="$2" python3 - "$1" <<'EOF_STAGE'
import os
import re
import sys
d, n, v = sys.argv[1], os.environ['N'], os.environ['VARIANT']
c = os.path.join(d, 'system/controlDict')
s = open(c).read()
for k, val in [('writeFormat', 'ascii'), ('writePrecision', '15'), ('endTime', n), ('writeInterval', '1'),
               ('writeControl', 'timeStep'), ('startFrom', 'startTime'), ('startTime', '0'), ('deltaT', '1')]:
    s, m = re.subn(r'\b%s\s+[^;]*;' % k, '%s %s;' % (k, val), s)
    if m == 0:
        s += '\n%s %s;\n' % (k, val)
open(c, 'w').write(s)
f = os.path.join(d, 'system/fvSolution')
s = open(f).read()
s = re.sub(r'residualControl\s*\{[^{}]*\}', 'residualControl { }', s)
s = re.sub(r'tolerance\s+[0-9.eE+-]+;', 'tolerance 1e-12;', s)
s = re.sub(r'relTol\s+[0-9.eE+-]+;', 'relTol 0;', s)
s = re.sub(r'maxIter\s+[0-9]+;', 'maxIter 2000;', s)
s = re.sub(r'relTol 0;(?![^}]*maxIter)', 'relTol 0; maxIter 2000;', s)
open(f, 'w').write(s)
expr = {
    'expr': 'Tw0 + 5*time()*deltaT() + 2*uc + 0.1*(internalField(T) - 300) + 0.01*(T - Tw0) + 1e-4*snGrad(T)',
    'readsP': 'Tw0 + 1e-6*internalField(p)',
}
if v in expr:
    t = os.path.join(d, '0/T')
    s = open(t).read()
    body = ('hotWall\n    {\n        type            uniformFixedValue;\n        uniformValue\n        {\n'
            '            type        expression;\n'
            '            variables   ( "Tw0 = 700" "uc = mag(internalField(U))" );\n'
            '            expression  #{ %s #};\n'
            '        }\n        value           uniform 700;\n    }' % expr[v])
    s, m = re.subn(r'hotWall\s*\{[^{}]*\}', lambda _: body, s)
    # asserted, not assumed: a reformatted fixture would otherwise stage every arm as the fixedValue wall
    assert m == 1, 'the hotWall entry of 0/T was not staged (fixture changed?)'
    open(t, 'w').write(s)
EOF_STAGE
}
runOF() { ( cd "$1" && rhoSimpleFoam > log.of 2>&1 ); }
# runBrae <dir> [NAME=VALUE ...]: the default driver, BRAE_RHOSIMPLEFOAM_MIRROR removed whatever the caller's shell holds
runBrae()
{
    local d=$1
    shift
    ( cd "$d" && env -u BRAE_RHOSIMPLEFOAM_MIRROR "$@" "$BIN" -case "$d" > log.brae 2>&1 )
}
# entry_max <compare output> <field> <entry> [time]: the largest rel printed for the entry ('inf' if none was)
entry_max()
{
    python3 - "$@" <<'EOF_PICK'
import sys
path, field, entry = sys.argv[1:4]
time = sys.argv[4] if len(sys.argv) > 4 else None
worst = None
for line in open(path):
    t = line.split()
    if len(t) < 4 or t[1] != field or t[2] != entry or 'rel' not in t:
        continue
    if time is not None and t[0] != time:
        continue
    r = float(t[t.index('rel') + 1])
    worst = r if worst is None else max(worst, r)
print('inf' if worst is None else '%.3e' % worst)
EOF_PICK
}
maxOf() { awk '$1 == "MAX" { print $2 }' "$1"; }
ranDefault()   # ranDefault <dir> <label>: N iterations written by the default driver
{
    [ -d "$1/$N" ] && grep -qF "brae_rhoSimpleFoam: wrote" "$1/log.brae" \
        && say "$2: brae's default driver ran $N iterations" PASS \
        || { say "$2: brae's default driver ran $N iterations" FAIL; grep -v NOTICE "$1/log.brae" | tail -3; return 1; }
}

# The oracle
for v in expr fixed; do
    stage "$W/of_$v" "$v"
    grep -q "maxIter 2000" "$W/of_$v/system/fvSolution" || { echo "FAIL: the solver pin did not apply ($v)"; exit 1; }
    runOF "$W/of_$v"
    [ -d "$W/of_$v/$N" ] || { echo "FAIL: OpenFOAM did not reach iteration $N ($v)"; tail -5 "$W/of_$v/log.of"; exit 1; }
done

# PREMISE: OpenFOAM evaluated the expression, over space and over time. Iteration 1 reads uniform T cells and a uniform
# patch value, so the space premise is taken at 2, where T's cells along the wall have moved apart
python3 -B - "$ROOT/tests" "$W/of_expr" "$N" "$CONTROL_MIN" <<'EOF_PREMISE' || fail=1
import os
import sys
sys.path.insert(0, sys.argv[1])
from pimple_entry_compare import read_field
d, n, cmin = sys.argv[2], sys.argv[3], float(sys.argv[4])
def wall(t):
    v = read_field(os.path.join(d, t, 'T')).get('hotWall')
    return v[1] if v else []
w1, w2, wn = wall('1'), wall('2'), wall(n)
evaluated = len(w1) > 0 and min(w1) > 700.0
print('  %-100s %s' % ('PREMISE OpenFOAM hotWall at 1: %.15g .. %.15g (above the file value 700)'
                       % (min(w1) if w1 else 0, max(w1) if w1 else 0), 'PASS' if evaluated else 'FAIL'))
space = len(w2) > 1 and max(w2) > min(w2)
print('  %-100s %s' % ('PREMISE OpenFOAM hotWall at 2: %d values, %.15g .. %.15g (non-uniform)'
                       % (len(w2), min(w2) if w2 else 0, max(w2) if w2 else 0), 'PASS' if space else 'FAIL'))
moved = 0.0
if w1 and len(w1) == len(wn):
    moved = max(abs(a - b) for a, b in zip(wn, w1)) / max(abs(a) for a in w1)
time = moved > cmin
print('  %-100s %s' % ('PREMISE OpenFOAM hotWall at %s off its value at 1 by %.3e (> %g)' % (n, moved, cmin),
                       'PASS' if time else 'FAIL'))
sys.exit(0 if evaluated and space and time else 1)
EOF_PREMISE

# ARM E and ARM F
for v in expr fixed; do
    lab=$([ "$v" = expr ] && echo E || echo F)
    stage "$W/br_$v" "$v"
    runBrae "$W/br_$v"
    ranDefault "$W/br_$v" "arm $lab" || continue
    python3 "$CMP" "$W/of_$v" "$W/br_$v" "$TIMES" p U T > "$W/$lab.txt"
    worst=$(maxOf "$W/$lab.txt")
    le "$worst" "$BOUND" \
        && say "arm $lab ($v hotWall): every entry of p U T at 1..$N within $BOUND of OpenFOAM, worst $(awk '$1 == "MAX"' "$W/$lab.txt")" PASS \
        || { say "arm $lab ($v hotWall): every entry of p U T at 1..$N within $BOUND of OpenFOAM, worst $(awk '$1 == "MAX"' "$W/$lab.txt")" FAIL
             sort -g -k10 -r "$W/$lab.txt" 2> /dev/null | grep -v '^MAX' | head -5; }
    echo "      hotWall T entry, worst over 1..$N: $(entry_max "$W/$lab.txt" T hotWall)"
done

# CONTROL: the patch held at its file value
stage "$W/br_frozen" expr
runBrae "$W/br_frozen" BRAE_CONTROL_EXPRESSION_FROZEN=1
if ranDefault "$W/br_frozen" "control BRAE_CONTROL_EXPRESSION_FROZEN=1"; then
    python3 "$CMP" "$W/of_expr" "$W/br_frozen" "$TIMES" T > "$W/C.txt"
    python3 "$CMP" "$W/of_fixed" "$W/br_frozen" "$TIMES" T > "$W/C700.txt"
    held=$(entry_max "$W/C700.txt" T hotWall)
    le "$held" 1e-12 \
        && say "control: brae's hotWall stays at the file value 700 at 1..$N ($held from OpenFOAM's fixedValue wall)" PASS \
        || say "control: brae's hotWall stays at the file value 700 at 1..$N ($held from OpenFOAM's fixedValue wall)" FAIL
    for t in $(seq 1 "$N"); do
        miss=$(entry_max "$W/C.txt" T hotWall "$t")
        gt "$miss" "$BOUND" \
            && say "control: at $t the held hotWall misses OpenFOAM's expression wall by $miss (> $BOUND: red)" PASS \
            || say "control: at $t the held hotWall misses OpenFOAM's expression wall by $miss (> $BOUND: red)" FAIL
    done
fi

# REFUSAL: a field this path's registry does not carry, by name, before anything is written
stage "$W/br_readsP" readsP
runBrae "$W/br_readsP"
rc=$?
[ $rc != 0 ] && grep -qF '`p` (internalField())' "$W/br_readsP/log.brae" \
    && grep -qF "does not register for an expression" "$W/br_readsP/log.brae" && [ ! -d "$W/br_readsP/1" ] \
    && say "refusal: internalField(p) in the expression stops the run naming it, nothing written" PASS \
    || { say "refusal: internalField(p) in the expression stops the run naming it, nothing written (rc $rc)" FAIL
         grep -v NOTICE "$W/br_readsP/log.brae" | tail -2; }

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
