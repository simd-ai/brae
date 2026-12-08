#!/usr/bin/env bash
# nutUWallFunction on rhoSimpleFoam's DEFAULT device path (no BRAE_RHOSIMPLEFOAM_MIRROR), against OpenFOAM v2412: every
# entry, internal and patch, of p U T k epsilon nut.
#
# WHAT OPENFOAM COMPUTES (nutUWallFunctionFvPatchScalarField.C). calcNut :37-160: magUp = |U_c - U_w| (:55-56); nutVis =
# turbModel.nu(patchi) (:62-63), for a compressible model mu_b/rho_b (CompressibleTurbulenceModel.H:127-131); the log law
# nutLog = nutVis*yPlus*kappa/log(max(E*yPlus, 1 + 1e-4)) (:66-73); the STEPWISE blend, yPlus > yPlusLam ? nutLog : nutVis
# (:80-93; the dictionary constructor's default blender, :259); less nutVis (:157). calcYPlus :163-213: the fixed point
# yp = (kappa*magUp*y/nu_w + yp)/(1 + log(E*yp)) from yPlusLam, at most 10 passes, stopping at |(yp - last)/yPlusLam| <=
# 0.01 (:194-209). kappa, E and yPlusLam come from the nut patch's own dictionary, defaults 0.41 and 9.8
# (wallFunctionCoefficients.C:38-52, 73-79). brae's default path: nutUWallValue (nut_wall_function.cuh:154-186) through
# deviceBoundaryNutU (device_kepsilon.cu), nu_w = mu_b/rho_b per face (deviceThermoNuBoundary), at every momentum assembly
# (device_simple_foam.cu, boundaryNuEff).
#
# THE CASE. validation/rhoKE (kEpsilon heated duct, 80x40, 50 m/s: the first cells' y+ far above yPlusLam), both walls'
# nutkWallFunction made nutUWallFunction, everything else as shipped; the mesh made once by OpenFOAM's blockMesh.
#
# ARMS
#   C        both codes to their own residualControl convergence, as shipped (asserted: each log says it converged before
#            endTime); every entry of p U T k epsilon nut within BOUND on the entry's own scale (tests/pimple_entry_compare.py)
#   PREMISE  OpenFOAM's converged wall nut is non-zero and non-uniform on both walls: the log-law branch is what is
#            compared, not the nutVis - nutVis = 0 one
#   CONTROL  brae's copy with nutkWallFunction on both walls, the oracle still OpenFOAM's nutU, converged the same way: its
#            hotWall and coldWall nut entries must miss OpenFOAM's by more than BOUND (red)
#   P        MEASURED, NOT HELD: PIN_N iterations from 0, every solve pinned (tolerance 1e-12, relTol 0, maxIter 2000),
#            every entry printed. The nut patch values this path wrote on a compressible step were the momentum assembly's,
#            one correction behind OpenFOAM's correctNut (refreshNutBoundary returned for a compressible step): MAX 8.9e-01
#            (iteration 1, nut outlet), wall nut hotWall 8.0e-03 and coldWall 1.6e-02 over 1..3 (Arrhenius 6291525). With
#            rhoSimpleStep's update points (tests/rho_update_points_vs_openfoam.sh) MAX 3.7e-08, wall nut 3.1e-08 and 3.1e-08
#            (Arrhenius 6293432). The arm reports so a per-iteration bound can be set from evidence rather than guessed.
# Every brae run is the default driver: BRAE_RHOSIMPLEFOAM_MIRROR is removed from its environment, and its log must carry
# the default driver's last line ("brae_rhoSimpleFoam: wrote", gpuRhoSimpleFoam.cu) and, for nutU, the wall function it
# selected ("nut wall function: nutUWallFunction", turbulence_setup.cuh).
#
# BOUND 1e-5 was the prior of validation/ke_vs_openfoam.sh (ke_vs_openfoam), the sibling on this fixture and path with
# nutkWallFunction (relative L2 of the internal fields, ~3e-6 there). MEASURED (Arrhenius, one GH200, 2026-12-07, job 6291525):
# C 2.0e-06 (nut on the outlet; wall nut 3.2e-07 hotWall, 2.4e-07 coldWall), OpenFOAM converged at 148 and brae at 124; the
# control's wall nut 3.3e-01 and 2.7e-01; P 8.9e-01 (nut on the outlet at 1), wall nut over 1..3 8.0e-03 and 1.6e-02.
# Labels: slow. Honours OFBASHRC and BRAE_BIN; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-${BUILD:-$ROOT/build}/brae_rhoSimpleFoam}"
SRC="$ROOT/validation/rhoKE"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BOUND:-1e-5}
PIN_N=${PIN_N:-3}
FIELDS="p U T k epsilon nut"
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
echo "rho_default_nutu_vs_openfoam: nutUWallFunction on rhoSimpleFoam's default path"

# The mesh, made once and shared by every run of both codes
rm -rf "$W/base"
mkdir -p "$W/base"
cp -r "$SRC/constant" "$SRC/system" "$W/base/"
cp -r "$SRC/0.orig" "$W/base/0"
( cd "$W/base" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh on rhoKE"; exit 1; }

# stage <dir> <nut wall type> <converged | pinned>
stage()
{
    rm -rf "$1"
    cp -r "$W/base" "$1"
    rm -f "$1"/log.*
    PIN_N="$PIN_N" python3 - "$1" "$2" "$3" <<'EOF_STAGE'
import os
import re
import sys
d, typ, mode = sys.argv[1:4]
f = os.path.join(d, '0/nut')
s = open(f).read()
s, m = re.subn(r'((?:hot|cold)Wall\s*\{\s*type\s+)nutkWallFunction\s*;', lambda x: x.group(1) + typ + ';', s)
# asserted, not assumed: a reformatted fixture would otherwise leave both walls nutk and compare nutk with itself
assert m == 2, 'expected the two walls of 0/nut as nutkWallFunction, staged %d' % m
open(f, 'w').write(s)
c = os.path.join(d, 'system/controlDict')
s = open(c).read()
s = re.sub(r'\bfunctions\s*\{.*\}\s*$', '', s, flags=re.S)
keys = [('writeFormat', 'ascii'), ('writePrecision', '15')]
if mode == 'pinned':
    keys += [('endTime', os.environ['PIN_N']), ('writeInterval', '1'), ('writeControl', 'timeStep')]
for k, val in keys:
    s, n = re.subn(r'\b%s\s+[^;]*;' % k, '%s %s;' % (k, val), s)
    if n == 0:
        s += '\n%s %s;\n' % (k, val)
open(c, 'w').write(s)
if mode == 'pinned':
    f = os.path.join(d, 'system/fvSolution')
    s = open(f).read()
    s = re.sub(r'residualControl\s*\{[^{}]*\}', 'residualControl { }', s)
    s = re.sub(r'tolerance\s+[0-9.eE+-]+;', 'tolerance 1e-12;', s)
    s = re.sub(r'relTol\s+[0-9.eE+-]+;', 'relTol 0;', s)
    s = re.sub(r'maxIter\s+[0-9]+;', 'maxIter 2000;', s)
    s = re.sub(r'relTol 0;(?![^}]*maxIter)', 'relTol 0; maxIter 2000;', s)
    open(f, 'w').write(s)
EOF_STAGE
}
runOF() { ( cd "$1" && rhoSimpleFoam > log.of 2>&1 ); }
# runBrae <dir>: the default driver, BRAE_RHOSIMPLEFOAM_MIRROR removed whatever the caller's shell holds
runBrae() { ( cd "$1" && env -u BRAE_RHOSIMPLEFOAM_MIRROR "$BIN" -case "$1" > log.brae 2>&1 ); }
lastTime() { ( cd "$1" && ls -d [0-9]* 2> /dev/null | grep -vx 0 | sort -g | tail -1 ); }
# entry_max <compare output> <field> <entry>: the largest rel printed for the entry ('inf' if none was)
entry_max()
{
    python3 - "$@" <<'EOF_PICK'
import sys
path, field, entry = sys.argv[1:4]
worst = None
for line in open(path):
    t = line.split()
    if len(t) < 4 or t[1] != field or t[2] != entry or 'rel' not in t:
        continue
    r = float(t[t.index('rel') + 1])
    worst = r if worst is None else max(worst, r)
print('inf' if worst is None else '%.3e' % worst)
EOF_PICK
}
# final <case> <dir>: the case's last written time copied to <dir>/final, so two runs that converged at different
# iterations are compared by one name
final()
{
    local t
    t=$(lastTime "$1")
    rm -rf "$2"
    mkdir -p "$2"
    [ -n "$t" ] && cp -r "$1/$t" "$2/final"
}
defaultDriver()   # defaultDriver <dir> <label> [nut wall function the log must name]
{
    grep -qF "brae_rhoSimpleFoam: wrote" "$1/log.brae" \
        && { [ -z "${3:-}" ] || grep -qF "nut wall function: $3" "$1/log.brae"; } \
        && say "$2: brae's default driver ran${3:+, with $3}" PASS \
        || { say "$2: brae's default driver ran${3:+, with $3}" FAIL; grep -v NOTICE "$1/log.brae" | tail -3; return 1; }
}

# ARM C: converged, as shipped
stage "$W/of_U" nutUWallFunction converged
runOF "$W/of_U"
grep -q "SIMPLE solution converged in" "$W/of_U/log.of" \
    && say "C: OpenFOAM converged on its residualControl, at $(lastTime "$W/of_U")" PASS \
    || { say "C: OpenFOAM converged on its residualControl" FAIL; tail -3 "$W/of_U/log.of"; }
final "$W/of_U" "$W/cmp_of"

python3 -B - "$ROOT/tests" "$W/cmp_of/final/nut" <<'EOF_PREMISE' || fail=1
import sys
sys.path.insert(0, sys.argv[1])
from pimple_entry_compare import read_field
f = read_field(sys.argv[2])
ok = True
for patch in ('hotWall', 'coldWall'):
    v = f.get(patch)
    w = v[1] if v else []
    good = len(w) > 1 and max(w) > 0.0 and max(w) > min(w)
    ok = ok and good
    print('  %-100s %s' % ('PREMISE OpenFOAM nutU %s nut: %d values, %.6g .. %.6g (non-zero, non-uniform)'
                           % (patch, len(w), min(w) if w else 0, max(w) if w else 0), 'PASS' if good else 'FAIL'))
sys.exit(0 if ok else 1)
EOF_PREMISE

stage "$W/br_U" nutUWallFunction converged
runBrae "$W/br_U"
if defaultDriver "$W/br_U" "C" nutUWallFunction; then
    grep -q "SIMPLE solution converged in" "$W/br_U/log.brae" \
        && say "C: brae converged on the case's residualControl, at $(lastTime "$W/br_U")" PASS \
        || say "C: brae converged on the case's residualControl" FAIL
    final "$W/br_U" "$W/cmp_br"
    # shellcheck disable=SC2086
    python3 "$CMP" "$W/cmp_of" "$W/cmp_br" final $FIELDS > "$W/C.txt"
    worst=$(awk '$1 == "MAX" { print $2 }' "$W/C.txt")
    le "$worst" "$BOUND" \
        && say "C: every entry of $FIELDS within $BOUND of OpenFOAM, worst $(awk '$1 == "MAX"' "$W/C.txt")" PASS \
        || { say "C: every entry of $FIELDS within $BOUND of OpenFOAM, worst $(awk '$1 == "MAX"' "$W/C.txt")" FAIL
             grep -v '^MAX' "$W/C.txt" | sort -g -k10 -r | head -5; }
    echo "      wall nut: hotWall $(entry_max "$W/C.txt" nut hotWall), coldWall $(entry_max "$W/C.txt" nut coldWall)"
fi

# CONTROL: nutkWallFunction in brae's copy, the oracle still OpenFOAM's nutU
stage "$W/br_k" nutkWallFunction converged
runBrae "$W/br_k"
if defaultDriver "$W/br_k" "control (nutkWallFunction)"; then
    final "$W/br_k" "$W/cmp_brk"
    python3 "$CMP" "$W/cmp_of" "$W/cmp_brk" final nut > "$W/K.txt"
    for patch in hotWall coldWall; do
        miss=$(entry_max "$W/K.txt" nut "$patch")
        gt "$miss" "$BOUND" \
            && say "control: brae's nutk $patch nut misses OpenFOAM's nutU by $miss (> $BOUND: red)" PASS \
            || say "control: brae's nutk $patch nut misses OpenFOAM's nutU by $miss (> $BOUND: red)" FAIL
    done
fi

# ARM P: pinned iterations, measured and printed, not held
stage "$W/of_pin" nutUWallFunction pinned
runOF "$W/of_pin"
stage "$W/br_pin" nutUWallFunction pinned
runBrae "$W/br_pin"
if [ -d "$W/of_pin/$PIN_N" ] && [ -d "$W/br_pin/$PIN_N" ]; then
    # shellcheck disable=SC2086
    python3 "$CMP" "$W/of_pin" "$W/br_pin" "$(seq -s, 1 "$PIN_N")" $FIELDS > "$W/P.txt"
    echo "  P (measured, not held): $(awk '$1 == "MAX"' "$W/P.txt")"
    grep -v '^MAX' "$W/P.txt" | sort -g -k10 -r | head -8 | sed 's/^/      /'
    echo "      wall nut over 1..$PIN_N: hotWall $(entry_max "$W/P.txt" nut hotWall), coldWall $(entry_max "$W/P.txt" nut coldWall)"
else
    echo "  P (measured, not held): a run did not reach $PIN_N (OpenFOAM $(lastTime "$W/of_pin"), brae $(lastTime "$W/br_pin"))"
fi

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
