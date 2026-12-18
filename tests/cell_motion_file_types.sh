#!/bin/bash
# The cell motion field's patch types when the case writes the field. OpenFOAM's motion solvers read
# 0/cellMotionU<c> (velocityComponentLaplacian), 0/cellMotionU (velocityLaplacian) and 0/cellDisplacement
# (displacementLaplacian) when present, and build every patch from the file's own entry (GeometricField.C:245-258);
# without the file the patches take cellMotionBoundaryTypes' (fvMotionSolverTemplates.C:37-60): cellMotion on a
# fixedValue-derived point patch, the point patch's own type elsewhere. brae ran those derived types whatever the file
# said; it now refuses a file that names another type on a patch, by name, and runs one that names the derived types.
#
# FIXTURE: the movingCone tutorials (pimpleFoam laminar, rhoCentralFoam), 20 steps, a 0/cellMotionUx written beside
# them. The witness file gives farFieldMoving, a slip point patch (derived `slip`), `cellMotion`: its cell values then
# come from the point field.
#   PREMISE   OpenFOAM's pimpleFoam with the witness file against without it: U differs (> 1e-5 relative), so the
#             file's type is not a no-op and running the derived type in its place is a silent difference
#   REFUSAL   brae with the witness file: refused, naming the patch and the type, on pimpleFoam and rhoCentralFoam
#   NEGATIVE  brae with a file naming the derived types: runs its 20 steps
#   FAIL-PROOF brae with the witness file and BRAE_CONTROL_CELL_MOTION_FILE_TYPES_IGNORED=1 (the file's types not
#             looked at, as the release did): runs, so the refusal arm sees the code under test
# On a binary without the check (the release), the REFUSAL rows fail and the run's U against OpenFOAM's with the file
# is printed as the WITNESS figure.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BRAE="${BRAE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}
[ -x "$BRAE" ] || { echo "SKIP: no brae binary"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: real OpenFOAM not available"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
# shellcheck disable=SC1091
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
TUT=${FOAM_TUTORIALS:-$(dirname "$OFBASHRC")/../tutorials}
INC="$TUT/incompressible/pimpleFoam/laminar/movingCone"
RHO="$TUT/compressible/rhoCentralFoam/movingCone"
[ -d "$INC" ] && [ -d "$RHO" ] || { echo "SKIP: movingCone tutorials missing"; exit 77; }
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT

fail=0
say() { printf '  %-90s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

# stage <dir> <tutorial> <deltaT>: the tutorial's mesh (blockMesh), 20 steps of a fixed deltaT, written at the end
stage() {
    rm -rf "$1"; mkdir -p "$1"
    cp -r "$2/constant" "$2/system" "$1/"
    if [ -d "$2/0.orig" ]; then cp -r "$2/0.orig" "$1/0"; else cp -r "$2/0" "$1/0"; fi
    python3 - "$1" "$3" <<'PYEOF'
import re, sys
c = sys.argv[1] + '/system/controlDict'
dt = float(sys.argv[2])
s = open(c).read()
s = re.sub(r'functions\s*\{.*', '', s, flags=re.S)
for k, v in (('deltaT', repr(dt)), ('endTime', repr(20 * dt)), ('writeControl', 'timeStep'), ('writeInterval', '20'),
             ('adjustTimeStep', 'no'), ('writePrecision', '17'), ('writeFormat', 'ascii'), ('timePrecision', '12')):
    if re.search(r'\b%s\s' % k, s):
        s = re.sub(r'\b%s\s+[^;]*;' % k, '%s %s;' % (k, v), s)
    else:
        s += '%s %s;\n' % (k, v)
open(c, 'w').write(s + '\n')
PYEOF
    ( cd "$1" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh in $1"; exit 1; }
}
# cellfile <dir> <farFieldMoving type>: 0/cellMotionUx with the derived types, farFieldMoving's as given
cellfile() {
    local ffm=$2
    local val=""
    [ "$ffm" = cellMotion ] && val="value uniform 0;"
    cat > "$1/0/cellMotionUx" <<EOF
FoamFile { version 2.0; format ascii; class volScalarField; object cellMotionUx; }
dimensions [0 1 -1 0 0 0 0];
internalField uniform 0;
boundaryField
{
    movingWall { type cellMotion; value uniform 0; }
    farFieldMoving { type $ffm; $val }
    fixedWall { type cellMotion; value uniform 0; }
    left { type cellMotion; value uniform 0; }
    farField { type slip; }
    back { type wedge; }
    front { type wedge; }
}
EOF
}
last() { ls -d "$1"/[0-9]* 2>/dev/null | grep -v '/0$' | sort -t/ -k2 -g | tail -1; }
# urel <a> <b>: |U_a - U_b| / |U_b| over the cells, the last written times
urel() {
    python3 - "$(last "$1")/U" "$(last "$2")/U" <<'PYEOF'
import re, sys
def read(p):
    s = open(p).read()
    m = re.search(r'internalField\s+nonuniform\s+List<vector>\s*\n?(\d+)\s*\n\((.*?)\n\)\s*;', s, re.S)
    return [[float(c) for c in v.split()] for v in re.findall(r'\(([^()]*)\)', m.group(2))]
a = read(sys.argv[1]); b = read(sys.argv[2])
num = sum(sum((x - y) ** 2 for x, y in zip(u, v)) for u, v in zip(a, b)) ** 0.5
den = sum(sum(y ** 2 for y in v) for v in b) ** 0.5
print('%.3e' % (num / den))
PYEOF
}
# brae_run <dir> [env...]: prints brae's output; status is brae's
brae_run() {
    local d=$1; shift
    (cd "$d" && env "$@" "$BRAE" -case "$d" 2>&1)
}

# --- pimpleFoam: the premise with OpenFOAM, then brae
stage "$W/inc_of_none" "$INC" 5e-06
cp -r "$W/inc_of_none" "$W/inc_of_file"; cellfile "$W/inc_of_file" cellMotion
for c in inc_of_none inc_of_file; do
    ( cd "$W/$c" && pimpleFoam > log.pimpleFoam 2>&1 ) || { tail -5 "$W/$c/log.pimpleFoam"; echo "FAIL: OpenFOAM did not run $c"; exit 1; }
done
prem=$(urel "$W/inc_of_file" "$W/inc_of_none")
python3 -c "import sys; sys.exit(0 if float('$prem') > 1e-5 else 1)" \
    && say "PREMISE OpenFOAM pimpleFoam with farFieldMoving cellMotion vs without the file (> 1e-05)  MEASURED $prem" ok \
    || say "PREMISE OpenFOAM pimpleFoam with farFieldMoving cellMotion vs without the file (> 1e-05)  MEASURED $prem" FAIL

D="$W/inc_brae_file"; stage "$D" "$INC" 5e-06; cellfile "$D" cellMotion
out=$(brae_run "$D")
if echo "$out" | grep -q "gives patch \`farFieldMoving\` the type \`cellMotion\`" && [ -z "$(last "$D")" ]; then
    say "pimpleFoam: a cellMotionUx naming cellMotion on a slip point patch is refused by name" ok
else
    echo "$out" | grep -i brae | tail -3
    [ -n "$(last "$D")" ] && echo "  WITNESS brae ran it: U vs OpenFOAM with the file $(urel "$D" "$W/inc_of_file")"
    say "pimpleFoam: a cellMotionUx naming cellMotion on a slip point patch is refused by name" FAIL
fi
D="$W/inc_brae_derived"; stage "$D" "$INC" 5e-06; cellfile "$D" slip
out=$(brae_run "$D") && [ -n "$(last "$D")" ] \
    && say "pimpleFoam: NEGATIVE a cellMotionUx naming the derived types runs" ok \
    || { echo "$out" | tail -3; say "pimpleFoam: NEGATIVE a cellMotionUx naming the derived types runs" FAIL; }
D="$W/inc_brae_ctl"; stage "$D" "$INC" 5e-06; cellfile "$D" cellMotion
out=$(brae_run "$D" BRAE_CONTROL_CELL_MOTION_FILE_TYPES_IGNORED=1) && [ -n "$(last "$D")" ] \
    && say "pimpleFoam: FAIL-PROOF with the file's types ignored the witness file runs" ok \
    || { echo "$out" | tail -3; say "pimpleFoam: FAIL-PROOF with the file's types ignored the witness file runs" FAIL; }

# --- rhoCentralFoam: the refusal and its negative control
D="$W/rho_brae_file"; stage "$D" "$RHO" 1e-08; cellfile "$D" cellMotion
out=$(brae_run "$D")
echo "$out" | grep -q "gives patch \`farFieldMoving\` the type \`cellMotion\`" && [ -z "$(last "$D")" ] \
    && say "rhoCentralFoam: a cellMotionUx naming cellMotion on a slip point patch is refused by name" ok \
    || { echo "$out" | grep -i brae | tail -3; say "rhoCentralFoam: a cellMotionUx naming cellMotion on a slip point patch is refused by name" FAIL; }
D="$W/rho_brae_derived"; stage "$D" "$RHO" 1e-08; cellfile "$D" slip
out=$(brae_run "$D") && [ -n "$(last "$D")" ] \
    && say "rhoCentralFoam: NEGATIVE a cellMotionUx naming the derived types runs" ok \
    || { echo "$out" | tail -3; say "rhoCentralFoam: NEGATIVE a cellMotionUx naming the derived types runs" FAIL; }

[ $fail = 0 ] && echo PASS || { echo FAIL; exit 1; }
