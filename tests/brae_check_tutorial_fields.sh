#!/usr/bin/env bash
# `brae check` on two stock pimpleFoam tutorials it refused while their solver reads them (the user's decision of
# 2026-12-18, the stock-tutorial end-to-end runs: check is what a user is told to run first).
#
#   brae_check_tutorial_fields.sh <brae binary> <work dir>
#
# ARM movingCone (laminar/movingCone, as shipped, blockMesh): its p and U carry no entry for the empty patch `axis`.
#   OpenFOAM gives an empty patch no entry names an empty patch field before any pattern is tried
#   (GeometricBoundaryField.C:274-292); check said "axis: no boundaryField entry covers this patch" and REFUSED.
#   PASS: the boundary line is ok and the verdict is not REFUSED.
#   CONTROL: the same mesh with `axis` retyped `patch`. OpenFOAM stops there ("Cannot find patchField entry for axis",
#   GeometricBoundaryField.C:314-336), and so must check: REFUSED, naming axis.
# ARM surfaceMountedCube (LES/surfaceMountedCube/fullCase, SpalartAllmarasIDDES, coarsened as
#   pimple_surfacemountedcube_vs_openfoam coarsens it, with its precursor's inlet data as its Allrun copies it): 0/k's
#   inlet is timeVaryingMappedFixedValue and the precursor's boundaryData holds R, L, nuTilda and U, no k. The model
#   reads nuTilda and nut (SpalartAllmarasBase.C:316-328, eddyViscosity.C:60-72), never k; check read every file and
#   REFUSED on boundaryData/inlet/0/k. PASS: the boundary line is ok, and it says a turbulence field was not built.
#   CONTROL: the same case under RAS kOmegaSST, which reads k: REFUSED, naming boundaryData/inlet/0/k.
# Needs OpenFOAM (OFBASHRC, else /usr/lib/openfoam/openfoam2412/etc/bashrc) for the meshes and the precursor; exit 77
# without it.
set -u
BIN="${1:?brae binary}"
WORK="${2:?work dir}"
TUT=${BRAE_OF_TUTORIALS:-/usr/lib/openfoam/openfoam2412/tutorials}
OFBASHRC=${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}
[ -x "$BIN" ] || { echo "SKIP: no brae at $BIN"; exit 77; }
[ -d "$TUT/incompressible/pimpleFoam/laminar/movingCone" ] || { echo "SKIP: no OpenFOAM tutorials at $TUT"; exit 77; }
if ! command -v blockMesh > /dev/null 2>&1
then
    [ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM to mesh with"; exit 77; }
    # in a function: OpenFOAM's bashrc reads its caller's positional parameters as settings, and this script's two
    # stopped it
    of_env() { . "$OFBASHRC" > /dev/null 2>&1; }
    set +u
    of_env
    set -u
fi
command -v blockMesh > /dev/null 2>&1 || { echo "SKIP: no blockMesh"; exit 77; }
rm -rf "$WORK"
mkdir -p "$WORK"
fail=0
pass=0
ok() { echo "ok:   $1"; pass=$((pass + 1)); }
bad() { echo "FAIL: $1 -- $2"; fail=$((fail + 1)); }

# check's boundary line, and its verdict line
check()   # check <case> <log>
{
    ( cd "$1" && "$BIN" check -case "$1" > "$2" 2>&1 )
    echo $?
}

# ---- movingCone -------------------------------------------------------------------------------------------------------------
MC=$WORK/movingCone
cp -r "$TUT/incompressible/pimpleFoam/laminar/movingCone" "$MC"
( cd "$MC" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh on movingCone"; exit 1; }
grep -q "axis" "$MC/0/U" && { echo "FAIL: movingCone's 0/U names axis now -- the premise moved"; exit 1; }
grep -A3 "^ *axis" "$MC/constant/polyMesh/boundary" | grep -q "type *empty" \
    || { echo "FAIL: movingCone's axis is no longer an empty patch -- the premise moved"; exit 1; }
rc=$(check "$MC" "$WORK/movingCone.log")
if grep -q "^  \[ok *\] boundary" "$WORK/movingCone.log" && ! grep -q "^verdict: REFUSED" "$WORK/movingCone.log"
then
    ok "movingCone: the empty patch axis with no entry is accepted (exit $rc: $(grep '\] boundary' "$WORK/movingCone.log" | cut -c1-110))"
else
    bad "movingCone" "exit $rc: $(grep -A3 '\] boundary' "$WORK/movingCone.log" | tr '\n' ' ' | cut -c1-300)"
fi
MCC=$WORK/movingCone_axis_patch
cp -r "$MC" "$MCC"
python3 - "$MCC/constant/polyMesh/boundary" <<'EOF'
import re, sys
p = sys.argv[1]
s = open(p).read()
s, n = re.subn(r'(\n\s*axis\s*\{[^}]*?type\s+)empty;', r'\1patch;', s)
s = re.sub(r'(\n\s*axis\s*\{[^}]*?inGroups\s+)[^;]*;', r'\g<1>1(patch);', s)
assert n == 1
open(p, 'w').write(s)
EOF
rc=$(check "$MCC" "$WORK/movingCone_axis_patch.log")
if [ "$rc" = 2 ] && grep -q "axis: no boundaryField entry covers this patch" "$WORK/movingCone_axis_patch.log"
then
    ok "CONTROL movingCone with axis a plain patch: refused, naming axis (exit $rc)"
else
    bad "CONTROL movingCone with axis a plain patch" "exit $rc: $(grep -A3 '\] boundary' "$WORK/movingCone_axis_patch.log" | tr '\n' ' ' | cut -c1-300)"
fi

# ---- surfaceMountedCube -----------------------------------------------------------------------------------------------------
SMC=$TUT/incompressible/pimpleFoam/LES/surfaceMountedCube
command -v boundaryFoam > /dev/null 2>&1 || { echo "SKIP: no boundaryFoam for the precursor"; exit 77; }
PC=$WORK/initChannel
cp -r "$SMC/initChannel" "$PC"
( cd "$PC" && cp -r 0.orig 0 && blockMesh > log.blockMesh 2>&1 && boundaryFoam > log.boundaryFoam 2>&1 ) \
    || { echo "FAIL: OpenFOAM's precursor channel"; exit 1; }
SD="$PC/postProcessing/surfaces/inlet"
ST=$(ls "$SD" | grep -E '^[0-9.e+-]+$' | sort -g | tail -1)
[ -n "$ST" ] && [ -f "$SD/$ST/U" ] || { echo "FAIL: the precursor sampled no inlet data -- the premise moved"; exit 1; }
SC=$WORK/fullCase
mkdir -p "$SC/constant/boundaryData/inlet/0"
cp -r "$SMC/fullCase/constant/." "$SC/constant/"
cp -r "$SMC/fullCase/system" "$SC/"
cp -r "$SMC/fullCase/0.orig" "$SC/0"
# fullCase/Allrun's copies, exactly: R, L, nuTilda and U
cp "$SD/points" "$SC/constant/boundaryData/inlet/"
cp "$SD/$ST/turbulenceProperties:R" "$SC/constant/boundaryData/inlet/0/R"
cp "$SD/$ST/turbulenceProperties:L" "$SC/constant/boundaryData/inlet/0/L"
cp "$SD/$ST/turbulenceProperties:nuTilda" "$SC/constant/boundaryData/inlet/0/nuTilda"
cp "$SD/$ST/U" "$SC/constant/boundaryData/inlet/0/U"
python3 - "$SC" <<'EOF'
import re, sys
c = sys.argv[1]
b = c + '/system/blockMeshDict'
s = open(b).read()
for key, old, new in (('nx1', '40', '10'), ('nx2', '40', '10'), ('nx3', '80', '20'), ('ny1', '30', '8'), ('nz2', '40', '10')):
    s, k = re.subn(r'(?m)^(%s\s+)%s;' % (key, old), r'\g<1>%s;' % new, s)
    assert k == 1, key + ' moved'
open(b, 'w').write(s)
k = open(c + '/0/k').read()
assert re.search(r'inlet\s*\{\s*type\s+timeVaryingMappedFixedValue;', k), 'k inlet is no longer timeVaryingMappedFixedValue'
t = open(c + '/constant/turbulenceProperties').read()
assert re.search(r'LESModel\s+SpalartAllmarasIDDES;', t), 'the model moved'
EOF
[ $? = 0 ] || { echo "FAIL: the surfaceMountedCube premise moved"; exit 1; }
( cd "$SC" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh on the coarsened fullCase"; exit 1; }
rc=$(check "$SC" "$WORK/fullCase.log")
if grep -q "^  \[ok *\] boundary.*turbulence field(s) the model does not read" "$WORK/fullCase.log" \
    && ! grep -q "^verdict: REFUSED" "$WORK/fullCase.log"
then
    ok "surfaceMountedCube: k, which SpalartAllmarasIDDES never reads, is not built (exit $rc: $(grep '\] boundary' "$WORK/fullCase.log" | cut -c1-140))"
else
    bad "surfaceMountedCube" "exit $rc: $(grep -A3 '\] boundary' "$WORK/fullCase.log" | tr '\n' ' ' | cut -c1-300); $(grep '^verdict' "$WORK/fullCase.log")"
fi
SCC=$WORK/fullCase_kOmegaSST
cp -r "$SC" "$SCC"
cat > "$SCC/constant/turbulenceProperties" <<'EOF'
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      turbulenceProperties;
}
simulationType  RAS;
RAS
{
    RASModel        kOmegaSST;
    turbulence      on;
    printCoeffs     on;
}
EOF
rc=$(check "$SCC" "$WORK/fullCase_kOmegaSST.log")
if [ "$rc" = 2 ] && grep -q "boundaryData/inlet/0/k" "$WORK/fullCase_kOmegaSST.log"
then
    ok "CONTROL surfaceMountedCube under kOmegaSST, which reads k: refused on boundaryData/inlet/0/k (exit $rc)"
else
    bad "CONTROL surfaceMountedCube under kOmegaSST" "exit $rc: $(grep -A3 '\] boundary' "$WORK/fullCase_kOmegaSST.log" | tr '\n' ' ' | cut -c1-300)"
fi

echo "brae_check_tutorial_fields: $pass passed, $fail failed"
[ $fail = 0 ]
