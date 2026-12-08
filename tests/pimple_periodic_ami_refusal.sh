#!/usr/bin/env bash
# brae_pimpleFoam refuses a cyclicPeriodicAMI by name, where it used to run it on weights OpenFOAM does not use.
#
# WHAT IT HOLDS. A plain cyclicAMI pair takes the port of OpenFOAM's faceAreaWeightAMI (ami_interface.cuh); a periodic AMI's
# tiling is outside that port, so its pairs took the projected-polygon overlap, which on rotatingFanInRoom's AMI cylinder was
# up to 3.0e-02 off OpenFOAM's AMIWeights. The shared constructor (DeviceSimpleSolver, device_simple_foam.cu) now stops on
# the patch type before any interface is built. Two stock tutorials carry the type: pimpleFoam/RAS/
# oscillatingInletPeriodicAMI2D (this fixture, blockMesh alone) and axialTurbine_rotating_oneBlade.
# The fixture is the tutorial with its inlet channel's solidBody motion removed (staticFvMesh), so that no refusal of the
# motion can stand in front of this one, and one fixed step of 0.005 written.
#   R1  refused, naming the patch and cyclicPeriodicAMI, with no time written;
#   C1  CONTROL, the same mesh with its two periodic patches retyped cyclicAMI: without the refusal's words, it passes the
#       check and reaches the AMI interfaces' construction (buildAMIInterfaces, after the check), so the words are the patch
#       type's and the check is reached on this case. The retyped halves overlap only through the periodic transform the
#       type carried, so that construction stops on them ("brae AMI: source face ... overlaps no target face", Arrhenius
#       6288872); a written 0.005 would pass as well.
# Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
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
say()   # <text> <PASS|FAIL>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}
NEEDLE="is a cyclicPeriodicAMI. Its coupling weights would be brae's projected-polygon overlap"

stage()   # stage <dir> [sed program for blockMeshDict]
{
    cp -r "$ST" "$1" || return 1
    [ -n "${2:-}" ] && sed -i "$2" "$1/system/blockMeshDict"
    printf 'FoamFile { version 2.0; format ascii; class dictionary; object dynamicMeshDict; }\ndynamicFvMesh staticFvMesh;\n' \
        > "$1/constant/dynamicMeshDict"
    sed -i -e 's/^endTime .*/endTime         0.005;/' -e 's/^adjustTimeStep .*/adjustTimeStep  no;/' \
           -e 's/^writeControl .*/writeControl    timeStep;/' -e 's/^writeInterval .*/writeInterval   1;/' "$1/system/controlDict"
    grep -q '^endTime         0.005;' "$1/system/controlDict" && grep -q '^adjustTimeStep  no;' "$1/system/controlDict" \
        || { echo "FAIL: staging the controlDict in $1"; exit 1; }
    ( cd "$1" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh in $1"; tail -3 "$1/log.blockMesh"; exit 1; }
}

echo "== R1: oscillatingInletPeriodicAMI2D as shipped"
stage "$W/r1"
grep -q "cyclicPeriodicAMI" "$W/r1/constant/polyMesh/boundary" \
    && say "premise: the mesh carries cyclicPeriodicAMI patches" PASS \
    || say "premise: the mesh carries cyclicPeriodicAMI patches" FAIL
( cd "$W/r1" && "$BIN" -case . > log.brae 2>&1 )
rc=$?
written=$(cd "$W/r1" && ls -d [0-9]* 2>/dev/null | grep -v '^0$' | wc -l)
if [ "$rc" -ne 0 ] && grep -qF "patch 'ami1' $NEEDLE" "$W/r1/log.brae" && [ "$written" -eq 0 ]; then
    say "R1 refused by name (patch ami1, cyclicPeriodicAMI), no time written" PASS
else
    say "R1 refused by name (exit $rc, $written times written: $(grep -v NOTICE "$W/r1/log.brae" | tail -1 | cut -c1-80))" FAIL
fi

echo "== C1: CONTROL, the two periodic patches retyped cyclicAMI"
stage "$W/c1" 's/type cyclicPeriodicAMI;/type cyclicAMI;/'
grep -q "cyclicPeriodicAMI" "$W/c1/constant/polyMesh/boundary" \
    && say "C1 staging: no cyclicPeriodicAMI left in the mesh" FAIL \
    || say "C1 staging: no cyclicPeriodicAMI left in the mesh" PASS
( cd "$W/c1" && timeout 600 "$BIN" -case . > log.brae 2>&1 )
if ! grep -qF "$NEEDLE" "$W/c1/log.brae" && { [ -d "$W/c1/0.005" ] || grep -q "^.*brae AMI: " "$W/c1/log.brae"; }; then
    say "C1 passes the check without the refusal's words and reaches the AMI construction" PASS
else
    say "C1 passes the check without the refusal's words ($(grep -v NOTICE "$W/c1/log.brae" | tail -1 | cut -c1-70))" FAIL
fi

[ "$fail" -eq 0 ] && echo "PASS: a cyclicPeriodicAMI is refused by name" || echo "FAIL"
exit "$fail"
