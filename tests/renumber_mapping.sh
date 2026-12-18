#!/usr/bin/env bash
# BRAE_RENUMBER's mesh and maps (tests/test_renumber_mapping.cu) on the committed pitzDaily, with OpenFOAM's own cell
# centres as the oracle of the files' order: `postProcess -func writeCellCentres` on the case as it is.
#
# Each method (cm, rcm) must pass every check. THE CONTROL: BRAE_CONTROL_RENUMBER_WRITE_UNMAPPED=1 writes the lists in
# the run's order, and the run must then fail, on the write checks and on OpenFOAM's centres, and on nothing else.
set -u
PROBE="${1:?test_renumber_mapping binary}"
SRC="${2:?committed pitzDaily case dir}"
W="${3:?work dir}"
OFBASHRC=${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}

[ -f "$SRC/constant/polyMesh/points" ] || { echo "SKIP: fixture '$SRC' not present"; exit 125; }
[ -f "$OFBASHRC" ] || { echo "SKIP: real OpenFOAM not available"; exit 125; }
set +u
# shellcheck disable=SC1091
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v postProcess > /dev/null 2>&1 || { echo "SKIP: postProcess not on PATH"; exit 125; }

rm -rf "$W"
mkdir -p "$W"
cp -r "$SRC/constant" "$SRC/system" "$SRC/0" "$W/"
rm -f "$W"/constant/polyMesh/.brae_*
( cd "$W" && postProcess -func writeCellCentres -time 0 > log.postProcess 2>&1 ) || { echo "FAIL: postProcess"; exit 1; }
[ -f "$W/0/C" ] || { echo "FAIL: OpenFOAM wrote no 0/C"; exit 1; }

rc=0
for m in cm rcm
do
    echo "== BRAE_RENUMBER=$m"
    "$PROBE" "$W" "$m" "$W/out-$m" "$W/0/C" > "$W/log.$m" 2>&1
    r=$?
    cat "$W/log.$m"
    [ $r -eq 0 ] || { echo "FAIL: $m"; rc=1; }
done

echo "== control: BRAE_CONTROL_RENUMBER_WRITE_UNMAPPED=1"
BRAE_CONTROL_RENUMBER_WRITE_UNMAPPED=1 "$PROBE" "$W" cm "$W/out-control" "$W/0/C" > "$W/log.control" 2>&1
r=$?
cat "$W/log.control"
if [ $r -eq 0 ]
then
    echo "FAIL: the control passed: the checks cannot see an unmapped write"
    rc=1
fi
# it fails where the map is skipped, and only there
nw=$(grep -c "FAIL write:" "$W/log.control")
nother=$(grep "^  FAIL" "$W/log.control" | grep -v -c "FAIL write:")
if [ "$nw" -lt 4 ] || [ "$nother" -ne 0 ]
then
    echo "FAIL: the control failed $nw write checks and $nother others (want every write check, 4, and nothing else)"
    rc=1
fi
[ $rc -eq 0 ] && echo "PASS" || echo "FAIL"
exit $rc
