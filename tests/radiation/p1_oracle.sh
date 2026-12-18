#!/bin/bash
# p1_oracle.sh [out dir] -- regenerate the P1 radiation oracle that tests/test_radiation_p1_cpp.cu reads
# (validation/radiationP1/<arm> by default): for each arm of tests/radiation/p1_case.py, run serial OpenFOAM v2412's
# rhoSimpleFoam with the instrumented P1 (tools/dumpP1, built here in a scratch copy) and keep
#   the case as the gate reads it, with `radiationModel P1` (the instrumented model is P1 with writes added: the same
#   numbers), its mesh, and the dumped iterations pruned to the files the test reads.
# Needs OpenFOAM v2412 in the environment (exit 77 without it).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
OUT=${1:-$ROOT/validation/radiationP1}
command -v rhoSimpleFoam > /dev/null || { echo "p1_oracle: OpenFOAM v2412 is not in the environment"; exit 77; }
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
cp -r "$ROOT/tools/dumpP1" "$W/dumpP1"
(cd "$W/dumpP1" && wmake libso > "$W/wmake.log" 2>&1) || { cat "$W/wmake.log"; exit 1; }
ITERS=$(python3 -B -c "import sys; sys.path.insert(0, '$HERE'); import p1_case; print(p1_case.DUMP_ITERS)")
KEEP="T G0 a e E sigmaEff gammaRad GEqn_diag GEqn_upper GEqn_lower GEqn_source GEqn_perf G T_Sh he Cpv Rp Ru Sh_diag Sh_source"
KEEP_PATCH="T G0 gammaRad deltaCoeffs G_refValue G_valueFraction GEqn_internalCoeffs GEqn_boundaryCoeffs G qr"
for arm in orth skew
do
    python3 -B "$HERE/p1_case.py" "$arm" "$W/$arm" P1Dump
    (cd "$W/$arm" && blockMesh > log.blockMesh 2>&1 && BRAE_DUMP_STAGE_ITER=$ITERS rhoSimpleFoam > log.rhoSimpleFoam 2>&1)
    grep -q "he patches updated before the radiation solve" "$W/$arm/log.rhoSimpleFoam"
    rm -rf "$OUT/$arm"
    python3 -B "$HERE/p1_case.py" "$arm" "$OUT/$arm" P1
    cp -r "$W/$arm/constant/polyMesh" "$OUT/$arm/constant/"
    for it in ${ITERS//,/ }
    do
        src="$W/$arm/dumpP1/$it"
        dst="$OUT/$arm/dumpP1/$it"
        mkdir -p "$dst"
        for f in $KEEP
        do
            cp "$src/$f" "$dst/"
        done
        for f in $KEEP_PATCH
        do
            for p in "$src/$f@"*
            do
                [ -e "$p" ] && cp "$p" "$dst/"
            done
        done
    done
    # the hook point, as OpenFOAM's own run reports it: how many of he's patches were updated when the radiation solved
    grep "he patches updated before the radiation solve" "$W/$arm/log.rhoSimpleFoam" | sort -u > "$OUT/$arm/dumpP1/hook.txt"
done
echo "p1_oracle: wrote $OUT"
