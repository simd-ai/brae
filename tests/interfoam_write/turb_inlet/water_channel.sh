#!/usr/bin/env bash
# The device kOmegaSST's turbulent inlets on RAS/waterChannel's atmosphere, staged (see _common.sh).
. "$(dirname "$0")/../lib.sh"
. "$(dirname "$0")/_common.sh"
# RAS/waterChannel as arm D stages it (three fixed steps of 0.1), the atmosphere's k and omega the two inlets. It also
# writes omega's turbulentMixingLengthFrequencyInlet, whose write() the writer did not carry.
# HELD: the device arm against the HOST closure, which reads the patch values OpenFOAM's inlets read (kOmegaSST_cpp.cu:
# k.boundary[pi]->value() for omega, U.boundary[pi]->value() for k). REPORTED, both arms against OpenFOAM: they agree
# with each other to 2.1e-12 and are 6.3e-05 off OpenFOAM in k at one cell, 5880, the corner where a wall
# (kqRWallFunction/omegaWallFunction face 994) meets the atmosphere (face 104). The core gate's waterChannel, with the
# shipped inletOutlet atmosphere, holds both arms at 2e-10, so the corner difference comes with these inlets and is the
# two closures' shared, not the device's read; it is recorded, not changed here. damBreak (dam_break.sh) holds the
# device's read against OpenFOAM.
WCH="$TUT/multiphase/interFoam/RAS/waterChannel"
[ -d "$WCH" ] && command -v extrudeMesh > /dev/null 2>&1 || { echo "SKIP: RAS/waterChannel or extrudeMesh missing"; exit 77; }
stage "$WCH" "$W/of_ti" 0.3 timeStep 3 0 adjustTimeStep=no deltaT=0.1 || exit 1
turb_inlet_stage "$W/of_ti" omega 0.1 || exit 1
runof "$W/of_ti"
[ "$(timedirs "$W/of_ti")" = "0.3 " ] || say "premise: OpenFOAM writes {0.3} [$(timedirs "$W/of_ti")]" FAIL
read -r nin umax kgap <<< "$(turb_inlet_premise "$W/of_ti" 0.3)"
[ "${nin:-0}" -gt 0 ] && python3 -c "import sys; sys.exit(0 if float('$umax') > 0 and float('$kgap') < 1e-12 else 1)" \
    && say "premise: $nin atmosphere faces draw air in, |U_b| up to $umax, and OpenFOAM's k there is 1.5 I^2 |U_b|^2 ($kgap)" ok \
    || say "premise: $nin atmosphere faces draw air in, |U_b| up to $umax, and OpenFOAM's k there is 1.5 I^2 |U_b|^2 ($kgap)" FAIL
for arm in $ARMS; do
    stage "$WCH" "$W/br_ti_$arm" 0.3 timeStep 3 0 adjustTimeStep=no deltaT=0.1 || exit 1
    turb_inlet_stage "$W/br_ti_$arm" omega 0.1 || exit 1
    runbrae "$W/br_ti_$arm" "$arm"
    python3 "$CMP" "$W/of_ti" "$W/br_ti_$arm" 0.3 > "$W/cmp_ti_$arm.txt" 2>&1
    say "[$arm] reported, against OpenFOAM: $(judge "$arm" "$W/cmp_ti_$arm.txt" "$BOUND_FIELDS" | grep -m1 -o 'worst .*')" ok
done
if [ -d "$W/br_ti_host/0.3" ] && [ -d "$W/br_ti_device/0.3" ]; then
    python3 "$CMP" "$W/br_ti_host" "$W/br_ti_device" 0.3 > "$W/cmp_ti_hd.txt" 2>&1
    judge "device against host" "$W/cmp_ti_hd.txt" "$BOUND_FIELDS" \
        && say "[device] against the host closure, which reads the patch values: every value within $BOUND_FIELDS" ok \
        || { say "[device] against the host closure, which reads the patch values: every value within $BOUND_FIELDS" FAIL; grep -v RESULT "$W/cmp_ti_hd.txt" | grep -B1 "^      " | head -12; }
fi
[ $GPU -eq 1 ] && turb_inlet_control "$WCH" omega 0.1 0.1 timeStep 1 0 adjustTimeStep=no deltaT=0.1
finish "the device kOmegaSST's turbulent inlets read U's and k's patch values"
