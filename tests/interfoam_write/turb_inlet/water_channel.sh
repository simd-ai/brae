#!/usr/bin/env bash
# The kOmegaSST turbulent inlets on RAS/waterChannel's atmosphere, staged (see _common.sh).
. "$(dirname "$0")/../lib.sh"
. "$(dirname "$0")/_common.sh"
# RAS/waterChannel as arm D stages it (three fixed steps of 0.1), the atmosphere's k and omega the two inlets.
# k's turbulentIntensityKineticEnergyInlet under kOmegaSST is REFUSED by the shared reader. Staged here with omega's
# turbulentMixingLengthFrequencyInlet, both closures agreed with each other to 2.1e-12 and sat 6.3e-05 off OpenFOAM v2412
# in k at one cell, 5880, the corner where a wall (kqRWallFunction/omegaWallFunction face 994) meets the atmosphere
# (face 104), while the core gate's waterChannel, with the shipped inletOutlet atmosphere, holds both arms at 2e-10. The
# difference is not localised and no stock tutorial pairs the inlet with kOmegaSST, so the pairing is refused.
# HELD: every arm refuses it by name and writes no time.
# REPORTED: omega's frequency inlet alone (k as the tutorial ships it), every arm against OpenFOAM -- whether the corner
# difference stays without the refused inlet. No interFoam tutorial uses that inlet; this is a record, not its gate.
WCH="$TUT/multiphase/interFoam/RAS/waterChannel"
[ -d "$WCH" ] && command -v extrudeMesh > /dev/null 2>&1 || { echo "SKIP: RAS/waterChannel or extrudeMesh missing"; exit 77; }
for arm in $ARMS; do
    stage "$WCH" "$W/br_ti_$arm" 0.3 timeStep 3 0 adjustTimeStep=no deltaT=0.1 || exit 1
    turb_inlet_stage "$W/br_ti_$arm" omega 0.1 || exit 1
    flag=""
    [ "$arm" = device ] && flag="-device"
    if ( cd "$W/br_ti_$arm" && "$BIN" -case . $flag > log.brae 2>&1 ); then
        say "[$arm] k turbulentIntensityKineticEnergyInlet under kOmegaSST: refused" FAIL
    elif grep -q 'is `turbulentIntensityKineticEnergyInlet` under kOmegaSST' "$W/br_ti_$arm/log.brae" \
            && [ ! -d "$W/br_ti_$arm/0.1" ]; then
        say "[$arm] k turbulentIntensityKineticEnergyInlet under kOmegaSST: refused by name, no time written" ok
    else
        say "[$arm] k turbulentIntensityKineticEnergyInlet under kOmegaSST: refused by name ($(grep -v NOTICE "$W/br_ti_$arm/log.brae" | tail -1 | cut -c1-80))" FAIL
    fi
done

# omega's frequency inlet alone: the staged k is put back to the tutorial's own
stage "$WCH" "$W/of_om" 0.3 timeStep 3 0 adjustTimeStep=no deltaT=0.1 || exit 1
cp "$W/of_om/0/k" "$W/k.shipped"
turb_inlet_stage "$W/of_om" omega 0.1 || exit 1
cp "$W/k.shipped" "$W/of_om/0/k"
runof "$W/of_om"
[ "$(timedirs "$W/of_om")" = "0.3 " ] || say "premise: OpenFOAM writes {0.3} [$(timedirs "$W/of_om")]" FAIL
for arm in $ARMS; do
    stage "$WCH" "$W/br_om_$arm" 0.3 timeStep 3 0 adjustTimeStep=no deltaT=0.1 || exit 1
    turb_inlet_stage "$W/br_om_$arm" omega 0.1 || exit 1
    cp "$W/k.shipped" "$W/br_om_$arm/0/k"
    runbrae "$W/br_om_$arm" "$arm"
    python3 "$CMP" "$W/of_om" "$W/br_om_$arm" 0.3 > "$W/cmp_om_$arm.txt" 2>&1
    say "[$arm] reported, omega's frequency inlet alone against OpenFOAM: $(judge "$arm" "$W/cmp_om_$arm.txt" "$BOUND_FIELDS" | grep -m1 -o 'worst .*')" ok
done
finish "k's turbulentIntensityKineticEnergyInlet under kOmegaSST is refused by name"
