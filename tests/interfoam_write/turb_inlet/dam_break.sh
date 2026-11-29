#!/usr/bin/env bash
# The device kEpsilon's turbulent inlets on RAS/damBreak's atmosphere, staged (see _common.sh).
. "$(dirname "$0")/../lib.sh"
. "$(dirname "$0")/_common.sh"
# RAS/damBreak as arm G stages it (adjustable to 0.06, written at 0.05), the atmosphere's k and epsilon the two inlets.
# THE DEVICE ARM IS HELD. The host arm is REPORTED: its closure is 3.4e-06 off OpenFOAM in k here, at atmosphere face 20
# and its cell, on develop as well. The same closure inside the device loop (BRAE_INTER_HOST_CLOSURE=1) gives the same
# number, so it is the host closure's own. It needs BOTH inlets: with the k inlet alone, or the epsilon inlet alone, the
# host arm is 1.4e-12 off (jobs 5889940, 5890154) -- so it is the epsilon inlet's read of k's patch value on a turbulent
# inlet's face. Recorded, not changed here.
# MEASURED (Arrhenius, one GH200, OpenFOAM v2412 serial, jobs 5889692, 5890154), at 0.05:
#   develop 686c1002's device arm: the run stops at t = 0.0043, "deviceCorrectInterTurbulence needs a positive deltaT" --
#     k = 0 on the 20 inflow faces, epsilon 0 from it, and nut there 0/0
#   this change's device arm: every file within 2e-10 (worst cumulativeContErr 2.0e-12); the host arm 3.4e-06 (k)
#   premise: 20 inflow faces, |U_b| up to 1.3e-01, OpenFOAM's k there exactly 1.5 I^2 |U_b|^2
#   control (one step, t = 0.0012): k 2.1e-06
stage "$RAS" "$W/of_ti" 0.06 adjustable 0.05 0 || exit 1
turb_inlet_stage "$W/of_ti" epsilon 0.01 || exit 1
runof "$W/of_ti"
[ "$(timedirs "$W/of_ti")" = "0.05 " ] || say "premise: OpenFOAM writes {0.05} [$(timedirs "$W/of_ti")]" FAIL
read -r nin umax kgap <<< "$(turb_inlet_premise "$W/of_ti" 0.05)"
[ "${nin:-0}" -gt 0 ] && python3 -c "import sys; sys.exit(0 if float('$umax') > 0 and float('$kgap') < 1e-12 else 1)" \
    && say "premise: $nin atmosphere faces draw air in, |U_b| up to $umax, and OpenFOAM's k there is 1.5 I^2 |U_b|^2 ($kgap)" ok \
    || say "premise: $nin atmosphere faces draw air in, |U_b| up to $umax, and OpenFOAM's k there is 1.5 I^2 |U_b|^2 ($kgap)" FAIL
for arm in $ARMS; do
    stage "$RAS" "$W/br_ti_$arm" 0.06 adjustable 0.05 0 || exit 1
    turb_inlet_stage "$W/br_ti_$arm" epsilon 0.01 || exit 1
    runbrae "$W/br_ti_$arm" "$arm"
    python3 "$CMP" "$W/of_ti" "$W/br_ti_$arm" 0.05 > "$W/cmp_ti_$arm.txt" 2>&1
    if [ "$arm" = host ]; then
        say "[host] reported: $(judge "host" "$W/cmp_ti_$arm.txt" "$BOUND_FIELDS" | grep -m1 -o 'worst .*' )" ok
        continue
    fi
    judge "turbulent inlets $arm" "$W/cmp_ti_$arm.txt" "$BOUND_FIELDS" \
        && say "[$arm] RAS/damBreak with the atmosphere's turbulent inlets: every value within $BOUND_FIELDS" ok \
        || { say "[$arm] RAS/damBreak with the atmosphere's turbulent inlets: every value within $BOUND_FIELDS" FAIL; grep -v RESULT "$W/cmp_ti_$arm.txt" | grep -B1 "^      " | head -12; }
done
[ $GPU -eq 1 ] && turb_inlet_control "$RAS" epsilon 0.01 0.001 timeStep 1 0
finish "the device kEpsilon's turbulent inlets read U's and k's patch values"
