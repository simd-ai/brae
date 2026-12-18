#!/usr/bin/env bash
# A Gauss-Seidel solve whose matrix has a COUPLED PAIR keeps the host smoother by default.
#
# The user's decision of 2026-12-18 made the level-scheduled device loop the default sweep on a mesh wide enough
# for it (tests/gs_path_rule.sh), OpenFOAM's sweep to the bit on a matrix without a pair
# (tests/gs_host_smoother_identity.sh). A pair is another matter. OpenFOAM's sweep starts every pass with
# bPrime = source and moves the pair's term on psi as it stands into it (symGaussSeidelSmoother.C:116-141,
# GaussSeidelSmoother.C:116-141); the host smoother does that (hostSweep); the graphed device walk carries no pair,
# and the device loop that does carries it in other arithmetic, slower. So a cyclic or cyclicAMI matrix stays on
# the host smoother unless BRAE_GS_HOST_SMOOTHER=0 asks for the device loop by name
# (device_amg_gauss_seidel.cu, WHICH SWEEP RUNS).
#
# On RAS/damBreakPorousBaffle's W row (a cyclic baffle through the column, 2,268 cells, two pinned steps): alpha's
# MULESCorr pre-solve and k and epsilon on symGaussSeidel in OpenFOAM's order (lib.sh), every matrix with the pair.
#   ARMS      the default arm announces the host smoother for a coupled pair and no device-loop sweep; the
#             BRAE_GS_HOST_SMOOTHER=1 arm announces the switch.
#   IDENTITY  the default arm and the BRAE_GS_HOST_SMOOTHER=1 arm (develop's default until this change): every
#             Solving-for line and every written file identical.
#   ORACLE    the default arm within the row's device bound of OpenFOAM.
#   CONTROL   the default arm with BRAE_CONTROL_HOST_GS_PAIR_DROPPED=1, the sweep without the pair as the device
#             walk runs it (the residual and the stop still see the pair), puts a field over that bound: what this
#             gate reads if a coupled matrix is moved to a sweep that leaves the pair out.
. "$(dirname "$0")/../lib.sh"
[ $GPU -eq 1 ] || { echo "SKIP: no GPU for the device arm"; exit 77; }
key=damBreakPorousBaffle
wcase $key of > "$W/gc_stage.txt" 2>&1
o="$W/w_of_$key"
[ -d "$o" ] || { say "$key did not stage" FAIL; finish "a coupled pair's Gauss-Seidel solve keeps the host smoother"; }
bound=$BOUND_WD
solves() { grep -a "Solving for" "$1/log.brae"; }
files() { ( cd "$1" && for t in $(timedirs .); do find "$t" -type f; done | sort ); }
for v in def host ctl; do
    e="$W/gc_$v"
    rm -rf "${e:?}"
    mkdir -p "$e"
    cp -r "$o/0" "$o/constant" "$o/system" "$e/"
    case $v in
        def)  runbrae "$e" device -u BRAE_GS_HOST_SMOOTHER BRAE_PRINT_TURB_SOLVES=1 ;;
        host) runbrae "$e" device BRAE_GS_HOST_SMOOTHER=1 BRAE_PRINT_TURB_SOLVES=1 ;;
        # the control is expected to differ: run directly, runbrae would end the gate on a failed run
        ctl)  ( cd "$e" && env -u BRAE_GS_HOST_SMOOTHER BRAE_CONTROL_HOST_GS_PAIR_DROPPED=1 "$BIN" -case . -device \
                    > log.brae 2>&1 )
              echo $? > "$e/rc" ;;
    esac
done
d="$W/gc_def"
h="$W/gc_host"
c="$W/gc_ctl"
# ARMS: what each arm ran, from its own announce
arms=0
grep -aq "smoothSolver: host smoother .*for a coupled pair" "$d/log.brae" || arms=1
grep -aq "smoothSolver: device loop\|symGaussSeidel: fused walk" "$d/log.brae" && arms=1
grep -aq "smoothSolver: host smoother .*selected by BRAE_GS_HOST_SMOOTHER" "$h/log.brae" || arms=1
what="ARMS  default: the host smoother for a coupled pair and no device-loop sweep; =1 names the switch"
[ $arms -eq 0 ] && say "$what" ok || say "$what" FAIL
# IDENTITY: the k and epsilon solves reported, every Solving-for line and every written file the same bytes
same=1
nk=$(solves "$d" | grep -c "Solving for k,")
ne=$(solves "$d" | grep -c "Solving for epsilon,")
nl=$(solves "$d" | wc -l)
[ "$nk" -ge 2 ] && [ "$ne" -ge 2 ] || { same=0; echo "  the default arm reported $nk k and $ne epsilon solves"; }
diff <(solves "$d") <(solves "$h") > /dev/null || { same=0; diff <(solves "$d") <(solves "$h") | head -4; }
[ "$(files "$d")" = "$(files "$h")" ] || { same=0; echo "  the two arms wrote different file sets"; }
nf=0
for f in $(files "$d"); do
    nf=$((nf + 1))
    cmp -s "$d/$f" "$h/$f" || { same=0; echo "  differs: $f"; }
done
[ $nf -gt 0 ] || same=0
what="IDENTITY  default and BRAE_GS_HOST_SMOOTHER=1: $nl Solving-for lines ($nk k, $ne epsilon) and $nf files identical"
[ $same -eq 1 ] && say "$what" ok || say "$what" FAIL
python3 "$CMP" "$o" "$d" $(timedirs "$o") > "$W/cmp_gc_def.txt" 2>&1
judge "$key default" "$W/cmp_gc_def.txt" "$bound" "$o/log.interFoam" \
    && say "ORACLE  the default arm: every file within $bound of OpenFOAM" ok \
    || say "ORACLE  the default arm: every file within $bound of OpenFOAM" FAIL
if [ "$(cat "$c/rc")" = 0 ]; then
    python3 "$CMP" "$o" "$c" $(timedirs "$o") > "$W/cmp_gc_ctl.txt" 2>&1
    python3 - "$W/cmp_gc_ctl.txt" "$bound" > "$W/gc_control.txt" <<'PY'
import json, sys
r = json.loads([l for l in open(sys.argv[1]) if l.startswith('RESULT ')][-1][7:])
f = max(((k, v['rel']) for k, v in r['files'].items() if 'cumulativeContErr' not in k), key=lambda kv: kv[1])
print('%s %.1e' % f)
sys.exit(0 if f[1] > float(sys.argv[2]) else 1)
PY
    rc=$?
    what="CONTROL  the sweep without the pair (BRAE_CONTROL_HOST_GS_PAIR_DROPPED=1) puts a field over $bound ($(cat "$W/gc_control.txt"))"
    [ $rc -eq 0 ] && say "$what" ok || say "$what" FAIL
else
    say "CONTROL  the sweep without the pair (BRAE_CONTROL_HOST_GS_PAIR_DROPPED=1) ran" FAIL
    tail -3 "$c/log.brae" | sed 's/^/      /'
fi
finish "a coupled pair's Gauss-Seidel solve keeps the host smoother, OpenFOAM's sweep with the pair"
