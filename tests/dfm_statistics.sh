#!/usr/bin/env bash
# The digital-filter inlet's statistics (tests/test_dfm_statistics.cu): DFM and FSM must hold their targets; three controls
# must not -- BRAE_CONTROL_DFM_LUND_DIAGONAL (the stresses' off-diagonal lost), _NO_SHIFT (the box not rotated, the front
# slice alone renewed: the time correlation lost) and _FSM_NO_CORRELATE (FSM's time correlation lost). _SHIFT_LEFT, the box
# rotated the wrong way, is no control here: the kernel is symmetric, so it moves the instantaneous field (the OpenFOAM gate
# holds it) and leaves every statistic as it was (measured, Arrhenius 5990520).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_TEST_DFM_STATISTICS:-$ROOT/build/test_dfm_statistics}"
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
fail=0
say() { printf '  %-90s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
expect()   # <label> <want 0|1> <form> [<env>...]
{
    local label=$1 want=$2 form=$3
    shift 3
    local out
    out=$(env "$@" "$BIN" "$form" 2>&1)
    local rc=$?
    echo "$out" | sed 's/^/      /'
    if { [ "$want" = 0 ] && [ $rc = 0 ]; } || { [ "$want" = 1 ] && [ $rc = 1 ]; }; then
        say "$label" PASS
    else
        say "$label (rc $rc)" FAIL
    fi
}
expect "DFM: mean, stresses, time and e2 correlations within tolerance" 0 DFM
expect "FSM: mean, stresses, time and e2 correlations within tolerance" 0 FSM
expect "control DFM_LUND_DIAGONAL: DFM fails" 1 DFM BRAE_CONTROL_DFM_LUND_DIAGONAL=1
expect "control DFM_NO_SHIFT: DFM fails" 1 DFM BRAE_CONTROL_DFM_NO_SHIFT=1
expect "control DFM_FSM_NO_CORRELATE: FSM fails" 1 FSM BRAE_CONTROL_DFM_FSM_NO_CORRELATE=1
[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
