#!/usr/bin/env bash
# ONE STOCK TUTORIAL END TO END: brae's default path against serial OpenFOAM v2412, both run as shipped to the
# case's endTime, compared at every write by the rule frozen from OpenFOAM's own envelope (the user's decision of
# 2026-12-18; the rule is compare.py's header).
#
#   run_case.sh all    <solver> <setup> <work>   every step below, in order; exit 0 only for class 1
#   run_case.sh stage  <solver> <setup> <work>   stage.sh into <work>/stage, then the arm copies of, of_ulp, of_pcg
#                                                (variants.py) and brae
#   run_case.sh of     <work> <arm>              OpenFOAM's solver in <work>/<arm> (of, of_ulp or of_pcg)
#   run_case.sh brae   <work>                    `brae -case <work>/brae` through tests/default_path_run.sh: what a
#                                                user runs, with no BRAE_* variable
#   run_case.sh freeze <work>                    compare.py freeze: the envelope and the ceilings, from OpenFOAM only
#   run_case.sh judge  <work> [arm]              compare.py judge: brae against the frozen rule; verdict.json + .md
#   run_case.sh control <work> NAME=VALUE [arm]  brae's default path with one BRAE_CONTROL_* defect, in <work>/brae_ctl;
#                                                `judge <work> brae_ctl` must then fail: the rule's negative control.
#                                                NAME=VALUE,NAME=VALUE sets several (a diagnostic arm: the case's own
#                                                solvers, BRAE_PRESSURE_CASE_SOLVER=1,..., in an arm named after it)
#
# Each arm writes <work>/<arm>/e2e_run.json: its exit code, wall seconds, and the last time it wrote. The OpenFOAM
# arms need an OpenFOAM shell (OFBASHRC is sourced when set); brae is BRAE_BIN, else <build>/brae. FOAM_ETC (or an
# OpenFOAM install) must be reachable for the tutorials' #includeEtc.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BIN=${BRAE_BIN:-$ROOT/build/brae}
OF_TIMEOUT=${E2E_OF_TIMEOUT:-172800}
BRAE_TIMEOUT=${E2E_BRAE_TIMEOUT:-172800}
OFBASHRC=${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}
if [ -f "$OFBASHRC" ] && ! command -v foamDictionary > /dev/null 2>&1
then
    # in a function: OpenFOAM's bashrc reads its caller's positional parameters as settings
    of_env() { . "$OFBASHRC" > /dev/null 2>&1; }
    set +u
    of_env
    set -u
fi

record()   # record <dir> <rc> <seconds>
{
    local last
    last=$(cd "$1" && ls -d [0-9]* 2> /dev/null | grep -E '^[0-9.eE+-]+$' | sort -g | tail -1)
    printf '{"rc": %d, "wall_s": %s, "last_time": "%s", "host": "%s"}\n' "$2" "$3" "$last" "$(hostname)" \
        > "$1/e2e_run.json"
}

stage()
{
    local solver=$1 setup=$2 work=$3
    case $setup in
        *'#'*)
            echo "run_case.sh: $setup is staged by a precursor solver run this runner does not reproduce"
            return 3
            ;;
    esac
    mkdir -p "$work" || return 1
    bash "$HERE/stage.sh" "$setup" "$work/stage" || return 1
    for arm in of of_ulp of_pcg brae
    do
        rm -rf "${work:?}/$arm"
        cp -r "$work/stage" "$work/$arm" || return 1
    done
    python3 "$HERE/variants.py" ulp "$work/of_ulp" "$solver" > /dev/null || return 1
    python3 "$HERE/variants.py" pcg "$work/of_pcg" "$solver" > /dev/null || return 1
    printf '{"solver": "%s", "setup": "%s"}\n' "$solver" "$setup" > "$work/e2e_case.json"
}

run_of()
{
    local d=$1/$2 app t0 rc
    [ -d "$d" ] || { echo "run_case.sh: no $d"; return 1; }
    if [ "$2" = of_pcg ] && grep -q '"identical_to_base": true' "$d/e2e_variant.json" 2> /dev/null
    then
        echo '{"rc": 0, "wall_s": 0, "last_time": "", "skipped": "identical to the base run"}' > "$d/e2e_run.json"
        return 0
    fi
    app=$(sed -n 's/^application[ \t]*\([A-Za-z0-9_]*\).*/\1/p' "$d/system/controlDict" | head -1)
    t0=$(date +%s.%N)
    ( cd "$d" && timeout "$OF_TIMEOUT" "$app" > log.e2e_of 2>&1 )
    rc=$?
    record "$d" "$rc" "$(awk -v a="$(date +%s.%N)" -v b="$t0" 'BEGIN { printf "%.1f", a - b }')"
    return $rc
}

run_brae()
{
    local d=$1/brae t0 rc
    [ -x "$BIN" ] || { echo "run_case.sh: no brae at $BIN"; return 1; }
    t0=$(date +%s.%N)
    ( cd "$d" && timeout "$BRAE_TIMEOUT" "$ROOT/tests/default_path_run.sh" "$BIN" -case "$d" > log.e2e_brae 2>&1 )
    rc=$?
    record "$d" "$rc" "$(awk -v a="$(date +%s.%N)" -v b="$t0" 'BEGIN { printf "%.1f", a - b }')"
    return $rc
}

run_control()   # run_control <work> NAME=VALUE[,NAME=VALUE...] [arm]: brae's default path with these set, in <work>/<arm>
{
    local d=$1/${3:-brae_ctl} t0 rc settings
    [ -x "$BIN" ] || { echo "run_case.sh: no brae at $BIN"; return 1; }
    IFS=, read -r -a settings <<< "$2"
    rm -rf "$d"
    cp -r "$1/stage" "$d" || return 1
    echo "$2" > "$d/e2e_control.txt"
    t0=$(date +%s.%N)
    # the runner strips every BRAE_* variable, so the control is passed by it as a NAME=VALUE argument
    ( cd "$d" && timeout "$BRAE_TIMEOUT" "$ROOT/tests/default_path_run.sh" "${settings[@]}" "$BIN" -case "$d" > log.e2e_brae 2>&1 )
    rc=$?
    record "$d" "$rc" "$(awk -v a="$(date +%s.%N)" -v b="$t0" 'BEGIN { printf "%.1f", a - b }')"
    return $rc
}

cmd=${1:-}
shift
case $cmd in
    stage)  stage "$@" ;;
    of)     run_of "$@" ;;
    brae)   run_brae "$@" ;;
    freeze) python3 "$HERE/compare.py" freeze "$1" ;;
    judge)  python3 "$HERE/compare.py" judge "$@" ;;
    control) run_control "$@" ;;
    all)
        command -v foamDictionary > /dev/null 2>&1 || { echo "SKIP: no OpenFOAM (OFBASHRC)"; exit 77; }
        [ -x "$BIN" ] || { echo "SKIP: no brae at $BIN"; exit 77; }
        solver=$1
        setup=$2
        work=$3
        stage "$solver" "$setup" "$work" || exit $?
        run_of "$work" of &
        run_of "$work" of_ulp &
        run_of "$work" of_pcg &
        wait
        python3 "$HERE/compare.py" freeze "$work" || exit 1
        run_brae "$work"
        python3 "$HERE/compare.py" judge "$work"
        ;;
    *)
        sed -n '2,20p' "$0"
        exit 2
        ;;
esac
