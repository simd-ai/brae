#!/bin/bash
# The GB10's part of a distributed run (.github/workflows/gpu-full-dist.yml), in BRAE_DIST_RUN.
#   gb10.sh coordinate   start the coordinator in the background, over this machine and every rented machine the
#                        scaler's relay brings into $BRAE_DIST_RUN/pool; it needs only the configured tree's test list,
#                        so the rented machines get work while this one still builds
#   gb10.sh serve        this machine's worker, then the coordinator's verdict: exit 0 only when every frozen test
#                        has its one accepted result (tools/dist/coord.py)
#   BRAE_DIST_SLOTS  tests at once here (default 4, gpu-full's -j4)
#   BRAE_DIST_TIMES  measured times per kind of machine, read for the order and updated (default ~/.cache/brae/dist-times)
set -uo pipefail
cd "$(dirname "$0")/../.."
run=${BRAE_DIST_RUN:?}
case "${1:-}" in
coordinate)
    t0=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["t0"])' "$run/request.json")
    times=${BRAE_DIST_TIMES:-$HOME/.cache/brae/dist-times}
    mkdir -p "$times" "$run/gb10/queue"
    nohup bash -c 'python3 -u tools/dist/coord.py "$@" > "$0/coord.log" 2>&1; echo $? > "$0/coord.rc"' "$run" \
        --tests "$run/frozen.json" --out "$run/out" --t0 "$t0" --commit "$GITHUB_SHA" \
        --worker "gb10=$run/gb10:gb10" --pool "$run/pool:x86" --authoritative gb10 \
        --placement tools/dist/placement.json --resources tools/dist/resources.json --keep-times "$times" \
        --judged-label known-red --judged-label diagnostic > /dev/null 2>&1 &
    echo "coordinator started (log: $run/coord.log)" ;;
serve)
    python3 tools/dist/worker.py --build build --dir "$run/gb10" --slots "${BRAE_DIST_SLOTS:-4}" \
        --units "$(nproc)" --name gb10 > "$run/gb10-worker.log" 2>&1
    w=$?
    while [ ! -f "$run/coord.rc" ]; do sleep 5; done
    cat "$run/out/report.txt" 2>/dev/null || tail -50 "$run/coord.log"
    rc=$(cat "$run/coord.rc")
    [ "$w" = 0 ] || { echo "::error::the GB10's worker failed (log: $run/gb10-worker.log)"; rc=1; }
    exit "$rc" ;;
*)
    echo "usage: gb10.sh coordinate|serve" >&2; exit 2 ;;
esac
