#!/bin/bash
# The GB10's part of a distributed run (.github/workflows/gpu-full-dist.yml), in BRAE_DIST_RUN.
#   gb10.sh coordinate   start the coordinator in the background, over this machine and every rented machine the
#                        scaler's relay brings into $BRAE_DIST_RUN/pool; it needs only the configured tree's test list,
#                        so the rented machines get work while this one still builds
#   gb10.sh serve        this machine's worker, then the coordinator's verdict: exit 0 only when every frozen test
#                        has its one accepted result (tools/dist/coord.py)
#   BRAE_DIST_SLOTS  tests at once here (default 4, gpu-full's -j4)
#   BRAE_DIST_GPU_LANES  brae runs on the GPU at once (default 0: no limit; worker.py --gpu-lanes)
#   BRAE_DIST_MPS    0 (default) or 1: the tests share one CUDA MPS server (worker.py --gpu-mps)
#   BRAE_DIST_GPU_SHARE  under MPS, tests holding brae_gpu at once (default 1: not measured here)
#   BRAE_DIST_TIMES  measured times per kind of machine, read for the order and updated (default ~/.cache/brae/dist-times)
#   BRAE_DIST_REFS_MODE  OpenFOAM's runs (tools/of_refs): off (default: every run fresh), replay or strict (the trusted
#                    records in BRAE_REFS_ROOT/<kind>; replay runs fresh what has none, strict fails it), generate (every
#                    run fresh and recorded; the records go back for the CI scaler to publish)
#   BRAE_REFS_ROOT   the published records (written only by the CI scaler; default /var/lib/brae-ci-scaler/refs)
set -uo pipefail
cd "$(dirname "$0")/../.."
run=${BRAE_DIST_RUN:?}
mode=${BRAE_DIST_REFS_MODE:-off}
root=${BRAE_REFS_ROOT:-/var/lib/brae-ci-scaler/refs}
case "$mode" in off|replay|strict|generate) ;; *) echo "::error::reference mode $mode" >&2; exit 2 ;; esac
# OpenFOAM's bashrc through tools/of_refs/bashrc, as on the rented machines: the environment it makes is kept per
# input (1.2 s a source on the GB10, 30 to 40 sources a row gate), and the shims come first on PATH in a reference mode
export OFBASHRC=$PWD/tools/of_refs/bashrc OF_BASHRC=$PWD/tools/of_refs/bashrc
export BRAE_OF_ENV_CACHE=${BRAE_OF_ENV_CACHE:-$HOME/.cache/brae/of-env}
mkdir -p "$BRAE_OF_ENV_CACHE"
case "${1:-}" in
coordinate)
    t0=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["t0"])' "$run/request.json")
    times=${BRAE_DIST_TIMES:-$HOME/.cache/brae/dist-times}
    mkdir -p "$times" "$run/gb10/queue"
    refs=()
    if [ "$mode" != off ]; then
        refs=(--refs "$mode")
        if [ "$mode" != generate ]; then
            if [ -s "$root/x86/manifest.txt" ] && [ -s "$root/x86/index.json" ]; then
                refs+=(--refs-store "x86=$root/x86/store" --refs-manifest "x86=$root/x86/manifest.txt"
                       --refs-index "x86=$root/x86/index.json")
            else
                echo "::warning::no published x86 records in $root/x86: the rented machines run OpenFOAM fresh"
            fi
        fi
    fi
    nohup bash -c 'python3 -u tools/dist/coord.py "$@" > "$0/coord.log" 2>&1; echo $? > "$0/coord.rc"' "$run" \
        --tests "$run/frozen.json" --out "$run/out" --t0 "$t0" --commit "$GITHUB_SHA" \
        --worker "gb10=$run/gb10:gb10" --pool "$run/pool:x86" --authoritative gb10 \
        --placement tools/dist/placement.json --resources tools/dist/resources.json --keep-times "$times" \
        --judged-label known-red --judged-label diagnostic "${refs[@]}" > /dev/null 2>&1 &
    echo "coordinator started (log: $run/coord.log)" ;;
serve)
    refs=$run/gb10-refs
    mkdir -p "$refs"
    if [ "$mode" != off ]; then
        bash -c 'source /usr/lib/openfoam/openfoam2412/etc/bashrc > /dev/null 2>&1
                 python3 tools/of_refs/ofrefs.py shims "$1"' _ "$refs/shims" > /dev/null \
            || { echo "::error::tools/of_refs shims could not be made"; exit 1; }
        if [ "$mode" != generate ]; then
            [ -s "$root/gb10/manifest.txt" ] || echo "::warning::no published GB10 records in $root/gb10"
            ln -sfn "$root/gb10/store" "$refs/store"              # read through the trusted manifest, never written
            ln -sfn "$root/gb10/manifest.txt" "$refs/manifest.txt"
        fi
    fi
    python3 tools/dist/worker.py --build build --dir "$run/gb10" --slots "${BRAE_DIST_SLOTS:-4}" \
        --units "$(nproc)" --name gb10 --refs "$refs" --gpu-lanes "${BRAE_DIST_GPU_LANES:-0}" \
        $([ "${BRAE_DIST_MPS:-0}" = 1 ] && echo --gpu-mps --gpu-share "${BRAE_DIST_GPU_SHARE:-1}") > "$run/gb10-worker.log" 2>&1
    w=$?
    while [ ! -f "$run/coord.rc" ]; do sleep 5; done
    cat "$run/out/report.txt" 2>/dev/null || tail -50 "$run/coord.log"
    rc=$(cat "$run/coord.rc")
    [ "$w" = 0 ] || { echo "::error::the GB10's worker failed (log: $run/gb10-worker.log)"; rc=1; }
    exit "$rc" ;;
published)
    # generate: the CI scaler publishes the records while this job is in progress (it vouches for the directory)
    [ "$mode" = generate ] || exit 0
    for _ in $(seq 360); do [ -f "$run/refs-published.json" ] && break; sleep 5; done
    [ -f "$run/refs-published.json" ] || { echo "::error::the records were not published within 30 min"; exit 1; }
    python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
bad = 0
for kind, r in sorted(d["kinds"].items()):
    print("%s: %d added, %d already published, %d tests indexed, %d refused" % (
        kind, r["added"], r["kept"], r["tests_indexed"], len(r["refused"])))
    for f in r["refused"]:
        print("::error::refused %s" % json.dumps(f))
    bad += len(r["refused"])
sys.exit(1 if bad else 0)' "$run/refs-published.json" ;;
*)
    echo "usage: gb10.sh coordinate|serve|published" >&2; exit 2 ;;
esac
