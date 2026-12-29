#!/bin/bash
# One rented machine's part of a distributed run, started in its runner container in a checkout of the run's
# commit: build, then serve test batches from BRAE_DIST_DIR (tools/dist/worker.py) until the coordinator stops it.
#   BRAE_DIST_DIR    the directory the relay mirrors to the coordinator (required)
#   BRAE_DIST_SLOTS  tests at once (default 16)
#   BRAE_DIST_GPU_LANES  brae runs on the GPU at once (default 0: no limit; worker.py --gpu-lanes)
#   BRAE_DIST_MPS    0 (default) or 1: the tests share one CUDA MPS server (worker.py --gpu-mps); a test whose run
#                    spans a fatal GPU error on it runs again without MPS
#   BRAE_DIST_GPU_SHARE  under MPS, tests holding brae_gpu at once (default 3; worker.py --gpu-share); other locks
#                    shared under MPS are tools/dist/resources.json's mps_share
#   BRAE_DIST_NAME   the machine's name in the results
set -euo pipefail
cd "$(dirname "$0")/../.."
dir=${BRAE_DIST_DIR:?}
mkdir -p "$dir"
fail() { printf '%s\n' "$1" > "$dir/failed.tmp" && mv "$dir/failed.tmp" "$dir/failed"; exit 1; }
export OMPI_MCA_hwloc_base_binding_policy=none PYTHONUNBUFFERED=1
export OFBASHRC=$PWD/tools/of_refs/bashrc OF_BASHRC=$PWD/tools/of_refs/bashrc
export BRAE_OF_ENV_CACHE=${BRAE_OF_ENV_CACHE:-$HOME/.cache/brae/of-env}
mkdir -p "$BRAE_OF_ENV_CACHE"
s=$(date +%s)
command -v ccache > /dev/null && ccache -z > /dev/null
cmake --preset dev -DCMAKE_CUDA_ARCHITECTURES=native > "$HOME/dist-build.log" 2>&1 || fail "configure failed"
c=$(date +%s)
cmake --build build -j "$(nproc)" >> "$HOME/dist-build.log" 2>&1 || fail "build failed"
b=$(date +%s)
echo "built in $((b - s)) s"
# the build's times and compiler-cache counts go into the worker's identity (worker.py, BRAE_DIST_BUILD_INFO)
python3 - "$s" "$c" "$b" "$HOME/dist-build.json" <<'PY'
import json, subprocess, sys
s, c, b, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
info = {'serve_started': s, 'configure_s': c - s, 'build_s': b - c}
try:
    stats = subprocess.run(['ccache', '--print-stats'], capture_output=True, text=True, timeout=30).stdout
    info['ccache'] = {k: int(v) for k, v in (l.split('\t') for l in stats.splitlines() if l.count('\t') == 1)
                      if v.isdigit() and ('hit' in k or 'miss' in k or k == 'files_in_cache')}
except (OSError, subprocess.SubprocessError):
    pass
json.dump(info, open(out, 'w'))
PY
export BRAE_DIST_BUILD_INFO=$HOME/dist-build.json
# tools/of_refs's directory, for batches the coordinator runs in a reference mode (worker.py --refs)
refs=${BRAE_DIST_REFS:-$HOME/refs}
mkdir -p "$refs"
[ -d "$refs/shims" ] || bash -c 'source /usr/lib/openfoam/openfoam2412/etc/bashrc > /dev/null 2>&1
                                python3 tools/of_refs/ofrefs.py shims "$1"' _ "$refs/shims" > /dev/null \
    || fail "tools/of_refs shims could not be made"
python3 tools/dist/worker.py --build build --dir "$dir" --slots "${BRAE_DIST_SLOTS:-16}" --units "$(nproc)" \
    --name "${BRAE_DIST_NAME:-$(hostname)}" --refs "$refs" --gpu-lanes "${BRAE_DIST_GPU_LANES:-0}" \
    $([ "${BRAE_DIST_MPS:-0}" = 1 ] && echo --gpu-mps --gpu-share "${BRAE_DIST_GPU_SHARE:-3}" \
        $(python3 -c 'import json, sys
print(" ".join("--lock-share %s=%d" % kv for kv in json.load(open(sys.argv[1])).get("mps_share", {}).items()))' \
            tools/dist/resources.json))
