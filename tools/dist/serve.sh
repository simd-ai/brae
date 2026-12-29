#!/bin/bash
# One rented machine's part of a distributed run, started in its runner container in a checkout of the run's
# commit: build, then serve test batches from BRAE_DIST_DIR (tools/dist/worker.py) until the coordinator stops it.
#   BRAE_DIST_DIR    the directory the relay mirrors to the coordinator (required)
#   BRAE_DIST_SLOTS  tests at once (default 16)
#   BRAE_DIST_GPU_LANES  brae runs on the GPU at once (default 0: no limit; worker.py --gpu-lanes)
#   BRAE_DIST_MPS    0 (default) or 1: CUDA MPS shares the GPU between processes, but one fatal GPU error tears down
#                    every process on it, so tests would share faults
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
cmake --preset dev -DCMAKE_CUDA_ARCHITECTURES=native > "$HOME/dist-build.log" 2>&1 || fail "configure failed"
cmake --build build -j "$(nproc)" >> "$HOME/dist-build.log" 2>&1 || fail "build failed"
echo "built in $(( $(date +%s) - s )) s"
if [ "${BRAE_DIST_MPS:-0}" = 1 ]; then
    export CUDA_MPS_PIPE_DIRECTORY=$HOME/.mps/pipe CUDA_MPS_LOG_DIRECTORY=$HOME/.mps/log
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    nvidia-cuda-mps-control -d || fail "CUDA MPS did not start"
    trap 'echo quit | nvidia-cuda-mps-control' EXIT
fi
# tools/of_refs's directory, for batches the coordinator runs in a reference mode (worker.py --refs)
refs=${BRAE_DIST_REFS:-$HOME/refs}
mkdir -p "$refs"
[ -d "$refs/shims" ] || bash -c 'source /usr/lib/openfoam/openfoam2412/etc/bashrc > /dev/null 2>&1
                                python3 tools/of_refs/ofrefs.py shims "$1"' _ "$refs/shims" > /dev/null \
    || fail "tools/of_refs shims could not be made"
python3 tools/dist/worker.py --build build --dir "$dir" --slots "${BRAE_DIST_SLOTS:-16}" --units "$(nproc)" \
    --name "${BRAE_DIST_NAME:-$(hostname)}" --refs "$refs" --gpu-lanes "${BRAE_DIST_GPU_LANES:-0}"
