#!/bin/bash
# One rented machine's part of a distributed run, started in its runner container in a checkout of the run's
# commit: build, then serve test batches from BRAE_DIST_DIR (tools/dist/worker.py) until the coordinator stops it.
#   BRAE_DIST_DIR    the directory the relay mirrors to the coordinator (required)
#   BRAE_DIST_SLOTS  tests at once (default 16)
#   BRAE_DIST_MPS    1 (default): CUDA MPS, so concurrent brae processes share the GPU instead of time-slicing it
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
if [ "${BRAE_DIST_MPS:-1}" = 1 ]; then
    export CUDA_MPS_PIPE_DIRECTORY=$HOME/.mps/pipe CUDA_MPS_LOG_DIRECTORY=$HOME/.mps/log
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    nvidia-cuda-mps-control -d || fail "CUDA MPS did not start"
    trap 'echo quit | nvidia-cuda-mps-control' EXIT
fi
python3 tools/dist/worker.py --build build --dir "$dir" --slots "${BRAE_DIST_SLOTS:-16}" --units "$(nproc)" \
    --name "${BRAE_DIST_NAME:-$(hostname)}"
