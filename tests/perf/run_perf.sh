#!/usr/bin/env bash
# The performance baseline of one brae binary: the case set of tests/perf/perf_cases.py, each case run PERF_REPEATS
# times as separate processes on the default path (`brae -case`, through tests/default_path_run.sh), then once more
# under Nsight Systems for its transfers per step, and summarised.
#
#   run_perf.sh <brae> <out dir> [case regex]
#
#   PERF_REPEATS   runs of each case (default 3). The runs go round the cases in turn (case 1, 2, ..., then again),
#                  so a drift of the node over the job spreads over every case instead of landing on one.
#   PERF_NSYS      n1,n2 (or n1:n2, which survives sbatch --export): the step counts of the two Nsight Systems runs whose difference is the per-step count
#                  (default 5,15); 0 skips them. Needs `nsys` on PATH.
#   PERF_CASES     a directory of cases already built by perf_cases.py (default <out dir>/cases, built here)
#   PERF_CONTROL   NAME=VALUE words set for brae (through default_path_run.sh): a fail-proof's deliberately worse run,
#                  e.g. BRAE_READ_SCALAR_SYNC=1. Empty for a measurement; the JSON records it.
#   PERF_BASELINE  a baseline summary.json (one job's, or several merged by perf_compare.py merge): the new set is
#                  compared with it at the end, the verdict in <out dir>/compare.md, and the exit status is 1 when a
#                  case is flagged
#   PERF_TIMEOUT   seconds a run may take before it is killed and recorded as failed (default 900)
#   PERF_KEEP      1 keeps each case's last working copy (its fields and logs); by default only the logs are kept.
#   OF_BASHRC      OpenFOAM's etc/bashrc (or a wrapper that puts its utilities on PATH), sourced for the meshing.
#                  FOAM_TUTORIALS must then name the v2412 tutorials.
#
# Output: <out dir>/cases/<id> (the built cases), runs/<id>/run<k>.{json,log}, nsys/<id>.json, meta.json,
# summary.json and table.md. Compare two outputs with tests/perf/perf_compare.py compare.
#
# The machine must be otherwise idle on its GPU: the device memory figure is the process's, but the time per step
# is not protected from another process on the same GPU.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
BRAE=$(readlink -f "${1:?usage: run_perf.sh <brae> <out dir> [case regex]}")
OUT=${2:?usage: run_perf.sh <brae> <out dir> [case regex]}
SEL=${3:-.}
REPEATS=${PERF_REPEATS:-3}
NSYS=${PERF_NSYS:-5,15}
[ -x "$BRAE" ] || { echo "run_perf: no brae at $BRAE"; exit 2; }
mkdir -p "$OUT" || exit 2
OUT=$(cd "$OUT" && pwd)
if [ -n "${OF_BASHRC:-}" ]
then
    set +u
    # shellcheck disable=SC1090
    . "$OF_BASHRC" > /dev/null 2>&1
    set -u
fi
command -v blockMesh > /dev/null || { echo "run_perf: no blockMesh on PATH (set OF_BASHRC)"; exit 2; }
[ -d "${FOAM_TUTORIALS:-}" ] || { echo "run_perf: FOAM_TUTORIALS is not a directory"; exit 2; }

python3 -B - "$OUT/meta.json" "$BRAE" "$ROOT" "$REPEATS" "$NSYS" "$SEL" << 'PY'
import hashlib, json, os, subprocess, sys, time
out, brae, root, repeats, nsys, sel = sys.argv[1:7]
h = hashlib.sha256(open(brae, 'rb').read()).hexdigest()
def sh(c):
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ''
src = ''
if os.path.exists(os.path.join(root, 'SOURCE_COMMIT')):
    src = open(os.path.join(root, 'SOURCE_COMMIT')).read().strip()
elif os.path.isdir(os.path.join(root, '.git')) or os.path.isfile(os.path.join(root, '.git')):
    src = sh('git -C %s describe --always --dirty' % root)
json.dump({'brae': brae, 'brae_sha256': h, 'harness_source': src, 'host': os.uname().nodename,
           'gpu': sh('nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader'),
           'cpus_allowed': len(os.sched_getaffinity(0)), 'repeats': int(repeats), 'nsys_steps': nsys,
           'cases': sel, 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'slurm_job': os.environ.get('SLURM_JOB_ID')}, open(out, 'w'), indent=1)
print('brae %s (sha256 %s) on %s' % (brae, h[:16], os.uname().nodename))
PY

CDIR=${PERF_CASES:-$OUT/cases}
echo "== building the cases in $CDIR, $(date -u +%H:%M:%SZ)"
python3 -B "$HERE/perf_cases.py" build "$CDIR" "$SEL" | tee "$OUT/build.log"
[ -n "${PERF_CONTROL:-}" ] && echo "== CONTROL run: $PERF_CONTROL"
CASES=$(python3 -B "$HERE/perf_cases.py" list "$SEL" | awk '{print $1}')
echo "== timed runs, $REPEATS of each, $(date -u +%H:%M:%SZ)"
for r in $(seq 1 "$REPEATS")
do
    for c in $CASES
    do
        [ -f "$CDIR/$c/case.json" ] || continue
        mkdir -p "$OUT/runs/$c"
        python3 -B "$HERE/perf_run.py" time "$CDIR/$c" "$BRAE" "$OUT/work/$c" "$OUT/runs/$c/run$r.json"
        cp "$OUT/work/$c/brae.log" "$OUT/runs/$c/run$r.log" 2> /dev/null
        cp "$OUT/work/$c/brae.err" "$OUT/runs/$c/run$r.err" 2> /dev/null
    done
done
if [ "$NSYS" != 0 ] && command -v nsys > /dev/null
then
    echo "== Nsight Systems, $NSYS steps, $(date -u +%H:%M:%SZ)"
    mkdir -p "$OUT/nsys"
    for c in $CASES
    do
        [ -f "$CDIR/$c/case.json" ] || continue
        python3 -B "$HERE/perf_run.py" nsys "$CDIR/$c" "$BRAE" "$OUT/work/nsys_$c" "$OUT/nsys/$c.json" "$NSYS"
        for n in ${NSYS//[,:]/ }
        do
            cp "$OUT/work/nsys_${c}_$n/nsys.log" "$OUT/nsys/${c}_$n.log" 2> /dev/null
            for f in "$OUT/work/nsys_${c}_$n"/stats_*.csv
            do
                [ -f "$f" ] && cp "$f" "$OUT/nsys/${c}_${n}_$(basename "$f")"
            done
        done
    done
elif [ "$NSYS" != 0 ]
then
    echo "== no nsys on PATH: transfer counts skipped"
fi
[ "${PERF_KEEP:-0}" = 1 ] || rm -rf "$OUT/work"
echo "== summary, $(date -u +%H:%M:%SZ)"
python3 -B "$HERE/perf_compare.py" summarize "$OUT"
if [ -n "${PERF_BASELINE:-}" ]
then
    echo "== against $PERF_BASELINE"
    python3 -B "$HERE/perf_compare.py" compare "$PERF_BASELINE" "$OUT/summary.json" --table "$OUT/compare.md"
    exit $?
fi
