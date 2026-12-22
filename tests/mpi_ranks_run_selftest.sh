#!/usr/bin/env bash
# tests/mpi_ranks_run.sh against fake launchers whose output and exit code are known:
#   1. one rank-0 line with the registered count, exit 0                 -> passes
#   2. four singletons, each printing np=1 and PASS (another MPI's mpiexec) -> fails
#   3. the right line but the launcher exits 3                             -> fails with 3
#   4. one line naming 2 ranks for a test registered at 4                  -> fails
set -u
TOOL="${1:-$(cd "$(dirname "$0")" && pwd)/mpi_ranks_run.sh}"
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
fail=0
printf '#!/usr/bin/env bash\necho "[rank 0/4] bound to GPU 0 of 1"\necho "test_gpu_bind: nproc=4  PASS (failures=0)"\n' > "$W/four"
printf '#!/usr/bin/env bash\nfor i in 1 2 3 4; do echo "test_proc_delta np=1: rel=0.000e+00"; echo PASS; done\n' > "$W/singletons"
printf '#!/usr/bin/env bash\necho "test_local_mesh np=2: V rel=0.000e+00"\nexit 3\n' > "$W/crash"
printf '#!/usr/bin/env bash\necho "test_local_mesh np=2: V rel=0.000e+00"\n' > "$W/two"
chmod +x "$W"/four "$W"/singletons "$W"/crash "$W"/two
arm()   # arm <name> <expected exit> <np> <launcher>
{
    bash "$TOOL" "$3" "$4" > "$W/$1.log" 2>&1
    local rc=$?
    if [ "$rc" = "$2" ]; then
        echo "ok:   $1 (exit $rc: $(tail -1 "$W/$1.log"))"
    else
        echo "FAIL: $1 -- exit $rc, expected $2"
        cat "$W/$1.log"
        fail=1
    fi
}
arm four_ranks_registered_four 0 4 "$W/four"
arm singletons_registered_four 1 4 "$W/singletons"
arm launcher_exit_kept 3 2 "$W/crash"
arm two_ranks_registered_four 1 4 "$W/two"
[ "$fail" -eq 0 ] && echo "PASS: a multi-rank test passes only on the rank count it is registered for"
exit "$fail"
