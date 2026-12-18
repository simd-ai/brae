#!/usr/bin/env bash
# Run one multi-rank test and hold it to the rank count it is registered for.
#   mpi_ranks_run.sh <np> <launcher> [launcher arguments...] <test binary>
# Passes only when the launcher exits 0 AND the run prints exactly one summary line `test_<name>: nproc=<n>` or
# `test_<name> np=<n>:` (rank 0's), with <n> equal to <np>. Why: an mpiexec from another MPI than the one the test is
# linked against starts <np> independent singletons, each printing nproc=1 -- and test_proc_delta and test_proc_interp
# print PASS whenever nproc is 1 -- so an exit code alone cannot tell a 4-rank run from four 1-rank runs.
set -u
np="${1:?usage: mpi_ranks_run.sh <np> <launcher> [args...]}"
shift
out=$(mktemp)
trap 'rm -f "$out"' EXIT
"$@" 2>&1 | tee "$out"
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]
then
    echo "mpi_ranks_run: FAIL -- the launcher exited $rc"
    exit "$rc"
fi
lines=$(grep -cE '^test_[a-z_]+:? (nproc|np)=[0-9]+' "$out")
if [ "$lines" -ne 1 ]
then
    echo "mpi_ranks_run: FAIL -- $lines rank-0 summary lines, expected exactly 1 (several: the launcher started singletons)"
    exit 1
fi
got=$(sed -n -E 's/^test_[a-z_]+:? (nproc|np)=([0-9]+).*/\2/p' "$out")
if [ "$got" != "$np" ]
then
    echo "mpi_ranks_run: FAIL -- the run says it had $got ranks, registered for $np"
    exit 1
fi
echo "mpi_ranks_run: ok -- $np ranks, as registered"
exit 0
