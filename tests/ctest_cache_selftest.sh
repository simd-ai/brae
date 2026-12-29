#!/usr/bin/env bash
# tools/ctest_cached.py held to what it promises, on a project of four tests made here: a test that passed
# is left out while its inputs stand, and runs again when one of them changes -- whichever kind of input.
#   alpha   a script that sources a helper            beta    a script whose exit status is a file's content
#   gamma   a script handed a data directory          delta   a script that WRITES into the directory it reads
# Arms, each the summary line's counts: (1) a first run runs all four, and beta's failure is the exit status;
# (2) again: alpha and gamma are held, beta (it failed) and delta (its run changed its own inputs) run;
# (3) beta mended: it runs and passes, (4) and is then held; (5) the helper alpha sources edited: alpha runs;
# (6) a data file touched, same bytes: gamma is still held; (7) its bytes changed: gamma runs; (7a) its bytes changed
# with its size and mtime kept (the stale-pass race): gamma runs; (7b) a file written just before a run is not
# remembered in file-memo.json; (8) --no-cache
# runs all four; (9) another BRAE_TEST_CACHE_SALT holds none; (10) an ENVIRONMENT_MODIFICATION given to alpha (the
# default-path label's form, `NAME=unset:`): alpha runs, the others are held; (11) and is then held; (12) its unset
# list grown by one: alpha runs again; (13) an executable's commit section is not in its fingerprint. No GPU, no solver.
set -u
TOOL="${1:?tools/ctest_cached.py}"
WORK="${2:?work directory}"
rm -rf "$WORK"
mkdir -p "$WORK/proj/tests" "$WORK/proj/data" "$WORK/proj/grown" "$WORK/store"
P="$WORK/proj"
cat > "$P/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.24)
project(cachedSelftest NONE)
enable_testing()
add_test(NAME alpha COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/alpha.sh)
add_test(NAME beta COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/beta.sh)
add_test(NAME gamma COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/gamma.sh ${CMAKE_CURRENT_SOURCE_DIR}/data)
add_test(NAME delta COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/delta.sh ${CMAKE_CURRENT_SOURCE_DIR}/grown)
EOF
printf '#!/usr/bin/env bash\n. "$(dirname "$0")/helper.sh"\nhelped\n' > "$P/tests/alpha.sh"
printf 'helped() { return 0; }\n' > "$P/tests/helper.sh"
printf '#!/usr/bin/env bash\nexit "$(cat "$(dirname "$0")/beta.rc")"\n' > "$P/tests/beta.sh"
echo 1 > "$P/tests/beta.rc"
printf '#!/usr/bin/env bash\n[ -f "$1/values.txt" ]\n' > "$P/tests/gamma.sh"
echo "1 2 3" > "$P/data/values.txt"
printf '#!/usr/bin/env bash\ndate +%%s%%N >> "$1/log.txt"\n' > "$P/tests/delta.sh"
chmod +x "$P"/tests/*.sh
cmake -S "$P" -B "$P/build" > "$WORK/configure.log" 2>&1 || { echo "FAIL: the project did not configure"; exit 1; }

fail=0
# arm <name> <held> <to run> <exit status: 0 | nonzero> [arguments or NAME=value ...]
arm()
{
    local name="$1" held="$2" run="$3" status="$4" log="$WORK/$1.log"
    shift 4
    local envs=()
    while [ $# -gt 0 ] && [[ "$1" == *=* ]] && [[ "$1" != --* ]]; do
        envs+=("$1")
        shift
    done
    env "${envs[@]}" python3 "$TOOL" --test-dir "$P/build" --store "$WORK/store" "$@" > "$log" 2>&1
    local rc=$?
    local got
    got=$(sed -n -E 's/^ctest_cached: [0-9]+ tests selected, ([0-9]+) passed before.*, ([0-9]+) to run.*/\1 \2/p' "$log")
    local ok=1
    [ "$got" = "$held $run" ] || ok=0
    if [ "$status" = 0 ]; then [ $rc -eq 0 ] || ok=0; else [ $rc -ne 0 ] || ok=0; fi
    if [ $ok = 1 ]; then
        echo "ok:   $name ($held held, $run run, exit $rc)"
    else
        echo "FAIL: $name -- expected $held held, $run to run, exit $status; got '$got', exit $rc"
        sed -n '1,12p' "$log"
        fail=1
    fi
}
ran() { grep -qE "Test +#[0-9]+: $2 " "$WORK/$1.log"; }

arm first_run 0 4 nonzero
arm second_run 2 2 nonzero
ran second_run beta && ran second_run delta && ! ran second_run alpha && ! ran second_run gamma \
    || { echo "FAIL: second_run -- the two that ran are not beta and delta"; fail=1; }
grep -q "NOT recorded.*delta" "$WORK/first_run.log" \
    || { echo "FAIL: first_run -- a test that changed its own inputs was not named"; fail=1; }
echo 0 > "$P/tests/beta.rc"
arm beta_mended 2 2 0
arm beta_held 3 1 0
printf 'helped() { true; return 0; }\n' > "$P/tests/helper.sh"
arm helper_edited 2 2 0
ran helper_edited alpha || { echo "FAIL: helper_edited -- alpha did not run"; fail=1; }
touch "$P/data/values.txt"
arm data_touched 3 1 0
echo "1 2 4" > "$P/data/values.txt"
arm data_changed 2 2 0
ran data_changed gamma || { echo "FAIL: data_changed -- gamma did not run"; fail=1; }
# (7a) THE STALE-PASS RACE, reproduced deterministically: values.txt settles (3 s, then a run that remembers its digest),
# is rewritten to the SAME SIZE with other bytes, and has its mtime put back to the nanosecond (os.utime). A stamp of
# size and mtime alone still matches, so gamma was held on a digest of bytes the file no longer has; ctime moves on
# every write and utime, so gamma must run.
sleep 3
arm data_settled 3 1 0
python3 - "$P/data/values.txt" <<'PY' || { echo "FAIL: data_same_stamp -- the rewrite did not keep size and mtime"; fail=1; }
import os, sys
p = sys.argv[1]
st = os.stat(p)
open(p, 'w').write('1 2 5\n')
os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
after = os.stat(p)
sys.exit(0 if (after.st_size, after.st_mtime_ns) == (st.st_size, st.st_mtime_ns) else 1)
PY
arm data_same_stamp 2 2 0
ran data_same_stamp gamma || { echo "FAIL: data_same_stamp -- gamma was held on a stale digest"; fail=1; }
# (7b) a file written just before the run is used and NOT remembered: its digest may be of bytes still being written
echo "fresh" > "$P/data/fresh.txt"
arm data_racy 2 2 0
python3 - "$WORK/store/file-memo.json" "$(cd "$P/data" && pwd -P)/fresh.txt" <<'PY' \
    || { echo "FAIL: data_racy -- a file written within 2 s of being hashed was remembered"; fail=1; }
import json, sys
memo = json.load(open(sys.argv[1]))
sys.exit(1 if sys.argv[2] in memo else 0)
PY
cp "$P/CMakeLists.txt" "$P/CMakeLists.plain"
modify()   # modify <ENVIRONMENT_MODIFICATION value>: alpha gets it, and the project is configured again
{
    cp "$P/CMakeLists.plain" "$P/CMakeLists.txt"
    echo "set_tests_properties(alpha PROPERTIES ENVIRONMENT_MODIFICATION \"$1\")" >> "$P/CMakeLists.txt"
    cmake -S "$P" -B "$P/build" > "$WORK/configure.log" 2>&1 || { echo "FAIL: the project did not configure"; exit 1; }
}
modify "SELFTEST_CASE_SOLVER=unset:"
arm env_modification_added 2 2 0
ran env_modification_added alpha || { echo "FAIL: env_modification_added -- alpha did not run"; fail=1; }
arm env_modification_held 3 1 0
modify "SELFTEST_CASE_SOLVER=unset:;SELFTEST_OTHER_SOLVER=unset:"
arm env_modification_changed 2 2 0
ran env_modification_changed alpha || { echo "FAIL: env_modification_changed -- alpha did not run"; fail=1; }
arm no_cache 0 4 0 --no-cache
arm salted 0 4 0 BRAE_TEST_CACHE_SALT=another
python3 "$TOOL" --test-dir "$P/build" --store "$WORK/store" --list > "$WORK/list.log" 2>&1
[ "$(grep -c '^held ' "$WORK/list.log")" = 3 ] && grep -q '^run  delta$' "$WORK/list.log" \
    && echo "ok:   list (three held, delta to run)" || { echo "FAIL: list"; sed -n '1,8p' "$WORK/list.log"; fail=1; }
# (13) an executable's fingerprint leaves out its .brae_commit section (the commit `brae --version` names) and keeps
# the rest of what it loads
elf() {   # elf <name> <section attribute or nothing> <string>
    printf 'static const char s[64] %s = "%s";\nint main(void) { return s[0] == 0; }\n' "$2" "$3" > "$WORK/$1.c"
    cc -O2 -o "$WORK/$1" "$WORK/$1.c" || { echo "FAIL: cc did not build $1"; exit 1; }
}
elf commit_a '__attribute__((section(".brae_commit"), used))' 0123456789ab
elf commit_b '__attribute__((section(".brae_commit"), used))' ba9876543210
elf rodata_a '__attribute__((used))' 0123456789ab
elf rodata_b '__attribute__((used))' ba9876543210
fp() { python3 -c 'import importlib.util as u, sys; s = u.spec_from_file_location("c", sys.argv[1]); m = u.module_from_spec(s); s.loader.exec_module(m); print(m.loadedBytesHash(sys.argv[2]))' "$TOOL" "$WORK/$1"; }
[ "$(fp commit_a)" = "$(fp commit_b)" ] && [[ "$(fp commit_a)" == loaded:* ]] \
    && echo "ok:   commit_section (two commits, one fingerprint)" || { echo "FAIL: commit_section -- $(fp commit_a) $(fp commit_b)"; fail=1; }
[ "$(fp rodata_a)" != "$(fp rodata_b)" ] && [[ "$(fp rodata_a)" == loaded:* ]] \
    && echo "ok:   rodata (a string changed elsewhere changes the fingerprint)" || { echo "FAIL: rodata -- one fingerprint"; fail=1; }
[ "$fail" -eq 0 ] && echo "PASS: a passed test is held while its inputs stand, and runs when one changes"
exit "$fail"
