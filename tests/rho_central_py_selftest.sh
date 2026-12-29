#!/usr/bin/env bash
# py (tests/rho_central_gate_lib.sh) against python3 -c on the same snippets: the same stdout, stderr and exit status
#   1. in the gate's shell and in $( ), where py answers from the gate's one python
#   2. in ( ) and &, where bash closes the coprocess and py runs python3 -c itself
#   3. each snippet in fresh globals: a name one snippet sets is not seen by the next
#   4. a snippet that imports more than sys, changes sys, reads input or depends on the directory goes to python3 -c
#   5. once the gate's python has gone, py still answers, by python3 -c
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
fail=0
say() { printf '  %-96s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1; return 0; }
fails=0
passes=0
. "$ROOT/tests/rho_central_gate_lib.sh"

SNIPPETS=(
    "print('%.3e' % max(float('1.25e-3'), float('2.5e-14')))"
    "print(10*float('nan'))"
    "import sys; sys.exit(0 if float('nan') <= float('8e-14') else 1)"
    "import sys; sys.exit(0 if float('7.9e-14') <= float('8e-14') else 1)"
    "print('%.3f' % (float('')/float('8e-14')))"
    "print(1/0)"
    "print("
    "import sys; sys.exit(3)"
    "import sys; sys.exit(256)"
    "import sys; sys.exit('stopped')"
    "import sys; print('out'); print('err', file=sys.stderr); sys.exit(2)"
    "print('a\\nb\\n\\n')"
    "print('x' * 200000)"
    "print('\\u00e9 \\u221e')"
    "print(repr(0.1 + 0.2), repr(1e-320), float('inf'))"
    "for i in range(3): print(i)"
    "import sys; sys.path.insert(0, '/nonexistent'); print(sys.path[0])"
    "import sys; print(sys.path[0])"
    "import os; print(os.getcwd())"
    "exit(4)"
)
same()   # same <where> <snippet index> <py stdout> <py status> <python3 stdout> <python3 status>
{
    local w=$1 i=$2
    if [ "$3" = "$5" ] && [ "$4" = "$6" ] && cmp -s "$W/py.err" "$W/c.err"
    then say "$w, snippet $i: stdout, stderr and status $4 as python3 -c" ok
    else say "$w, snippet $i: py gave status $4, python3 -c $6 (stdout or stderr differ)" FAIL; fi
}
for i in "${!SNIPPETS[@]}"
do
    s=${SNIPPETS[$i]}
    c=$(python3 -c "$s" 2> "$W/c.err"); cr=$?
    p=$(py "$s" 2> "$W/py.err"); pr=$?
    same "\$( )" "$i" "$p" "$pr" "$c" "$cr"
    py "$s" > "$W/py.out" 2> "$W/py.err"; pr=$?
    python3 -c "$s" > "$W/c.out" 2> "$W/c.err"; cr=$?
    same "the shell itself" "$i" "$(od -c "$W/py.out")" "$pr" "$(od -c "$W/c.out")" "$cr"
done
s="print('%.3e' % max(float('1.25e-3'), float('2.5e-14')))"
c=$(python3 -c "$s" 2> "$W/c.err")
p=$( (py "$s") 2> "$W/py.err"); same "( )" 0 "$p" 0 "$c" 0
(py "$s" > "$W/bg.out" 2> "$W/py.err") & wait $!
same "&" 0 "$(cat "$W/bg.out")" 0 "$c" 0
py "x = 1" > /dev/null 2>&1
p=$(py "print(x)" 2> /dev/null); pr=$?
if [ -z "$p" ] && [ "$pr" = 1 ]; then say "fresh globals: a name one snippet sets is unknown to the next" ok
else say "fresh globals: the next snippet saw x ($p, status $pr)" FAIL; fi

c=$(cd "$W" && python3 -c "import os; print(os.getcwd())" 2> "$W/c.err"); cr=$?
p=$(cd "$W" && py "import os; print(os.getcwd())" 2> "$W/py.err"); pr=$?
same "another directory" os.getcwd "$p" "$pr" "$c" "$cr"
c=$(python3 -c "print(input())" <<< "from stdin" 2> "$W/c.err"); cr=$?
p=$(py "print(input())" <<< "from stdin" 2> "$W/py.err"); pr=$?
same "input()" stdin "$p" "$pr" "$c" "$cr"
p=$(py "import sys; print(sys.stdin.isatty())" 2> "$W/py.err"); pr=$?
c=$(python3 -c "import sys; print(sys.stdin.isatty())" 2> "$W/c.err"); cr=$?
same "sys.stdin" isatty "$p" "$pr" "$c" "$cr"

t0=$(date +%s%N); for _ in $(seq 100); do python3 -c "import sys; sys.exit(0 if float('7.9e-14') <= float('8e-14') else 1)"; done; t1=$(date +%s%N)
for _ in $(seq 100); do py "import sys; sys.exit(0 if float('7.9e-14') <= float('8e-14') else 1)"; done; t2=$(date +%s%N)
echo "  100 comparisons: python3 -c $(( (t1 - t0) / 1000000 )) ms, py $(( (t2 - t1) / 1000000 )) ms (reported, not a bound)"

kill "$RCPY_PID" 2> /dev/null
wait "$RCPY_PID" 2> /dev/null
c=$(python3 -c "$s" 2> "$W/c.err")
p=$(py "$s" 2> "$W/py.err"); pr=$?
same "after the gate's python has gone" 0 "$p" "$pr" "$c" 0
[ "$fail" = 0 ] && echo "rho_central_py_selftest: passed" || echo "rho_central_py_selftest: FAILED"
exit "$fail"
