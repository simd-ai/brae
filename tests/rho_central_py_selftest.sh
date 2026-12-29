#!/usr/bin/env bash
# py (tests/rho_central_gate_lib.sh) against python3 -c on the same snippets: the same stdout, stderr and exit status
#   1. in the gate's shell and in $( ), where py answers from the gate's one python
#   2. in ( ) and &, where bash closes the coprocess and py runs python3 -c itself
#   3. each snippet in fresh globals: a name one snippet sets is not seen by the next
#   4. a snippet that imports more than sys, changes sys or hands it on, reads input or depends on the directory goes to
#      python3 -c (the server's own check, on escapes and on the shapes the gates send), and an answer holding NUL bytes
#      or backslashes comes back byte for byte
#   5. pyrun against python3 <script> for the field and log readers on small cases written here: absdiff, maxrel, worst,
#      steps compare, an error, relative paths from another directory; any other script goes to python3 itself
#   6. a bare wait returns and jobs lists nothing once a gate's own background runs end (the python is not a job)
#   7. once the gate's python has gone, py and pyrun still answer, by python3; an answer cut short turns it off
#   8. no gate that sources the lib holds a process substitution, where py would run beside the shell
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
    "print('a\\x00b')"
    "import sys; print('e\\x00', file=sys.stderr); sys.stdout.write('x' + chr(0))"
    "print('\\\\0' + chr(0) + '\\\\c\\\\n7 %s %% \\\\x41')"
    "import sys; sys.exit = lambda *a: None"
    "print(__doc__)"
    "print(len(dir()))"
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

py "import sys; sys.exit = lambda *a: None" 2> /dev/null
if le 2 1; then say "a snippet that replaced sys.exit: the next comparison saw it" FAIL
else say "a snippet that replaced sys.exit: the next comparison is still python3's" ok; fi
bad=$(python3 -B - "$ROOT/tests" << 'PYEOF'
import sys
sys.path.insert(0, sys.argv[1])
import rho_central_py as m
escapes = ["import sys; sys.exit = None", "import sys; del sys.exit", "import sys; sys.stdout = None",
           "import sys; s = sys; s.stdin.readline()", "import sys; [sys][0].modules.clear()", "import sys; f = sys.exit",
           "import sys; f = sys.stdout; f.close()", "import sys; sys.stdout.buffer.write(b'x')", "import sys; (s := sys)",
           "import sys; sys.setrecursionlimit(50)", "print.x = 1", "print(__name__)", "print(dir())", "import os",
           "import sys as s", "from sys import exit", "open('x')", "x = lambda: sys.exit"]
gates = ["import sys; sys.exit(0 if float('1e-3') > float('2e-3') else 1)", "print(10*max(float('1'), float('2')))",
         "print('%.3g' % (float('1')/float('3')))", "print('%.3e' % max(1e-6, 10*float('2')))",
         "import sys; sys.exit(0 if abs(float('1')/float('2') - 1) <= 0.02 else 1)", "print(repr(1.5 + 5e-7))",
         "import sys; print('out'); print('err', file=sys.stderr); sys.exit(2)",
         "import sys; sys.stdout.write('x'); sys.stdout.flush()"]
print(" ".join(["run:" + repr(c) for c in escapes if m.plain(c)] + ["refused:" + repr(c) for c in gates if not m.plain(c)]))
PYEOF
)
if [ -z "$bad" ]; then say "the server refuses 18 escapes and serves the 8 shapes the gates send" ok
else say "the server's check: $bad" FAIL; fi

# ---- pyrun ----------------------------------------------------------------------------------------------------------
FIELDS="$ROOT/tests/rho_central_fields.py"
STEPS="$ROOT/tests/rho_central_steps.py"
mkcase()   # mkcase <dir> <last p> <last U_z>
{
    mkdir -p "$1"
    printf 'FoamFile\n{\n    format ascii;\n    object p;\n}\ninternalField nonuniform List<scalar> 3\n(\n1\n2.5\n%s\n)\n;\n' "$2" > "$1/p"
    printf 'FoamFile\n{\n    format ascii;\n    object U;\n}\ninternalField nonuniform List<vector> 2\n(\n(1 0 0)\n(2 0.5 %s)\n)\n;\n' "$3" > "$1/U"
}
mkcase "$W/a/0.1" 3 0.25
mkcase "$W/b/0.1" 3.000000000000001 0.2500000001
printf 'deltaT = 0.001\nMean and max Courant Numbers = 0.1 0.2\nTime = 0.001\n\ndeltaT = 0.002\nMean and max Courant Numbers = 0.1 0.3\nTime = 0.003\n' > "$W/a.log"
printf 'deltaT = 0.001\nMean and max Courant Numbers = 0.1 0.2\nTime = 0.001\n\ndeltaT = 0.0021\nMean and max Courant Numbers = 0.1 0.31\nTime = 0.0031\n' > "$W/b.log"
runs=(
    "$FIELDS|absdiff|$W/a/0.1|$W/b/0.1|p|U"
    "$FIELDS|maxrel|$W/a/0.1|$W/b/0.1|p|U"
    "$FIELDS|worst|$W/a/0.1|$W/b/0.1|p|U"
    "$FIELDS|absdiff|$W/a/0.1|$W/missing|p"
    "$FIELDS|nosuchcommand"
    "$STEPS|compare|$W/a.log|$W/b.log"
    "$STEPS|summary|$W/b.log"
    "$ROOT/tests/rho_central_riemann.py|nosuchcommand"
)
for i in "${!runs[@]}"
do
    IFS='|' read -r -a r <<< "${runs[$i]}"
    c=$(python3 "${r[@]}" 2> "$W/c.err"); cr=$?
    p=$(pyrun "${r[@]}" 2> "$W/py.err"); pr=$?
    same "pyrun $(basename "${r[0]}") ${r[1]}" "$i" "$p" "$pr" "$c" "$cr"
done
c=$(cd "$W" && python3 "$FIELDS" absdiff a/0.1 b/0.1 p U 2> "$W/c.err"); cr=$?
p=$(cd "$W" && pyrun "$FIELDS" absdiff a/0.1 b/0.1 p U 2> "$W/py.err"); pr=$?
same "pyrun with relative paths from another directory" absdiff "$p" "$pr" "$c" "$cr"
c=$(cd "$ROOT/tests" && python3 rho_central_fields.py maxrel "$W/a/0.1" "$W/b/0.1" p 2> "$W/c.err"); cr=$?
p=$(cd "$ROOT/tests" && pyrun rho_central_fields.py maxrel "$W/a/0.1" "$W/b/0.1" p 2> "$W/py.err"); pr=$?
same "pyrun with the script named relatively" maxrel "$p" "$pr" "$c" "$cr"

sleep 0.1 &
wait
if [ -z "$(jobs -rp)" ] && kill -0 "$RCPY_PID" 2> /dev/null
then say "a bare wait returns, no job left, the gate's python still there" ok
else say "after a bare wait: jobs '$(jobs -rp | tr '\n' ' ')', python $(kill -0 "$RCPY_PID" 2> /dev/null && echo alive || echo gone)" FAIL; fi

t0=$(date +%s%N); for _ in $(seq 100); do python3 -c "import sys; sys.exit(0 if float('7.9e-14') <= float('8e-14') else 1)"; done; t1=$(date +%s%N)
for _ in $(seq 100); do py "import sys; sys.exit(0 if float('7.9e-14') <= float('8e-14') else 1)"; done; t2=$(date +%s%N)
echo "  100 comparisons: python3 -c $(( (t1 - t0) / 1000000 )) ms, py $(( (t2 - t1) / 1000000 )) ms (reported, not a bound)"
t0=$(date +%s%N); for _ in $(seq 20); do python3 "$FIELDS" absdiff "$W/a/0.1" "$W/b/0.1" p U > /dev/null; done; t1=$(date +%s%N)
for _ in $(seq 20); do pyrun "$FIELDS" absdiff "$W/a/0.1" "$W/b/0.1" p U > /dev/null; done; t2=$(date +%s%N)
echo "  20 absdiff: python3 $(( (t1 - t0) / 1000000 )) ms, pyrun $(( (t2 - t1) / 1000000 )) ms (reported, not a bound)"

kill "$RCPY_PID" 2> /dev/null
wait "$RCPY_PID" 2> /dev/null
c=$(python3 -c "$s" 2> "$W/c.err")
p=$(py "$s" 2> "$W/py.err"); pr=$?
same "after the gate's python has gone" 0 "$p" "$pr" "$c" 0
c=$(python3 "$FIELDS" maxrel "$W/a/0.1" "$W/b/0.1" p U 2> "$W/c.err"); cr=$?
p=$(pyrun "$FIELDS" maxrel "$W/a/0.1" "$W/b/0.1" p U 2> "$W/py.err"); pr=$?
same "pyrun after the gate's python has gone" maxrel "$p" "$pr" "$c" "$cr"
coproc RCPY { read -r n; read -r -N "$n" _; printf 'rcpy 0 10 0\nabc'; }
p=$(py "print(7)" 2> "$W/py.err"; echo " ${RCPY_OFF:-on}"); pr=$?
if [ "$p" = "7
 1" ] && [ ! -s "$W/py.err" ]; then say "an answer cut short: py answers by python3 -c and turns the python off" ok
else say "an answer cut short: py gave '$p' status $pr" FAIL; fi
wait "${RCPY_PID:-}" 2> /dev/null

subs=$(grep -n '[<>](' $(grep -l 'rho_central_gate_lib.sh' "$ROOT"/tests/*.sh | grep -v _selftest) "$ROOT/tests/rho_central_gate_lib.sh")
if [ -z "$subs" ]; then say "no process substitution in the gates that source the lib" ok
else say "process substitution in a gate: $subs" FAIL; fi
[ "$fail" = 0 ] && echo "rho_central_py_selftest: passed" || echo "rho_central_py_selftest: FAILED"
exit "$fail"
