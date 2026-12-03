#!/usr/bin/env bash
# realizableKE's nut in brae's device driver against OpenFOAM v2412: validation/pitzDailyRKE (simpleFoam pitzDaily, realizableKE).
#
# WHAT IT HOLDS. realizableKE's nut is rCmu*k^2/epsilon, rCmu = 1/(A0 + As*Us*k/epsilon) evaluated inside
# correctNut(gradU, S2, magS): at the constructor from grad(U) and the bounded k and epsilon (realizableKE.C:92-98), and at the
# end of correct() with the k and epsilon just solved and the correct's own grad(U) (:331, 83, 71). brae's device driver took
# kEpsilon's constant Cmu at construction, at the end of each correct an rCmu computed before the two solves, with the old
# k and epsilon, and on a 'calculated' patch (pitzDailyRKE's inlet and outlet) the cell's nut, its rCmu on a face unported. The two errors differ, so a restart -- which constructs the model again -- did not continue the run either:
# on validation/pipeCyclicAMI, brae restarted after five iterations against its continuous run, one iteration on, k 8.3e-02 and
# p 3.6e-01, with kEpsilon and laminar bit-identical (Arrhenius 6098402).
# THE FIXTURE: validation/pitzDailyRKE from its 0/, every solve tight (tolerance 1e-12, relTol 0), residualControl removed,
# written at each iteration, ASCII at writePrecision 17.
# ARMS, every entry of U, p, k, epsilon and nut, each on the larger of its own and its field's internal scale:
#   K1  three iterations against OpenFOAM's;
#   K2  brae restarted after two iterations against its continuous run, the third iteration.
# CONTROLS, asserted red: BRAE_CONTROL_REALIZABLE_CTOR_CONSTANT_CMU=1 on K1 and K2 (Cmu*k^2/eps at construction);
# BRAE_CONTROL_REALIZABLE_STALE_RCMU=1 on K1 (the production's rCmu in correctNut); BRAE_CONTROL_REALIZABLE_CALC_NUT_CELL=1 on K1
# (the calculated patches at the cell's nut).
# BOUNDS, a decade above the worst measured (Arrhenius 6100330): K1 4e-9 (4.0e-10, nut), K2 1e-14 (0: the restart is
# bit-identical). Controls: K1 0.93 (Cmu at construction), 1.5 (the production's rCmu), 0.52 (the calculated patches); K2 1.5.
# BRAE_RKE_REPORT=1 reports every number without judging it.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
SRC="$ROOT/validation/pitzDailyRKE"
REPORT=${BRAE_RKE_REPORT:-}
B_K1=4e-9
B_K2=1e-14
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: OpenFOAM not found at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
source "$OFBASHRC" > /dev/null 2>&1
set -u
command -v simpleFoam > /dev/null 2>&1 || { echo "SKIP: simpleFoam not on the PATH"; exit 77; }
grep -qE "^\s*RASModel\s+realizableKE;" "$SRC/constant/turbulenceProperties" || { echo "FAIL: $SRC is no longer realizableKE"; exit 1; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT
FIELDS="U p k epsilon nut"
fail=0
say()   # <text> <PASS|FAIL|INFO>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}

stage()   # <dir> <endTime>
{
    rm -rf "$1"
    mkdir -p "$1"
    cp -r "$SRC/0" "$SRC/constant" "$SRC/system" "$1/"
    python3 - "$1" "$2" <<'EOF'
import re, sys
d, end = sys.argv[1], sys.argv[2]

def block_end(s, i):
    op = s[i]
    cl = '}' if op == '{' else ')'
    depth = 0
    k = i
    while True:
        depth += {op: 1, cl: -1}.get(s[k], 0)
        k += 1
        if depth == 0:
            return k

p = d + '/system/controlDict'
c = open(p).read()
i = c.find('\nfunctions')
if i >= 0:
    c = c[:i] + '\n' + c[block_end(c, c.index('{', i)):]
for key, v in (('endTime', end), ('writeControl', 'timeStep'), ('writeInterval', '1'), ('writeFormat', 'ascii'),
               ('writePrecision', '17')):
    c, n = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', c)
    assert n == 1, key
open(p, 'w').write(c)
p = d + '/system/fvSolution'
s = open(p).read()
s = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', s)
s = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', s)
i = s.find('residualControl')
if i >= 0:
    s = s[:i] + s[block_end(s, s.index('{', i)):]
open(p, 'w').write(s)
EOF
    [ $? = 0 ] || { echo "FAIL: staging $1"; exit 1; }
}

brae()   # <case> [env...]
{
    local c=$1
    shift
    ( cd "$c" && env "$@" timeout 1200 "$BIN" -case . > log 2>&1 ) || { echo "FAIL: brae on $c: $(grep -v NOTICE "$c/log" | tail -1)"; exit 1; }
}

worst()   # <cmp file>: "<rel> <time> <field> <entry>", each entry on the larger of its own and its field's internal scale
{
    python3 - "$1" <<'EOF'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
worst = (float('inf'), '-', '-', '-') if len(rows) != len(lines) or not rows else (0.0, '-', '-', '-')
for r in rows:
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[2] != 'internal':
        sc = max(sc, internal.get((r[0], r[1]), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    if rel > worst[0]:
        worst = (rel, r[0], r[1], r[2])
print('%.3e %s %s %s' % worst)
EOF
}

judge()   # <label> <"rel time field entry"> <bound> <hold|red>
{
    local label=$1 b=$3 want=$4
    set -- $2
    local rel=$1 where="$3 $4 at $2"
    if [ -n "$REPORT" ]; then
        say "$label: worst rel $rel ($where)" INFO
    elif [ "$want" = hold ]; then
        python3 -c "import sys; sys.exit(0 if float('$rel') <= float('$b') else 1)" \
            && say "$label within $b (worst $rel, $where)" PASS || say "$label within $b (worst $rel, $where)" FAIL
    else
        python3 -c "import sys; sys.exit(0 if float('$rel') > float('$b') else 1)" \
            && say "control $label goes red (worst $rel, $where)" PASS || say "control $label goes red (worst $rel, $where)" FAIL
    fi
}

stage "$W/of" 3
( cd "$W/of" && simpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM"; tail -5 "$W/of/log"; exit 1; }

# K1: three iterations against OpenFOAM's, and both controls
for v in br ctor stale calc; do
    stage "$W/$v" 3
    case $v in
        br)    brae "$W/$v" ;;
        ctor)  brae "$W/$v" BRAE_CONTROL_REALIZABLE_CTOR_CONSTANT_CMU=1 ;;
        stale) brae "$W/$v" BRAE_CONTROL_REALIZABLE_STALE_RCMU=1 ;;
        calc)  brae "$W/$v" BRAE_CONTROL_REALIZABLE_CALC_NUT_CELL=1 ;;
    esac
    python3 "$CMP" "$W/of" "$W/$v" 1,2,3 $FIELDS > "$W/K1-$v.cmp"
done
judge "K1: three iterations against OpenFOAM's" "$(worst "$W/K1-br.cmp")" "$B_K1" hold
judge "REALIZABLE_CTOR_CONSTANT_CMU: K1" "$(worst "$W/K1-ctor.cmp")" "$B_K1" red
judge "REALIZABLE_STALE_RCMU: K1" "$(worst "$W/K1-stale.cmp")" "$B_K1" red
judge "REALIZABLE_CALC_NUT_CELL: K1" "$(worst "$W/K1-calc.cmp")" "$B_K1" red

# K2: restarted after two iterations against the continuous run, and the construction control
for v in br ctor; do
    stage "$W/$v-2" 2
    case $v in
        br)   brae "$W/$v-2" ;;
        ctor) brae "$W/$v-2" BRAE_CONTROL_REALIZABLE_CTOR_CONSTANT_CMU=1 ;;
    esac
    rm -rf "$W/$v-r"
    mkdir -p "$W/$v-r"
    cp -r "$W/$v-2/constant" "$W/$v-2/system" "$W/$v-2/2" "$W/$v-r/"
    rm -rf "$W/$v-r/2/uniform"
    sed -i 's/^\(endTime *\)[^;]*;/\1 3;/; s/^\(startFrom *\)[^;]*;/\1latestTime;/' "$W/$v-r/system/controlDict"
    case $v in
        br)   brae "$W/$v-r" ;;
        ctor) brae "$W/$v-r" BRAE_CONTROL_REALIZABLE_CTOR_CONSTANT_CMU=1 ;;
    esac
    python3 "$CMP" "$W/$v" "$W/$v-r" 3 $FIELDS > "$W/K2-$v.cmp"
done
judge "K2: brae restarted after two iterations against its continuous run" "$(worst "$W/K2-br.cmp")" "$B_K2" hold
judge "REALIZABLE_CTOR_CONSTANT_CMU: K2" "$(worst "$W/K2-ctor.cmp")" "$B_K2" red

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
