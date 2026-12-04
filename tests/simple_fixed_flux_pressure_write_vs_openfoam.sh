#!/usr/bin/env bash
# fixedFluxPressure's gradient in simpleFoam's writes, against OpenFOAM v2412.
#
# WHAT IT HOLDS. fixedGradientFvPatchField::write writes the gradient before the value, and fixedFluxPressure's dictionary
# constructor takes the file's gradient only beside its value (fixedFluxPressureFvPatchScalarField.C); without one it starts
# from the face cells' value and a zero gradient. The transient driver writes it (#126); the steady writer did not, so a
# restart from brae's steady write began from a zero gradient where a continued run, or a restart from OpenFOAM's own write,
# keeps the one constrainPressure set.
#
# THE FIXTURE: incompressible/simpleFoam/pitzDaily, with p fixedFluxPressure on the outlet (where U is zeroGradient, so the
# gradient moves) and fixedValue 0 at the inlet, which takes the reference; every solve tight (tolerance 1e-12, relTol 0);
# five iterations written at the fifth, ASCII at writePrecision 17.
# ARMS:
#   W1  brae's written outlet gradient against OpenFOAM's, on its own scale, within GBOUND: present at all, and the same
#       gradient. The gradient is a difference of two fluxes far larger than it, so it carries their round-off: OpenFOAM against
#       itself differs there by ~1e-2 (tests/pimple_fixed_flux_pressure_vs_openfoam.sh).
#   R1  OpenFOAM restarted from brae's write against OpenFOAM restarted from its own, one iteration on: every entry of U, p, k,
#       epsilon and nut within BOUND on the larger of its own and its field's scale; and the outlet gradient that restart writes,
#       on its own scale, within GBOUND (a missing gradient is ~1e-6 against p's ~48, so on p's scale it would read as small).
# MEASURED (Arrhenius 6048330): W1 1.3e-04; R1 1.9e-11 (nut), its gradient 7.8e-05. BOUND 2e-10, a decade above R1; GBOUND
# 1e-1 holds the gradient to OpenFOAM's own round-off on it (1.5e-02 against itself, above).
# CONTROL, asserted red on all three: BRAE_CONTROL_STEADY_FFP_NO_GRADIENT=1 (no gradient written, as before): W1 missing, R1
# 3.0e-09 (nut), its gradient 0.98.
# BRAE_FFPW_REPORT=1 reports the numbers without judging them.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=2e-10
GBOUND=1e-1
REPORT=${BRAE_FFPW_REPORT:-}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: OpenFOAM not found at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
source "$OFBASHRC" > /dev/null 2>&1
set -u
command -v simpleFoam > /dev/null 2>&1 || { echo "SKIP: simpleFoam not on the PATH"; exit 77; }
ST=$FOAM_TUTORIALS/incompressible/simpleFoam/pitzDaily
[ -d "$ST" ] || { echo "SKIP: no simpleFoam/pitzDaily tutorial"; exit 77; }
export BRAE_SIMPLE_CASE_SOLVER=${BRAE_SIMPLE_CASE_SOLVER:-1}
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT
fail=0
say()   # <text> <PASS|FAIL|INFO>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}

C=$W/case
cp -r "$ST" "$C"
[ -d "$C/0.orig" ] && { rm -rf "$C/0"; cp -r "$C/0.orig" "$C/0"; }
python3 - "$C" <<'EOF'
import re, sys
d = sys.argv[1]
p = d + '/system/controlDict'
c = open(p).read()
i = c.find('\nfunctions')
if i >= 0:
    j = c.index('{', i)
    depth = 0
    k = j
    while True:
        depth += {'{': 1, '}': -1}.get(c[k], 0)
        k += 1
        if depth == 0:
            break
    c = c[:i] + '\n' + c[k:]
for key, v in (('endTime', '5'), ('writeInterval', '5'), ('writeFormat', 'ascii'), ('writePrecision', '17')):
    c, n = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', c)
    assert n == 1, key
open(p, 'w').write(c)
p = d + '/system/fvSolution'
s = open(p).read()
s = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', s)
s = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', s)
s = re.sub(r'residualControl\s*\{[^{}]*\}', 'residualControl\n    {\n    }', s)
open(p, 'w').write(s)
p = d + '/0/p'
s = open(p).read()
def patch(name, lines):
    global s
    m = re.search(r'\n([ \t]*)%s\s*\{[^}]*\}' % name, s)
    assert m, name
    ind = m.group(1)
    inner = ''.join('%s    %s\n' % (ind, l) for l in lines)
    s = s[:m.start()] + '\n%s%s\n%s{\n%s%s}' % (ind, name, ind, inner, ind) + s[m.end():]
patch('inlet', ['type            fixedValue;', 'value           uniform 0;'])
patch('outlet', ['type            fixedFluxPressure;', 'value           uniform 0;'])
open(p, 'w').write(s)
EOF
[ $? = 0 ] || { echo "FAIL: staging"; exit 1; }
( cd "$C" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }
cp -r "$C" "$C-of"
( cd "$C-of" && simpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM"; tail -5 "$C-of/log"; exit 1; }
# OpenFOAM restarted from its own write: the reference R1 is judged against
restart()   # <src time dir's case> <dest>
{
    rm -rf "$2"
    mkdir -p "$2"
    cp -r "$C/constant" "$C/system" "$2/"
    cp -r "$1/5" "$2/"
    sed -i 's/^\(startFrom *\)[^;]*;/\1latestTime;/; s/^\(endTime *\)[^;]*;/\16;/; s/^\(writeInterval *\)[^;]*;/\11;/' "$2/system/controlDict"
    ( cd "$2" && simpleFoam > log 2>&1 )
}
restart "$C-of" "$W/R-of" || { echo "FAIL: OpenFOAM restarted from its own write"; tail -5 "$W/R-of/log"; exit 1; }

worst()   # <oracle> <other> <time> <fields...>: "<rel> <field> <entry>", each entry on the larger of its own and its field's scale
{
    local a=$1 b=$2 t=$3
    shift 3
    python3 "$CMP" "$a" "$b" "$t" "$@" > "$b.cmp"
    python3 - "$b.cmp" <<'EOF'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
worst = (float('inf'), '-', '-') if len(rows) != len(lines) or not rows else (0.0, '-', '-')
for r in rows:
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[2] != 'internal':
        sc = max(sc, internal.get((r[0], r[1]), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    if rel > worst[0]:
        worst = (rel, r[1], r[2])
print('%.3e %s %s' % worst)
EOF
}

gradient()   # <oracle case> <other case> <time>: the outlet gradient's rel on its own scale, inf when the other wrote none
{
    python3 "$CMP" "$1" "$2" "$3" p | awk '$3 == "outlet.gradient" { found = 1; print (/only/ || $10 == "") ? "inf" : $10 }
                                         END { if (!found) print "inf" }'
}

judge()   # <label> <value> <bound> <hold|red> [where]
{
    local label=$1 v=$2 bound=$3 want=$4 where=${5:-}
    if [ "$v" = RUN ]; then
        say "$label: runs" FAIL
        return
    fi
    if [ -n "$REPORT" ]; then
        say "$label: rel $v $where (report only)" INFO
    elif [ "$want" = hold ]; then
        python3 -c "import sys; sys.exit(0 if float('$v') <= float('$bound') else 1)" \
            && say "$label within $bound (rel $v $where)" PASS || say "$label within $bound (rel $v $where)" FAIL
    else
        python3 -c "import sys; sys.exit(0 if float('$v') > float('$bound') else 1)" \
            && say "control $label goes red (rel $v $where)" PASS || say "control $label goes red (rel $v $where)" FAIL
    fi
}

arm()   # <tag> [env...]: brae's five iterations, then W1 and R1 for that write
{
    local tag=$1
    shift
    local b=$C-$tag
    rm -rf "$b"
    cp -r "$C" "$b"
    if ! ( cd "$b" && env "$@" timeout 1200 "$BIN" -case . > log 2>&1 ); then
        echo "RUN RUN"
        return
    fi
    local g
    g=$(gradient "$C-of" "$b" 5)
    if ! restart "$b" "$W/R-$tag"; then
        echo "$g RUN RUN"
        return
    fi
    local rg
    rg=$(gradient "$W/R-of" "$W/R-$tag" 6)
    set -- $(worst "$W/R-of" "$W/R-$tag" 6 U p k epsilon nut)
    echo "$g $1 $2:$3 $rg"
}

set -- $(arm br)
judge "W1: brae's written outlet gradient against OpenFOAM's" "$1" $GBOUND hold
judge "R1: OpenFOAM restarted from brae's write, every entry one iteration on" "$2" $BOUND hold "${3:-}"
judge "R1: the outlet gradient that restart writes, on its own scale" "${4:-RUN}" $GBOUND hold
set -- $(arm nog BRAE_CONTROL_STEADY_FFP_NO_GRADIENT=1)
judge "STEADY_FFP_NO_GRADIENT: W1" "$1" $GBOUND red
judge "STEADY_FFP_NO_GRADIENT: R1" "$2" $BOUND red "${3:-}"
judge "STEADY_FFP_NO_GRADIENT: R1's outlet gradient" "${4:-RUN}" $GBOUND red

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
