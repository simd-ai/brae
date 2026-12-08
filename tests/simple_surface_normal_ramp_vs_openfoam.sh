#!/usr/bin/env bash
# surfaceNormalFixedValue's time `ramp` on simpleFoam's default driver, iteration by iteration against OpenFOAM v2412.
#
# WHAT IT HOLDS. surfaceNormalFixedValueFvPatchVectorField sets U_b = (refValue*nf)*ramp(t): at construction with the start
# time and at every updateCoeffs with the iteration's time (.C:63-65, :155-166). Its one stock use is
# incompressible/simpleFoam/simpleCar's airIntake (refValue 1.2, ramp table ((0 0) (10 1))), which brae refused by name. Now
# simpleFoam's driver re-forms the patch at every update of U, and hands the solver the iteration's time, which it never
# advanced before (time-dependent boundaries read the start time throughout). The written U echoes the ramp
# (`ramp table;` + rampCoeffs, as OpenFOAM writes it), so a restart keeps it.
#
# THE CASE. simpleCar as its Allrun builds it (blockMesh, topoSet, createPatch -overwrite; its DarcyForchheimer porosity kept),
# without its function objects and residualControl, every linear solve tight (tolerance 1e-12, relTol 0, maxIter 5000), twelve
# iterations written at full precision: the ramp at 0.1 ... 1 and clamped after 10.
#   S1  the case from 0 to 12
#   R1  brae from its own write at 5 to 10, against OpenFOAM's uninterrupted run: the ramp must come back from the write
#   P1  incompressible/simpleFoam/pitzDaily from 0 to 12 with its inlet a surfaceNormalFixedValue (refValue -10, ramp table
#       ((0 0.5) (10 1))): the ramp on an inflow face, on a case brae otherwise holds to the solver floor
# CHECKS, each entry (the internal field and every patch's written value) of p U k epsilon nut at 1, 2, 5, 10, 12 (S1) and at
# 10 (R1), on its own scale (tests/pimple_entry_compare.py; nut's patch entries on nut's internal scale): rel <= BOUND; the
# written 5/U carries `ramp table;` and the table's two points.
# CONTROLS, each must go red on S1 and on P1:
#   BRAE_CONTROL_NORMAL_RAMP_FROZEN=1   the patch held at ramp(0) (0 on S1, 0.5 on P1)
#   BRAE_CONTROL_SIMPLE_TIME_FROZEN=1   the solver's time held at the start time, so ramp(0) at every iteration
#   and on R1: the restart from a 5/U with the ramp entries deleted (U_b = refValue*nf from iteration 6)
# MEASURED (Arrhenius, one GH200, 2026-12-07, job 6291525): S1 3.3e-11, P1 6.3e-09, R1 2.4e-11; the controls NORMAL_RAMP_FROZEN
# and SIMPLE_TIME_FROZEN 4.7e-02 (S1) and 9.8e-01 (P1), the restart without the written ramp 2.9e-02.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_RAMP_BOUND:-1e-6}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
# OpenFOAM's sweep order: this gate holds OpenFOAM's own trajectory (ctest sets it for every test; a direct run must too)
export BRAE_SIMPLE_CASE_SOLVER=1
TROOT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
CAR="$TROOT/incompressible/simpleFoam/simpleCar"
[ -d "$CAR/system" ] || { echo "SKIP: no simpleFoam/simpleCar tutorial at $CAR"; exit 77; }
command -v simpleFoam > /dev/null 2>&1 || { echo "SKIP: simpleFoam not on PATH"; exit 77; }
W=${BRAE_RAMP_KEEP:-$(mktemp -d)}
[ -n "${BRAE_RAMP_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

# controlDict: <end> iterations written at full precision from <start>, no function objects; fvSolution: every solve tight, no
# residualControl
tighten()   # <case> <start> <end>
{
    python3 - "$1" "$2" "$3" <<'EOF'
import re, sys
c, start, end = sys.argv[1:4]
p = c + '/system/controlDict'
s = open(p).read()
if '\nfunctions' in s:
    i = s.index('\nfunctions')
    j = s.index('{', i)
    d = 0
    for k in range(j, len(s)):
        d += {'{': 1, '}': -1}.get(s[k], 0)
        if d == 0:
            break
    s = s[:i] + s[k + 1:]
for key, v in (('startFrom', 'startTime'), ('startTime', start), ('endTime', end), ('deltaT', '1'), ('writeControl', 'timeStep'),
               ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17')):
    s, n = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', s)
    assert n == 1, key
# simpleCar keeps the last 10 writes (purgeWrite 10): every iteration the comparison reads must stay on disk
s, n = re.subn(r'(?m)^purgeWrite\s[^;]*;', 'purgeWrite      0;', s)
if n == 0:
    s = s.rstrip() + '\npurgeWrite      0;\n'
open(p, 'w').write(s)
f = c + '/system/fvSolution'
t = open(f).read()
i = t.index('solvers')
j = t.index('SIMPLE')
blk = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', t[i:j])
blk = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', blk)
blk = re.sub(r'(\bsolver\s+[^;]+;)', r'\g<1>\n        maxIter         5000;', blk)
rest = re.sub(r'residualControl\s*\{[^}]*\}', '', t[j:], flags=re.S)
open(f, 'w').write(t[:i] + blk + rest)
EOF
}

# ---- simpleCar, as its Allrun builds it
mkdir -p "$W/car"
cp -r "$CAR/0.orig" "$CAR/constant" "$CAR/system" "$W/car/"
cp -r "$W/car/0.orig" "$W/car/0"
grep -q 'type            surfaceNormalFixedValue;' "$W/car/0/U" && grep -q 'ramp            table ((0 0) (10 1));' "$W/car/0/U" \
    || { echo "FAIL: simpleCar's airIntake ramp moved -- the gate's premise moved"; exit 1; }
( cd "$W/car" && blockMesh > log.blockMesh 2>&1 && topoSet > log.topoSet 2>&1 && createPatch -overwrite > log.createPatch 2>&1 ) \
    || { echo "FAIL: meshing simpleCar"; tail -5 "$W/car"/log.*; exit 1; }
grep -q airIntake "$W/car/constant/polyMesh/boundary" || { echo "FAIL: createPatch made no airIntake"; exit 1; }
tighten "$W/car" 0 12

ofrun() { ( cd "$1" && nice -n 10 simpleFoam > log 2>&1 ); }
brrun() { local d=$1; shift; ( cd "$d" && env "$@" "$BIN" -case . > log 2>&1 ); }
FIELDS="p U k epsilon nut"

# the gate's measure over a comparison file: nut's patch entries on the larger of their own scale and nut's internal one
worst()
{
    python3 - "$1" <<'EOF'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
# a missing file, an entry written on one side only, sizes that differ: no rel, and never a pass
worst = float('inf') if len(rows) != len(lines) or not rows else 0.0
for r in rows:
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[1] == 'nut' and r[2] != 'internal':
        sc = max(sc, internal.get((r[0], 'nut'), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    worst = max(worst, rel)
print('%.3e' % worst)
EOF
}
judge()   # <label> <cmp file>
{
    local m
    m=$(worst "$2")
    if [ "$BOUND" = report ]; then
        say "$1: worst entry, rel $m (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$m') <= float('$BOUND') else 1)" \
            && say "$1: every entry of ${FIELDS// /,} within $BOUND (worst $m)" PASS \
            || say "$1: every entry of ${FIELDS// /,} within $BOUND (worst $m)" FAIL
    fi
}

cp -r "$W/car" "$W/of"
cp -r "$W/car" "$W/br"
ofrun "$W/of" || { echo "FAIL: OpenFOAM"; tail -5 "$W/of/log"; exit 1; }
[ -d "$W/of/12" ] || { echo "FAIL: OpenFOAM wrote no iteration 12"; tail -5 "$W/of/log"; exit 1; }
if brrun "$W/br"; then
    # shellcheck disable=SC2086
    python3 "$CMP" "$W/of" "$W/br" 1,2,5,10,12 $FIELDS > "$W/S1.cmp"
    sed 's/^/      /' "$W/S1.cmp"
    judge "S1: iterations 1,2,5,10,12" "$W/S1.cmp"
else
    say "S1: brae runs" FAIL
    grep -v NOTICE "$W/br/log" | tail -3 | sed 's/^/      /'
fi

# the written ramp, and the restart from it
grep -q 'ramp            table;' "$W/br/5/U" && grep -q 'rampCoeffs' "$W/br/5/U" && grep -q '^(10 1)$' "$W/br/5/U" \
    && say "5/U carries the ramp as OpenFOAM writes it (ramp table; rampCoeffs)" PASS \
    || say "5/U carries the ramp as OpenFOAM writes it (ramp table; rampCoeffs)" FAIL
restart()   # <dir> [sed program on 5/U]
{
    mkdir -p "$1"
    cp -r "$W/car/constant" "$W/car/system" "$1/"
    cp -r "$W/br/5" "$1/5"
    [ -n "${2:-}" ] && sed -i "$2" "$1/5/U"
    tighten "$1" 5 10
}
restart "$W/R1"
if brrun "$W/R1"; then
    # shellcheck disable=SC2086
    python3 "$CMP" "$W/of" "$W/R1" 10 $FIELDS > "$W/R1.cmp"
    sed 's/^/      /' "$W/R1.cmp"
    judge "R1: restarted at 5, iteration 10" "$W/R1.cmp"
else
    say "R1: brae restarts" FAIL
    grep -v NOTICE "$W/R1/log" | tail -3 | sed 's/^/      /'
fi

# ---- P1: pitzDaily with a ramped surfaceNormalFixedValue inlet
PITZ="$TROOT/incompressible/simpleFoam/pitzDaily"
mkdir -p "$W/pitz"
cp -r "$PITZ/0" "$PITZ/constant" "$PITZ/system" "$W/pitz/"
rm -rf "$W/pitz/constant/polyMesh"
python3 - "$W/pitz/0/U" <<'EOF'
import re, sys
p = sys.argv[1]
s = open(p).read()
s, n = re.subn(r'inlet\s*\{[^}]*\}', 'inlet\n    {\n        type            surfaceNormalFixedValue;\n        refValue        uniform -10;\n'
               '        ramp            table ((0 0.5) (10 1));\n    }', s, count=1)
assert n == 1
open(p, 'w').write(s)
EOF
( cd "$W/pitz" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh on pitzDaily"; exit 1; }
tighten "$W/pitz" 0 12
cp -r "$W/pitz" "$W/pof"
cp -r "$W/pitz" "$W/pbr"
ofrun "$W/pof" || { echo "FAIL: OpenFOAM on P1"; tail -5 "$W/pof/log"; exit 1; }
if brrun "$W/pbr"; then
    # shellcheck disable=SC2086
    python3 "$CMP" "$W/pof" "$W/pbr" 1,2,5,10,12 $FIELDS > "$W/P1.cmp"
    sed 's/^/      /' "$W/P1.cmp"
    judge "P1: pitzDaily, iterations 1,2,5,10,12" "$W/P1.cmp"
else
    say "P1: brae runs" FAIL
    grep -v NOTICE "$W/pbr/log" | tail -3 | sed 's/^/      /'
fi

CB=$BOUND
[ "$CB" = report ] && CB=1e-6
controlRed()   # <label> <case dir> <times>
{
    # shellcheck disable=SC2086
    python3 "$CMP" "$W/of" "$2" "$3" $FIELDS > "$2.cmp"
    local r
    r=$(worst "$2.cmp")
    python3 -c "import sys; sys.exit(0 if '$r' and float('$r') > float('$CB') else 1)" \
        && say "control $1 goes red (rel $r)" PASS \
        || say "control $1 goes red (rel ${r:-none})" FAIL
}
controlRedP()   # <label> <case dir>: against P1's reference
{
    # shellcheck disable=SC2086
    python3 "$CMP" "$W/pof" "$2" 1,2,5,10,12 $FIELDS > "$2.cmp"
    local r
    r=$(worst "$2.cmp")
    python3 -c "import sys; sys.exit(0 if '$r' and float('$r') > float('$CB') else 1)" \
        && say "control $1 goes red (rel $r)" PASS \
        || say "control $1 goes red (rel ${r:-none})" FAIL
}
for c in NORMAL_RAMP_FROZEN SIMPLE_TIME_FROZEN; do
    cp -r "$W/car" "$W/c-$c"
    if brrun "$W/c-$c" "BRAE_CONTROL_$c=1"; then
        controlRed "$c on S1" "$W/c-$c" 1,2,5,10,12
    else
        say "control $c on S1: brae ran" FAIL
    fi
    cp -r "$W/pitz" "$W/cp-$c"
    if brrun "$W/cp-$c" "BRAE_CONTROL_$c=1"; then
        controlRedP "$c on P1" "$W/cp-$c"
    else
        say "control $c on P1: brae ran" FAIL
    fi
done
restart "$W/c-unramped" '/^ *ramp /d; /^ *rampCoeffs/,/^ *}/d'
grep -q ramp "$W/c-unramped/5/U" && { say "control staging: the ramp deleted from 5/U" FAIL; }
if brrun "$W/c-unramped"; then
    controlRed "restart without the written ramp" "$W/c-unramped" 10
else
    say "control restart without the written ramp: brae ran" FAIL
fi

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
