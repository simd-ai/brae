#!/usr/bin/env bash
# turbulentInlet on pimpleFoam's U against OpenFOAM v2412: pisoFoam/LES/pitzDaily's inlet.
#
# WHAT IT HOLDS. turbulentInletFvPatchField.C:116-152: once a time index, every face draws randomise01 from the patch's own
# Random(0), in face order, and the value becomes
#     (1 - alpha)*value + alpha*(referenceField + rmsCorr*cmptMultiply(random - 0.5, fluctuationScale)*|referenceField|)
# with rmsCorr = sqrt(12*(2*alpha - alpha^2))/alpha, from the value the patch holds. The dictionary constructor (:49-67)
# seeds the Random at 0, reads fluctuationScale, referenceField and alpha (default 0.1), and keeps the file's value; write
# (:156-163) writes the three back with the value, and a restart reseeds at 0.
#
# THE FIXTURE, the tutorial as its Allrun meshes it (blockMesh), with each change said here:
#   - pisoFoam's case run by pimpleFoam (brae has no pisoFoam): `PISO { nCorrectors 2; }` restated as `PIMPLE {
#     nOuterCorrectors 1; nCorrectors 2; }`, with the Final solver entries pimpleFoam's one outer corrector looks up;
#   - Smagorinsky (cubeRootVol, as the case's delta) for dynamicKEqn, which brae does not run;
#   - five steps at the tutorial's deltaT 1e-5, written every step, ASCII at writePrecision 17; the function objects
#     removed; every solve tight (tolerance 1e-12, relTol 0).
# ARMS, every entry of U, p and nut at each step written (pimple_entry_compare.py), each on the larger of its own scale and
# its field's internal one:
#   T1  the inlet as shipped (alpha 0.1, uniform referenceField);
#   T2  alpha 0.3;
#   T3  brae restarted from OpenFOAM's write at step 3, against OpenFOAM restarted from the same (both reseed at 0);
#   T4  OpenFOAM restarted from BRAE's write at step 3, against OpenFOAM restarted from its own: the writer's entries.
# BOUND: 4e-8 on every arm, a decade above the worst measured (Arrhenius 6036402): T1 3.96e-09 (p, step 3; the inlet's own
# values 5.2e-16), T2 3.0e-09, T3 1.6e-11, T4 4.6e-10.
# CONTROLS, asserted red on T1: BRAE_CONTROL_TURBINLET_CMPT_MAJOR=1 (the draws component by component; 2.3),
# BRAE_CONTROL_TURBINLET_FROM_REFERENCE=1 (blended from referenceField, not the held value; 1.3).
# BRAE_TURBINLET_REPORT=1 reports the numbers without judging them.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=4e-8
REPORT=${BRAE_TURBINLET_REPORT:-}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: OpenFOAM not found at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
source "$OFBASHRC" > /dev/null 2>&1
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on the PATH"; exit 77; }
ST=$FOAM_TUTORIALS/incompressible/pisoFoam/LES/pitzDaily
[ -d "$ST" ] || { echo "SKIP: no pisoFoam/LES/pitzDaily tutorial"; exit 77; }
grep -q 'type *turbulentInlet;' "$ST/0/U" || { echo "FAIL: the tutorial's inlet is no longer turbulentInlet; the premise moved"; exit 1; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT
fail=0
say()   # <text> <PASS|FAIL|INFO>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}

stage()   # <dir> <alpha|"">
{
    local d=$1
    cp -r "$ST" "$d"
    python3 - "$d" "$2" <<'EOF'
import re, sys
d, alpha = sys.argv[1], sys.argv[2]
def sub(path, pat, rep, count=1):
    s = open(path).read()
    s2, n = re.subn(pat, rep, s, flags=re.M)
    assert n == count, (path, pat, n)
    open(path, 'w').write(s2)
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
c, n = re.subn(r'(?m)^application\s[^;]*;', 'application     pimpleFoam;', c)
assert n == 1
for key, v in (('endTime', '5e-05'), ('writeInterval', '1'), ('writePrecision', '17')):
    c, n = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', c)
    assert n == 1, key
open(p, 'w').write(c)
fv = d + '/system/fvSolution'
s = open(fv).read()
s = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', s)
s = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', s)
s, n = re.subn(r'"\(U\|k\|B\|nuTilda\|s\)"', '"(U|k|B|nuTilda|s)(Final)?"', s)
assert n == 1
s, n = re.subn(r'PISO\s*\{[^}]*\}', 'PIMPLE\n{\n    nOuterCorrectors 1;\n    nCorrectors     2;\n    nNonOrthogonalCorrectors 0;\n}', s)
assert n == 1
open(fv, 'w').write(s)
sub(d + '/constant/turbulenceProperties', r'^(\s*LESModel\s+)dynamicKEqn;', r'\1Smagorinsky;')
if alpha:
    sub(d + '/0/U', r'(fluctuationScale\s+\([^)]*\);)', r'\1\n        alpha           %s;' % alpha)
EOF
    [ $? = 0 ] || { echo "FAIL: staging $d"; exit 1; }
    ( cd "$d" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh $d"; exit 1; }
}

worst()   # <oracle> <other> <times>: the worst entry, "<rel> <time> <field> <entry>"
{
    python3 "$CMP" "$1" "$2" "$3" U p nut > "$2.cmp"
    python3 - "$2.cmp" <<'EOF'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
# a missing file, an entry written on one side only, sizes that differ: no rel, and never a pass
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

judge()   # <label> <"rel time field entry" | "RUN ..."> <hold|red>
{
    local label=$1 want=$3
    set -- $2
    if [ "$1" = RUN ]; then
        say "$label: runs" FAIL
        return
    fi
    local rel=$1 where="$3 $4 at $2"
    if [ -n "$REPORT" ]; then
        say "$label: worst rel $rel ($where) (report only)" INFO
    elif [ "$want" = hold ]; then
        python3 -c "import sys; sys.exit(0 if float('$rel') <= float('$BOUND') else 1)" \
            && say "$label within $BOUND (worst $rel, $where)" PASS || say "$label within $BOUND (worst $rel, $where)" FAIL
    else
        python3 -c "import sys; sys.exit(0 if float('$rel') > float('$BOUND') else 1)" \
            && say "control $label goes red (worst $rel, $where)" PASS || say "control $label goes red (worst $rel, $where)" FAIL
    fi
}

T5="1e-05,2e-05,3e-05,4e-05,5e-05"
TR="4e-05,5e-05"
arm()   # <staged> <tag> <times> [env...]: brae's worst entry against <staged>-of
{
    local c=$1 tag=$2 times=$3
    shift 3
    rm -rf "$c-$tag"
    cp -r "$c" "$c-$tag"
    ( cd "$c-$tag" && env "$@" timeout 1200 "$BIN" -case . > log 2>&1 ) || { echo "RUN $(grep -v NOTICE "$c-$tag/log" | tail -1)"; return; }
    worst "$c-of" "$c-$tag" "$times"
}

# T1 and its controls, T2
for a in T1 T2; do
    stage "$W/$a" "$([ $a = T2 ] && echo 0.3)"
    cp -r "$W/$a" "$W/$a-of"
    ( cd "$W/$a-of" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM on $a"; tail -5 "$W/$a-of/log"; exit 1; }
done
judge "T1: LES/pitzDaily's turbulentInlet, every entry of U, p, nut at five steps" "$(arm "$W/T1" br "$T5")" hold
judge "TURBINLET_CMPT_MAJOR: T1" "$(arm "$W/T1" cm "$T5" BRAE_CONTROL_TURBINLET_CMPT_MAJOR=1)" red
judge "TURBINLET_FROM_REFERENCE: T1" "$(arm "$W/T1" fr "$T5" BRAE_CONTROL_TURBINLET_FROM_REFERENCE=1)" red
judge "T2: alpha 0.3, every entry at five steps" "$(arm "$W/T2" br "$T5")" hold

# T3: brae restarted from OpenFOAM's write at 3e-05, against OpenFOAM restarted from the same write
R=$W/R
rm -rf "$R"
mkdir -p "$R"
cp -r "$W/T1-of/constant" "$W/T1-of/system" "$W/T1-of/3e-05" "$R/"
sed -i 's/^\(startFrom *\)[^;]*;/\1latestTime;/' "$R/system/controlDict"
cp -r "$R" "$R-of"
( cd "$R-of" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM restarted"; tail -5 "$R-of/log"; exit 1; }
judge "T3: brae restarted from OpenFOAM's 3e-05, every entry at 4e-05 and 5e-05" "$(arm "$R" br "$TR")" hold

# T4: OpenFOAM restarted from brae's own write at 3e-05 (T1's run), against OpenFOAM restarted from its own
B=$W/B
rm -rf "$B"
mkdir -p "$B"
cp -r "$W/T1-of/constant" "$W/T1-of/system" "$B/"
cp -r "$W/T1-br/3e-05" "$B/"
sed -i 's/^\(startFrom *\)[^;]*;/\1latestTime;/' "$B/system/controlDict"
if ( cd "$B" && pimpleFoam > log 2>&1 ); then
    judge "T4: OpenFOAM restarted from brae's 3e-05 write, every entry at 4e-05 and 5e-05" "$(worst "$R-of" "$B" "$TR")" hold
else
    judge "T4: OpenFOAM restarted from brae's 3e-05 write" "RUN $(grep -a -m1 -A2 'FATAL' "$B/log" | tr '\n' ' ')" hold
fi

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
