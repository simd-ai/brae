#!/usr/bin/env bash
# mapped (nearestCell) on pimpleFoam's U against OpenFOAM v2412: pisoFoam/LES/pitzDailyMapped's inlet.
#
# WHAT IT HOLDS. mappedFixedValueFvPatchField::updateCoeffs (.C:114-135) sets the value to mappedPatchFieldBase::mappedField
# (.C:615-805): on the inlet's nearestCell mappedPatch every face samples the cell holding its centre plus the patch's offset
# (mappedPatchBase.C:309-349), and with setAverage the values are scaled to |average| over the patch's area when their mean
# is more than half of it, else shifted by the difference. It runs at the momentum assembly and again at each corrector's
# U.correctBoundaryConditions() -- except the first corrector of a pass with no momentum predictor, which finds the patch
# still updated(). The write (.C:139-144) gives setAverage, average and interpolationScheme with the value.
#
# THE FIXTURE, the tutorial as its Allrun meshes it (blockMesh: the inlet is a mappedPatch, offset (0.0495 0 0)), with each
# change said here:
#   - pisoFoam's case run by pimpleFoam (brae has no pisoFoam): `PISO { nCorrectors 2; }` restated as `PIMPLE {
#     nOuterCorrectors 1; nCorrectors 2; }`, with the Final solver entries pimpleFoam's one outer corrector looks up;
#   - Smagorinsky (cubeRootVol, as the case's delta) for kEqn, which brae does not run; k's and nuTilda's inlets, `mapped`
#     too, fixedValue at their file value (Smagorinsky reads neither; brae ports mapped on U only);
#   - five steps at the tutorial's deltaT 1e-5, written every step, ASCII at writePrecision 17; the function objects
#     removed; every solve tight (tolerance 1e-12, relTol 0).
# From rest the first sample's mean is 0, so step 1 takes the shift and the later steps the scaling.
# ARMS, every entry of U, p and nut at each step written (pimple_entry_compare.py), each on the larger of its own scale and
# its field's internal one:
#   M1  the inlet as shipped (setAverage true, average (10 0 0));
#   M2  setAverage false, both codes restarted from OpenFOAM's write at step 3 (from rest the samples are 0 and nothing would
#       move): the sampled values as they are;
#   M3  brae restarted from OpenFOAM's write at step 3, against OpenFOAM restarted from the same;
#   M4  OpenFOAM restarted from BRAE's write at step 3, against OpenFOAM restarted from its own: the writer's entries.
# BOUND: 2e-8 on every arm, a decade above the worst measured (Arrhenius 6040476): M1 2.07e-09 (p, step 3), M2 1.2e-11,
# M3 5.0e-11, M4 4.3e-10.
# CONTROLS, asserted red on M1: BRAE_CONTROL_MAPPED_ASSEMBLY_ONLY=1 (sampled at the assembly only; 0.30),
# BRAE_CONTROL_MAPPED_SHIFT_ONLY=1 (always shifted, never scaled; 1.4e-02).
# BRAE_MAPPED_REPORT=1 reports the numbers without judging them.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=2e-8
REPORT=${BRAE_MAPPED_REPORT:-}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: OpenFOAM not found at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
source "$OFBASHRC" > /dev/null 2>&1
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on the PATH"; exit 77; }
ST=$FOAM_TUTORIALS/incompressible/pisoFoam/LES/pitzDailyMapped
[ -d "$ST" ] || { echo "SKIP: no pisoFoam/LES/pitzDailyMapped tutorial"; exit 77; }
grep -q 'type *mapped;' "$ST/0/U" && grep -q 'type mappedPatch;' "$ST/system/blockMeshDict" \
    || { echo "FAIL: the tutorial's inlet is no longer a mapped condition on a mappedPatch; the premise moved"; exit 1; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT
fail=0
say()   # <text> <PASS|FAIL|INFO>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}

stage()   # <dir> <noavg|"">
{
    local d=$1
    cp -r "$ST" "$d"
    python3 - "$d" "$2" <<'EOF'
import re, sys
d, arm = sys.argv[1], sys.argv[2]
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
s, n = re.subn(r'"\(U\|k\|B\|nuTilda\)"', '"(U|k|B|nuTilda)(Final)?"', s)
assert n == 1
s, n = re.subn(r'PISO\s*\{[^}]*\}', 'PIMPLE\n{\n    nOuterCorrectors 1;\n    nCorrectors     2;\n    nNonOrthogonalCorrectors 0;\n}', s)
assert n == 1
open(fv, 'w').write(s)
sub(d + '/constant/turbulenceProperties', r'^(\s*LESModel\s+)kEqn;', r'\1Smagorinsky;')
for f in ('k', 'nuTilda'):
    q = d + '/0/' + f
    t = open(q).read()
    m = re.search(r'\n(\s*)inlet\s*\{(.*?)\n\1\}', t, re.S)
    assert m and 'mapped' in m.group(2), f
    val = re.search(r'value\s+([^;]*);', m.group(2)).group(1)
    ind = m.group(1)
    t = t[:m.start()] + '\n%sinlet\n%s{\n%s    type            fixedValue;\n%s    value           %s;\n%s}' % (ind, ind, ind, ind, val, ind) + t[m.end():]
    open(q, 'w').write(t)
if arm == 'noavg':
    sub(d + '/0/U', r'setAverage\s+true;', 'setAverage          false;')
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

# M1 and its controls
for a in M1; do
    stage "$W/$a" ""
    cp -r "$W/$a" "$W/$a-of"
    ( cd "$W/$a-of" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM on $a"; tail -5 "$W/$a-of/log"; exit 1; }
done
judge "M1: LES/pitzDailyMapped's mapped inlet, every entry of U, p, nut at five steps" "$(arm "$W/M1" br "$T5")" hold
judge "MAPPED_ASSEMBLY_ONLY: M1" "$(arm "$W/M1" ao "$T5" BRAE_CONTROL_MAPPED_ASSEMBLY_ONLY=1)" red
judge "MAPPED_SHIFT_ONLY: M1" "$(arm "$W/M1" so "$T5" BRAE_CONTROL_MAPPED_SHIFT_ONLY=1)" red

# M3: brae restarted from OpenFOAM's write at 3e-05, against OpenFOAM restarted from the same write
R=$W/R
rm -rf "$R"
mkdir -p "$R"
cp -r "$W/M1-of/constant" "$W/M1-of/system" "$W/M1-of/3e-05" "$R/"
sed -i 's/^\(startFrom *\)[^;]*;/\1latestTime;/' "$R/system/controlDict"
cp -r "$R" "$R-of"
( cd "$R-of" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM restarted"; tail -5 "$R-of/log"; exit 1; }
judge "M3: brae restarted from OpenFOAM's 3e-05, every entry at 4e-05 and 5e-05" "$(arm "$R" br "$TR")" hold

# M2: setAverage false, from OpenFOAM's 3e-05 write, both codes
N=$W/N
rm -rf "$N"
cp -r "$R" "$N"
python3 - "$N/3e-05/U" <<'EOF'
import re, sys
p = sys.argv[1]
s = open(p).read()
s, n = re.subn(r'(\n\s*inlet\s*\{[^}]*?)setAverage\s+true;\s*average\s+\([^)]*\);', r'\1setAverage          false;', s)
assert n == 1
open(p, 'w').write(s)
EOF
cp -r "$N" "$N-of"
( cd "$N-of" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM on M2"; tail -5 "$N-of/log"; exit 1; }
judge "M2: setAverage false from OpenFOAM's 3e-05, every entry at 4e-05 and 5e-05" "$(arm "$N" br "$TR")" hold

# M4: OpenFOAM restarted from brae's own write at 3e-05 (M1's run), against OpenFOAM restarted from its own
B=$W/B
rm -rf "$B"
mkdir -p "$B"
cp -r "$W/M1-of/constant" "$W/M1-of/system" "$B/"
cp -r "$W/M1-br/3e-05" "$B/"
sed -i 's/^\(startFrom *\)[^;]*;/\1latestTime;/' "$B/system/controlDict"
if ( cd "$B" && pimpleFoam > log 2>&1 ); then
    judge "M4: OpenFOAM restarted from brae's 3e-05 write, every entry at 4e-05 and 5e-05" "$(worst "$R-of" "$B" "$TR")" hold
else
    judge "M4: OpenFOAM restarted from brae's 3e-05 write" "RUN $(grep -a -m1 -A2 'FATAL' "$B/log" | tr '\n' ' ')" hold
fi

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
