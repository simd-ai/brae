#!/usr/bin/env bash
# A misspelled PIMPLE keyword (`nCOrrectors`) on pimpleFoam against OpenFOAM v2412: ignored with a warning, never an alias.
#
# WHAT IT HOLDS. pimpleControl reads `getOrDefault("nCorrectors", 1)` (pimpleControl.C:49); dictionary lookups are exact, so a
# key spelled with another case is one OpenFOAM never reads, and the correctly spelled one -- present, or its default -- is what
# runs. surfaceMountedCube's own PIMPLE dictionary carries `nCOrrectors 1;`. brae refused it as an entry it never read
# (dict_audit.cuh's consume-or-refuse rule); it now warns, naming the spelling, and runs what OpenFOAM runs.
#
# THE FIXTURE: pimpleFoam/RAS/pitzDaily (PIMPLE `nCorrectors 2;`), three steps at its deltaT 1e-4 with adjustTimeStep off (on, its
# steps grow and the written times are not the ones compared), every solve tight
# (tolerance 1e-12, relTol 0), written at each step, ASCII at writePrecision 17. ARMS, every entry of p, U, k, epsilon and nut at
# each step on the larger of its own and its field's scale:
#   T1  `nCorrectors` removed, `nCOrrectors 3;` added: OpenFOAM runs its default, 1 corrector; brae must too, and warn;
#   T2  `nCorrectors 2;` kept and `nCOrrectors 3;` added: both run 2.
# A value other than the default and other than the written one, so reading the misspelling would run a different number of
# correctors in both arms. CONTROL, asserted red on both: BRAE_CONTROL_NCORRECTORS_ALIAS=1 (`nCOrrectors` read as nCorrectors).
# BOUND 2e-9, a decade above the worst measured (Arrhenius 6093288): T1 9.4e-12, T2 1.8e-10 (p); the control 1.1 on both.
# BRAE_NCORR_REPORT=1 reports the numbers without judging them.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=2e-9
REPORT=${BRAE_NCORR_REPORT:-}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: OpenFOAM not found at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
source "$OFBASHRC" > /dev/null 2>&1
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on the PATH"; exit 77; }
ST=$FOAM_TUTORIALS/incompressible/pimpleFoam/RAS/pitzDaily
[ -d "$ST" ] || { echo "SKIP: no pimpleFoam/RAS/pitzDaily tutorial"; exit 77; }
grep -q '^ *nCorrectors *2;' "$ST/system/fvSolution" || { echo "FAIL: the tutorial no longer says nCorrectors 2; the premise moved"; exit 1; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT
T="0.0001,0.0002,0.0003"
fail=0
say()   # <text> <PASS|FAIL|INFO>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}

stage()   # <dir> <T1|T2>
{
    cp -r "$ST" "$1"
    python3 - "$1" "$2" <<'EOF'
import re, sys
d, arm = sys.argv[1], sys.argv[2]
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
for key, v in (('endTime', '0.0003'), ('writeControl', 'timeStep'), ('writeInterval', '1'), ('writeFormat', 'ascii'),
               ('writePrecision', '17'), ('adjustTimeStep', 'no')):
    c, n = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', c)
    assert n == 1, key
open(p, 'w').write(c)
p = d + '/system/fvSolution'
s = open(p).read()
s = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', s)
s = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', s)
if arm == 'T1':
    s, n = re.subn(r'(?m)^\s*nCorrectors\s+2;\n', '    nCOrrectors     3;\n', s)
else:
    s, n = re.subn(r'(?m)^(\s*nCorrectors\s+2;\n)', r'\1    nCOrrectors     3;\n', s)
assert n == 1
open(p, 'w').write(s)
EOF
    [ $? = 0 ] || { echo "FAIL: staging $1"; exit 1; }
    ( cd "$1" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh $1"; exit 1; }
}

worst()   # <oracle> <other>: "<rel> <time> <field> <entry>", each entry on the larger of its own and its field's scale
{
    python3 "$CMP" "$1" "$2" "$T" p U k epsilon nut > "$2.cmp"
    python3 - "$2.cmp" <<'EOF'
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

arm()   # <staged> <tag> [env...]
{
    local c=$1 tag=$2
    shift 2
    rm -rf "$c-$tag"
    cp -r "$c" "$c-$tag"
    ( cd "$c-$tag" && env "$@" timeout 1200 "$BIN" -case . > log 2>&1 ) || { echo "RUN $(grep -v NOTICE "$c-$tag/log" | tail -1)"; return; }
    worst "$c-of" "$c-$tag"
}

judge()   # <label> <"rel time field entry" | "RUN ..."> <hold|red>
{
    local label=$1 want=$3
    set -- $2
    if [ "$1" = RUN ]; then
        say "$label: brae runs (${*:2})" FAIL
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

for a in T1 T2; do
    stage "$W/$a" $a
    cp -r "$W/$a" "$W/$a-of"
    ( cd "$W/$a-of" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM on $a"; tail -5 "$W/$a-of/log"; exit 1; }
done
judge "T1: nCOrrectors 3 alone, every entry at three steps (OpenFOAM's default, 1 corrector)" "$(arm "$W/T1" br)" hold
grep -q "WARNING system/fvSolution PIMPLE/nCOrrectors is not a keyword OpenFOAM reads (did you mean \`nCorrectors\`?)" "$W/T1-br/log" \
    && say "T1: brae warns, naming nCorrectors" PASS || say "T1: brae warns, naming nCorrectors" FAIL
judge "T2: nCorrectors 2 beside nCOrrectors 3, every entry at three steps" "$(arm "$W/T2" br)" hold
judge "NCORRECTORS_ALIAS: T1" "$(arm "$W/T1" alias BRAE_CONTROL_NCORRECTORS_ALIAS=1)" red
judge "NCORRECTORS_ALIAS: T2" "$(arm "$W/T2" alias BRAE_CONTROL_NCORRECTORS_ALIAS=1)" red

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
