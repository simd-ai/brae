#!/usr/bin/env bash
# A PIMPLE `correctPhi` entry on a static mesh, read and left unused as OpenFOAM leaves it, against OpenFOAM v2412.
#
# WHAT IT HOLDS. createDyMControls.H:4-7 reads the entry on every mesh, pimple.dict().getOrDefault("correctPhi",
# mesh.dynamic()), and pimpleFoam.C:148-160 acts on it only under mesh.changing(). brae read it on a dynamic mesh only, so on a
# static one the entry went unread and the dictionary audit refused the case, which OpenFOAM runs.
#
# THE ARM: pimpleFoam/RAS/TJunction (static, kEpsilon) with `correctPhi yes;` added to its PIMPLE dictionary, three steps at
# deltaT 1e-3, fixed, every solve tight. brae runs it and every entry of p, U, k, epsilon and nut is within BOUND of OpenFOAM's
# (each patch entry on the larger of its own and its field's internal scale), which also says no projection was applied: the
# entry is read and nothing is done with it.
# CONTROL, which must refuse by name: BRAE_CONTROL_CORRECTPHI_STATIC_UNREAD=1 (read on a dynamic mesh only, as before).
# MEASURED (Arrhenius 5974949): worst 4.9e-08; BOUND 5e-7 is a decade over it. Develop 50b54880 refuses the case by name.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=5e-7
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TROOT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
TJ="$TROOT/incompressible/pimpleFoam/RAS/TJunction"
[ -d "$TJ/system" ] || { echo "SKIP: no TJunction tutorial at $TJ"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_CPS_KEEP:-$(mktemp -d)}
[ -n "${BRAE_CPS_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-96s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

# controlDict: fixed deltaT, <n> steps written at full precision, no function objects; fvSolution: every solve tight
tighten()   # <case> <steps>
{
    python3 - "$1" "$2" <<'EOF'
import re, sys
c, n = sys.argv[1], int(sys.argv[2])
p = c + '/system/controlDict'
s = open(p).read()
dt = re.search(r'(?m)^deltaT\s+([^;]+);', s).group(1)
if '\nfunctions' in s:
    i = s.index('\nfunctions')
    j = s.index('{', i)
    d = 0
    for k in range(j, len(s)):
        d += {'{': 1, '}': -1}.get(s[k], 0)
        if d == 0:
            break
    s = s[:i] + s[k + 1:]
for key, v in (('startFrom', 'startTime'), ('startTime', '0'), ('endTime', '%.10g' % (n * float(dt))), ('writeControl', 'timeStep'),
               ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17')):
    s, k = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', s)
    assert k == 1, key
s, k = re.subn(r'(?m)^adjustTimeStep\s[^;]*;', 'adjustTimeStep  no;', s)
if k == 0:
    s += '\nadjustTimeStep  no;\n'
open(p, 'w').write(s)
f = c + '/system/fvSolution'
t = open(f).read()
i = t.index('solvers')
j = t.index('PIMPLE')
blk = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', t[i:j])
blk = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', blk)
blk = re.sub(r'(\bsolver\s+[^;]+;)', r'\g<1>\n        maxIter         5000;', blk)
open(f, 'w').write(t[:i] + blk + t[j:])
EOF
}

# the gate's measure over a comparison file and a set of fields, "<worst> <worst p>": each patch entry on the larger of its own
# scale and its field's internal one (header)
worst()
{
    python3 - "$@" <<'EOF'
import sys
want = set(sys.argv[2:])
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
# a missing file, an entry written on one side only, sizes that differ: no rel, and never a pass
worst = float('inf') if len(rows) != len(lines) or not rows else 0.0
pw = 0.0
for r in rows:
    if r[1] not in want:
        continue
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[2] != 'internal':
        sc = max(sc, internal.get((r[0], r[1]), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    worst = max(worst, rel)
    if r[1] == 'p':
        pw = max(pw, rel)
print('%.3e %.3e' % (worst, pw))
EOF
}

# ---- the case: TJunction as shipped, its PIMPLE dictionary given `correctPhi yes;`
C=$W/tj
mkdir -p "$C"
cp -r "$TJ/0" "$TJ/constant" "$TJ/system" "$C/"
( cd "$C" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: meshing TJunction"; tail -3 "$C/log.blockMesh"; exit 1; }
[ -f "$C/constant/dynamicMeshDict" ] && { echo "FAIL: TJunction has a dynamicMeshDict -- the premise (a static mesh) moved"; exit 1; }
tighten "$C" 3
python3 - "$C/system/fvSolution" <<'EOF'
import re, sys
p = sys.argv[1]
s = open(p).read()
s, n = re.subn(r'(PIMPLE\s*\{)', r'\1\n    correctPhi      yes;', s, count=1)
assert n == 1
open(p, 'w').write(s)
EOF
grep -q 'correctPhi *yes;' "$C/system/fvSolution" || { echo "FAIL: staging correctPhi"; exit 1; }

cp -r "$C" "$C-of"
cp -r "$C" "$C-br"
( cd "$C-of" && nice -n 10 pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM on TJunction"; tail -5 "$C-of/log"; exit 1; }
if ( cd "$C-br" && "$BIN" -case . > log 2>&1 ); then
    T=$(cd "$C-of" && ls -d [0-9]* | grep -E '^[0-9.e+-]+$' | grep -v '^0$' | sort -g | paste -sd,)
    python3 "$CMP" "$C-of" "$C-br" "$T" p U k epsilon nut > "$W/tj.cmp"
    sed 's/^/      /' "$W/tj.cmp"
    read -r m mp < <(worst "$W/tj.cmp" p U k epsilon nut)
    python3 -c "import sys; sys.exit(0 if float('$m') <= float('$BOUND') else 1)" \
        && say "TJunction with correctPhi on a static mesh: brae runs, every entry at $T within $BOUND (worst $m)" PASS \
        || say "TJunction with correctPhi on a static mesh: brae runs, every entry at $T within $BOUND (worst $m)" FAIL
else
    say "TJunction with correctPhi on a static mesh: brae runs ($(grep -v NOTICE "$C-br/log" | tail -1))" FAIL
fi

# ---- the control: the entry read on a dynamic mesh only -> unread -> refused by name
cp -r "$C" "$C-ctl"
if ( cd "$C-ctl" && env BRAE_CONTROL_CORRECTPHI_STATIC_UNREAD=1 "$BIN" -case . > log 2>&1 ); then
    say "control CORRECTPHI_STATIC_UNREAD: brae refuses PIMPLE/correctPhi by name (it ran)" FAIL
elif grep -q 'PIMPLE/correctPhi' "$C-ctl/log"; then
    say "control CORRECTPHI_STATIC_UNREAD: brae refuses PIMPLE/correctPhi by name" PASS
else
    say "control CORRECTPHI_STATIC_UNREAD: brae refuses PIMPLE/correctPhi by name (another failure)" FAIL
fi

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
