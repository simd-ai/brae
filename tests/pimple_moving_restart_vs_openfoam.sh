#!/usr/bin/env bash
# A moving mesh's restart in brae_pimpleFoam against OpenFOAM v2412, in every direction: pimpleFoam/laminar/movingCone
# (velocityComponentLaplacian, Euler) restarted at step 2 of 4.
#
# WHAT IT HOLDS. OpenFOAM restarts a moved mesh from the start time's polyMesh/points (polyMesh's pointsInstance), with the motion
# solver's cellMotionUx/pointMotionUx and Uf read beside them (createUfIfPresent.H), and writes all of them, with meshPhi, at
# every write. brae wrote none of them and read the mesh from constant/polyMesh: restarted from its own write or OpenFOAM's it
# continued on the original mesh -- the points 1.0e-05 (two steps' displacement) off, meshPhi 1.7e-03, U 5.2e-02 -- and
# OpenFOAM restarted from brae's write likewise (Arrhenius 6094537). Under Euler no V0 and no Uf_0 is written (OpenFOAM's own
# write carries none at any of the four steps), so a restart's old levels are the fields as read.
# THE FIXTURE: the tutorial as its Allrun meshes it (blockMesh), laminar as shipped, with each change said here: every laplacian and
# snGrad `uncorrected` (the shipped case mixes `corrected` with cellMotionU's `uncorrected`, which this driver refuses by name);
# four steps at the tutorial's deltaT 5e-6 written at each, ASCII at writePrecision 17, timePrecision 8, the function objects
# removed; every solve tight (tolerance 1e-12, relTol 0). Restarts start from 1e-05 (time index 2).
# ARMS, every entry of U, p, phi, Uf and meshPhi at 1.5e-05 and 2e-05, each on the larger of its own and its field's internal
# scale, and the points (largest difference over a step's displacement, 5e-6):
#   R0  OpenFOAM restarted from its own write against its continuous run (the oracle's own check, reported);
#   R1  brae restarted from its own write against its continuous run;
#   R2  brae restarted from OpenFOAM's write against OpenFOAM restarted from it;
#   R3  OpenFOAM restarted from brae's write against brae restarted from it (R1's run);
#   W   brae's written state at 1e-05 -- points, meshPhi, Uf, cellMotionUx, pointMotionUx, U, p, phi -- against OpenFOAM's.
# CONTROLS, asserted red: BRAE_CONTROL_MOVING_RESTART_POINTS_UNREAD=1 on R1 and R2 (constant/polyMesh's points);
# BRAE_CONTROL_MOVING_RESTART_UF_UNREAD=1 on R1 (Uf interpolated from U); BRAE_CONTROL_MOVING_WRITE_STATE_OFF=1 on R3 (none
# of the moving state written).
# BOUNDS, a decade above the worst measured (Arrhenius 6097977): W 4e-6 (3.1e-07, p), R1 2e-6 (2.0e-07, p; OpenFOAM's own
# restart R0 is 2.0e-07), R2 4e-5 (3.3e-06, p at the fourth step), R3 4e-5 (3.3e-06; Arrhenius 6098154). Controls: points 2.0
# (of a step's displacement), Uf 2.5 (p), the unwritten state 2.0 (points). BRAE_MR_REPORT=1 reports every number without
# judging it.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
REPORT=${BRAE_MR_REPORT:-}
B_W=4e-6
B_R1=2e-6
B_R2=4e-5
B_R3=4e-5
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: OpenFOAM not found at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
source "$OFBASHRC" > /dev/null 2>&1
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on the PATH"; exit 77; }
ST=$FOAM_TUTORIALS/incompressible/pimpleFoam/laminar/movingCone
[ -d "$ST" ] || { echo "SKIP: no movingCone tutorial"; exit 77; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT
TR="1.5e-05,2e-05"
FIELDS="U p phi Uf meshPhi"
fail=0
say()   # <text> <PASS|FAIL|INFO>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}

C=$W/c
cp -r "$ST" "$C"
python3 - "$C" <<'EOF'
import re, sys
d = sys.argv[1]

def sub(path, pat, rep):
    s = open(path).read()
    s2, n = re.subn(pat, rep, s, flags=re.M)
    assert n == 1, (path, pat)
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
for key, v in (('endTime', '2e-05'), ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17'),
               ('timePrecision', '8')):
    c, n = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', c)
    assert n == 1, key
open(p, 'w').write(c)
sub(d + '/system/fvSchemes', r'(laplacianSchemes\s*\{\s*default\s+)Gauss linear corrected;', r'\1Gauss linear uncorrected;')
sub(d + '/system/fvSchemes', r'(snGradSchemes\s*\{\s*default\s+)corrected;', r'\1uncorrected;')
p = d + '/system/fvSolution'
s = open(p).read()
s = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', s)
s = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', s)
open(p, 'w').write(s)
EOF
[ $? = 0 ] || { echo "FAIL: staging"; exit 1; }
( cd "$C" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }

restartFrom()   # <source case> <dest>: the staged case started from <source>/1e-05
{
    rm -rf "$2"
    mkdir -p "$2"
    cp -r "$C/constant" "$C/system" "$1/1e-05" "$2/"
    sed -i 's/^\(startFrom *\)[^;]*;/\1latestTime;/' "$2/system/controlDict"
}

of()   # <case>
{
    ( cd "$1" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM on $1"; tail -5 "$1/log"; exit 1; }
}

brae()   # <case> [env...]: 0 when it ran
{
    local c=$1
    shift
    ( cd "$c" && env "$@" timeout 1200 "$BIN" -case . > log 2>&1 )
}

# "<rel> <time> <field> <entry>": the entries of <fields> at <times>, each on the larger of its own and its field's internal
# scale, and the points over a step's displacement
worst()   # <reference case> <case> <times> <fields...>
{
    local a=$1 b=$2 t=$3
    shift 3
    python3 "$CMP" "$a" "$b" "$t" "$@" > "$b.cmp" 2>&1
    python3 - "$b.cmp" "$a" "$b" "$t" <<'EOF'
import re, sys
cmp, a, b, times = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(',')
lines = [l for l in open(cmp) if l.strip() and not l.startswith('MAX')]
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

def pts(p):
    s = open(p).read()
    s = s[s.index('}', s.index('FoamFile')):]
    return [tuple(map(float, x.split())) for x in re.findall(r'\(([-0-9.eE+ ]+)\)', s)]

for t in times:
    try:
        x, y = pts(a + '/' + t + '/polyMesh/points'), pts(b + '/' + t + '/polyMesh/points')
        if len(x) != len(y):
            raise ValueError('sizes')
        rel = max(max(abs(p[c] - q[c]) for c in range(3)) for p, q in zip(x, y)) / 5e-6
    except Exception:
        rel = float('inf')
    if rel > worst[0]:
        worst = (rel, t, 'points', 'polyMesh')
print('%.3e %s %s %s' % worst)
EOF
}

judge()   # <label> <"rel time field entry"> <bound> <hold|red|info>
{
    local label=$1 b=$3 want=$4
    set -- $2
    local rel=$1 where="$3 $4 at $2"
    if [ -n "$REPORT" ] || [ "$want" = info ]; then
        say "$label: worst rel $rel ($where)" INFO
    elif [ "$want" = hold ]; then
        python3 -c "import sys; sys.exit(0 if float('$rel') <= float('$b') else 1)" \
            && say "$label within $b (worst $rel, $where)" PASS || say "$label within $b (worst $rel, $where)" FAIL
    else
        python3 -c "import sys; sys.exit(0 if float('$rel') > float('$b') else 1)" \
            && say "control $label goes red (worst $rel, $where)" PASS || say "control $label goes red (worst $rel, $where)" FAIL
    fi
}

# ---- OpenFOAM: continuous, and restarted from its own write
cp -r "$C" "$W/ofc"
of "$W/ofc"
[ -f "$W/ofc/1e-05/polyMesh/points" ] && [ -f "$W/ofc/1e-05/Uf" ] || { echo "FAIL: OpenFOAM's 1e-05 has no points or Uf; the premise moved"; exit 1; }
restartFrom "$W/ofc" "$W/ofr"
of "$W/ofr"
judge "R0: OpenFOAM restarted from its own write against its continuous run" "$(worst "$W/ofc" "$W/ofr" "$TR" $FIELDS)" "$B_R2" info

# ---- brae: continuous; W, its written state against OpenFOAM's
cp -r "$C" "$W/brc"
brae "$W/brc" || { echo "FAIL: brae's continuous run: $(grep -v NOTICE "$W/brc/log" | tail -1)"; exit 1; }
judge "W: brae's written state at 1e-05 against OpenFOAM's" \
    "$(worst "$W/ofc" "$W/brc" 1e-05 U p phi Uf meshPhi cellMotionUx pointMotionUx)" "$B_W" hold

# ---- R1: brae restarted from its own write against its continuous run, and its two controls
for v in r pts uf; do
    restartFrom "$W/brc" "$W/br-$v"
    case $v in
        r)   brae "$W/br-$v" ;;
        pts) brae "$W/br-$v" BRAE_CONTROL_MOVING_RESTART_POINTS_UNREAD=1 ;;
        uf)  brae "$W/br-$v" BRAE_CONTROL_MOVING_RESTART_UF_UNREAD=1 ;;
    esac || { echo "FAIL: brae restarted from its own write ($v): $(grep -v NOTICE "$W/br-$v/log" | tail -1)"; exit 1; }
done
judge "R1: brae restarted from its own write against its continuous run" "$(worst "$W/brc" "$W/br-r" "$TR" $FIELDS)" "$B_R1" hold
judge "MOVING_RESTART_POINTS_UNREAD: R1" "$(worst "$W/brc" "$W/br-pts" "$TR" $FIELDS)" "$B_R1" red
judge "MOVING_RESTART_UF_UNREAD: R1" "$(worst "$W/brc" "$W/br-uf" "$TR" $FIELDS)" "$B_R1" red

# ---- R2: brae restarted from OpenFOAM's write against OpenFOAM restarted from it
for v in r pts; do
    restartFrom "$W/ofc" "$W/bfo-$v"
    case $v in
        r)   brae "$W/bfo-$v" ;;
        pts) brae "$W/bfo-$v" BRAE_CONTROL_MOVING_RESTART_POINTS_UNREAD=1 ;;
    esac || { echo "FAIL: brae restarted from OpenFOAM's write ($v): $(grep -v NOTICE "$W/bfo-$v/log" | tail -1)"; exit 1; }
done
judge "R2: brae restarted from OpenFOAM's write against OpenFOAM restarted from it" "$(worst "$W/ofr" "$W/bfo-r" "$TR" $FIELDS)" "$B_R2" hold
judge "MOVING_RESTART_POINTS_UNREAD: R2" "$(worst "$W/ofr" "$W/bfo-pts" "$TR" $FIELDS)" "$B_R2" red

# ---- R3: OpenFOAM restarted from brae's write against brae restarted from it; the control writes no moving state
restartFrom "$W/brc" "$W/ofb-r"
of "$W/ofb-r"
# OpenFOAM's run is the reference: brae writes a `value` on patches (noSlip, slip, wedge, zeroGradient) where OpenFOAM writes
# none and reads none, which the comparer would count as written on one side only
judge "R3: OpenFOAM restarted from brae's write against brae restarted from it" "$(worst "$W/ofb-r" "$W/br-r" "$TR" $FIELDS)" "$B_R3" hold
cp -r "$C" "$W/brc-off"
brae "$W/brc-off" BRAE_CONTROL_MOVING_WRITE_STATE_OFF=1 || { echo "FAIL: brae's continuous run without the moving state"; exit 1; }
[ -f "$W/brc-off/1e-05/polyMesh/points" ] && { echo "FAIL: the control wrote polyMesh/points"; exit 1; }
restartFrom "$W/brc-off" "$W/ofb-off"
mkdir -p "$W/ofb-off/1e-05"
# OpenFOAM's motion solver needs pointMotionUx (MUST_READ); the control's write lacks it, so the start's is copied in
[ -f "$W/ofb-off/1e-05/pointMotionUx" ] || cp "$C/0/pointMotionUx" "$W/ofb-off/1e-05/pointMotionUx"
of "$W/ofb-off"
judge "MOVING_WRITE_STATE_OFF: R3" "$(worst "$W/ofb-off" "$W/br-r" "$TR" U p phi Uf meshPhi)" "$B_R3" red

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
