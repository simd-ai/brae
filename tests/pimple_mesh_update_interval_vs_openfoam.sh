#!/usr/bin/env bash
# A moving mesh updated every second step (dynamicMeshDict updateControl timeStep, updateInterval 2) in brae_pimpleFoam against
# OpenFOAM v2412: pimpleFoam/laminar/movingCone, continuous and restarted.
#
# WHAT IT HOLDS. dynamicFvMesh::controlledUpdate moves the mesh when timeControl says so: !(runTime.timeIndex() % 2)
# (timeControl.C:190-191), the GLOBAL time index, which a restart continues from uniform/time. On a step it does not move, the
# mesh is still moving to OpenFOAM: mesh.phi() is zero there (fvMeshGeometry.C:426-431), the old volumes stay the last move's
# (fvMesh.C:164-203), and movingWallVelocity evaluates the last move's face displacement against Un = 0 -- the wall's
# tangential velocity; and mesh.changing() stays true (dynamicMotionSolverFvMesh never clears the moving flag), so pimpleFoam
# runs correctPhi there too. A restart from a write carrying meshPhi is moving from its start with V0 = V and its old points the
# current ones (fvMesh.C:327-368, polyMesh.C:1135-1153), so its first non-moving step has no wall velocity at all: OpenFOAM's
# own restart does not reproduce its continuous run here, and each code is judged against OpenFOAM's run of the same kind.
# brae counted its own steps, and kept the last move's mesh flux and wall velocity on a step it did not move: continuous, 1.5e+02
# from OpenFOAM (SIM-81's measurement, before the boundary-geometry fix); see the controls for today's numbers.
# THE FIXTURE: the tutorial as its Allrun meshes it, laminar as shipped, updateControl timeStep and updateInterval 2 added to
# constant/dynamicMeshDict, every laplacian and snGrad `uncorrected` (the shipped mix is refused by name), six steps at deltaT
# 5e-6 written at each, ASCII at writePrecision 17, timePrecision 8, the function objects removed, every solve tight.
# ARMS, every entry of U, p, phi, Uf and meshPhi, each on the larger of its own and its field's internal scale, and the points:
#   I1  brae's continuous run against OpenFOAM's, steps 1-6;
#   I2  brae restarted from OpenFOAM's write at index 2 against OpenFOAM restarted from it, steps 3-6 (the restart's first step
#       does not move the mesh);
#   I3  the same from index 3, steps 4-6 (a restart from an index the interval does not divide);
#   R0  OpenFOAM restarted at index 2 against its continuous run (reported: it differs, by OpenFOAM's own semantics).
#   I4  updateInterval 2 with NO updateControl, brae's continuous run against OpenFOAM's on the same dictionary, steps 1-6:
#       timeControl::read defaults the control to timeStep (timeControl.C:118-122), not always, so OpenFOAM moves every second
#       step; that run must equal OpenFOAM's with timeStep named (asserted, the premise);
# CONTROLS, asserted red: BRAE_CONTROL_NONUPDATE_STEP_AS_BEFORE=1 on I1 (the last move's mesh flux and wall velocity kept);
# BRAE_CONTROL_LOCAL_UPDATE_INDEX=1 on I3 (this run's steps counted); BRAE_CONTROL_UPDATE_DEFAULT_ALWAYS=1 on I4 (the absent
# control read as always: the mesh moves on every step).
# BOUNDS, a decade above the worst measured (Arrhenius 6098734): I1 7e-7 (6.4e-08, Uf on the wedge), I2 5e-7 (4.2e-08, phi),
# I3 7e-8 (6.9e-09, Uf). Controls: NONUPDATE_STEP_AS_BEFORE keeps a mesh flux where OpenFOAM's is zero (inf on its scale; phi
# 6.2e-02 and U 2.9e-02 off before correctPhi ran on those steps too, 24 and 4.7 with the old handling); LOCAL_UPDATE_INDEX moves
# the mesh on the wrong steps (inf; U 0.96). R0, OpenFOAM against itself, is 1.0 (the wall's velocity at the restart's first
# non-moving step). BRAE_MUI_REPORT=1 reports every number without judging it.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
REPORT=${BRAE_MUI_REPORT:-}
B_I1=7e-7
B_I2=5e-7
B_I3=7e-8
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
for key, v in (('endTime', '3e-05'), ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17'),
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
printf '\nupdateControl   timeStep;\nupdateInterval  2;\n' >> "$C/constant/dynamicMeshDict"

restartFrom()   # <source case> <time> <dest>: the staged case started from <source>/<time>
{
    rm -rf "$3"
    mkdir -p "$3"
    cp -r "$C/constant" "$C/system" "$1/$2" "$3/"
    sed -i 's/^\(startFrom *\)[^;]*;/\1latestTime;/' "$3/system/controlDict"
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
# a file neither run wrote (meshPhi before the mesh has moved) is not a difference
lines = [l for l in open(cmp) if l.strip() and not l.startswith('MAX') and 'missing: reference False other False' not in l]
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

import os
for t in times:
    # a step that did not move the mesh may carry no points (OpenFOAM writes them at the first write after a move, and its
    # restart not before its first move; brae at every write of a moving mesh): compared where both have them
    if not os.path.exists(a + '/' + t + '/polyMesh/points') or not os.path.exists(b + '/' + t + '/polyMesh/points'):
        continue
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

# ---- OpenFOAM: continuous, and restarted at indices 2 and 3
cp -r "$C" "$W/ofc"
of "$W/ofc"
grep -q "Mesh update triggered" "$W/ofc/log" || { echo "FAIL: OpenFOAM did not take the timeStep update control; the premise moved"; exit 1; }
for t in 1e-05 1.5e-05; do
    restartFrom "$W/ofc" "$t" "$W/ofr-$t"
    of "$W/ofr-$t"
done
judge "R0: OpenFOAM restarted at index 2 against its continuous run" \
    "$(worst "$W/ofc" "$W/ofr-1e-05" 1.5e-05,2e-05,2.5e-05,3e-05 $FIELDS)" "$B_I2" info

# ---- I1: brae's continuous run, and its control
for v in c old; do
    cp -r "$C" "$W/br-$v"
    case $v in
        c)   brae "$W/br-$v" ;;
        old) brae "$W/br-$v" BRAE_CONTROL_NONUPDATE_STEP_AS_BEFORE=1 ;;
    esac || { echo "FAIL: brae's continuous run ($v): $(grep -v NOTICE "$W/br-$v/log" | tail -1)"; exit 1; }
done
ALL=5e-06,1e-05,1.5e-05,2e-05,2.5e-05,3e-05
judge "I1: brae's continuous run against OpenFOAM's, steps 1-6" "$(worst "$W/ofc" "$W/br-c" "$ALL" $FIELDS)" "$B_I1" hold
judge "NONUPDATE_STEP_AS_BEFORE: I1" "$(worst "$W/ofc" "$W/br-old" "$ALL" $FIELDS)" "$B_I1" red

# ---- I2, I3: brae restarted from OpenFOAM's writes against OpenFOAM restarted from them
restartFrom "$W/ofc" 1e-05 "$W/bfo2"
brae "$W/bfo2" || { echo "FAIL: brae restarted at index 2: $(grep -v NOTICE "$W/bfo2/log" | tail -1)"; exit 1; }
judge "I2: brae restarted at index 2 against OpenFOAM restarted there, steps 3-6" \
    "$(worst "$W/ofr-1e-05" "$W/bfo2" 1.5e-05,2e-05,2.5e-05,3e-05 $FIELDS)" "$B_I2" hold
for v in r loc; do
    restartFrom "$W/ofc" 1.5e-05 "$W/bfo3-$v"
    case $v in
        r)   brae "$W/bfo3-$v" ;;
        loc) brae "$W/bfo3-$v" BRAE_CONTROL_LOCAL_UPDATE_INDEX=1 ;;
    esac || { echo "FAIL: brae restarted at index 3 ($v): $(grep -v NOTICE "$W/bfo3-$v/log" | tail -1)"; exit 1; }
done
judge "I3: brae restarted at index 3 against OpenFOAM restarted there, steps 4-6" \
    "$(worst "$W/ofr-1.5e-05" "$W/bfo3-r" 2e-05,2.5e-05,3e-05 $FIELDS)" "$B_I3" hold
judge "LOCAL_UPDATE_INDEX: I3" "$(worst "$W/ofr-1.5e-05" "$W/bfo3-loc" 2e-05,2.5e-05,3e-05 $FIELDS)" "$B_I3" red

# ---- I4: updateInterval 2 without updateControl (OpenFOAM's default control is timeStep)
D=$W/default
cp -r "$C" "$D"
python3 - "$D/constant/dynamicMeshDict" <<'EOF'
import sys
p = sys.argv[1]
s = open(p).read()
assert s.count('updateControl   timeStep;\n') == 1
open(p, 'w').write(s.replace('updateControl   timeStep;\n', ''))
EOF
[ $? = 0 ] || { echo "FAIL: staging I4"; exit 1; }
grep -q "updateControl" "$D/constant/dynamicMeshDict" && { echo "FAIL: I4 still names updateControl"; exit 1; }
rm -rf "$W/ofd"
cp -r "$D" "$W/ofd"
of "$W/ofd"
judge "I4 premise: OpenFOAM without updateControl against OpenFOAM with timeStep, steps 1-6" \
    "$(worst "$W/ofc" "$W/ofd" "$ALL" $FIELDS)" 1e-300 hold
for v in d alw; do
    rm -rf "$W/brd-$v"
    cp -r "$D" "$W/brd-$v"
    case $v in
        d)   brae "$W/brd-$v" ;;
        alw) brae "$W/brd-$v" BRAE_CONTROL_UPDATE_DEFAULT_ALWAYS=1 ;;
    esac || { echo "FAIL: brae without updateControl ($v): $(grep -v NOTICE "$W/brd-$v/log" | tail -1)"; exit 1; }
done
judge "I4: brae without updateControl against OpenFOAM without it, steps 1-6" "$(worst "$W/ofd" "$W/brd-d" "$ALL" $FIELDS)" "$B_I1" hold
judge "UPDATE_DEFAULT_ALWAYS: I4" "$(worst "$W/ofd" "$W/brd-alw" "$ALL" $FIELDS)" "$B_I1" red

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
