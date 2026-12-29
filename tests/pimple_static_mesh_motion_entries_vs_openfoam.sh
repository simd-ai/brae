#!/usr/bin/env bash
# pimpleFoam on a dynamicMeshDict that selects staticFvMesh beside a motion solver's entries, against OpenFOAM v2412.
#
# WHAT IT HOLDS. dynamicFvMesh::New selects the mesh by the `dynamicFvMesh` word alone (dynamicFvMeshNew.C:57). A
# staticFvMesh constructs no motion solver and its update() moves nothing (staticFvMesh.C:74-77), so the `motionSolver`
# entries beside it are never read. brae's velocityComponentLaplacian reader read them whatever the mesh type: movingCone's
# dictionary with `dynamicFvMesh staticFvMesh;` and its shipped `motionSolver velocityComponentLaplacian;` moved the piston,
# where OpenFOAM's mesh stays put. The reader now returns no motion under staticFvMesh, as the solid-body reader already did.
# THE FIXTURE: pimple_wedge_laplacian_vs_openfoam's (pimpleFoam/laminar/movingCone as its Allrun meshes it, the cone a
# fixedValue (1 0 0) where it was a movingWallVelocity, every laplacian and snGrad `uncorrected`, three steps at deltaT 5e-6,
# ASCII at writePrecision 17, every solve tight), with the shipped dynamicMeshDict kept and only its `dynamicFvMesh` word
# changed to staticFvMesh. The cone's fixed velocity drives a flow on the static mesh, so the comparison is not of zeros.
# ARMS
#   P   premises: the staged dictionary selects staticFvMesh and keeps `motionSolver velocityComponentLaplacian`; OpenFOAM
#       selects staticFvMesh, writes no polyMesh at any step, and writes the same U, p and phi, byte for byte, as its run of
#       the dictionary holding staticFvMesh alone
#   S1  brae: every entry of U, p and phi at each step against OpenFOAM, on the larger of its own and its field's internal
#       scale (pimple_entry_compare.py), within BOUND
#   S2  brae: everything it writes at each step byte-identical to its own run of the dictionary holding staticFvMesh alone
#   S3  brae: no mesh motion in its log, and no polyMesh written at any step
# BOUND 1e-8, tests/bc_rows' bound, here on every entry rather than a field's L2. MEASURED (GB10): 1.4e-09, p at step 2.
# CONTROL, asserted red: BRAE_CONTROL_STATIC_MESH_MOVES=1, the motion solver read whatever the mesh type, as before. It must
# say so in its log, and S1 must exceed BOUND: 4.0e-01 (phi at step 3), the binary before the change the same.
# The moving case, movingCone's dynamicMotionSolverFvMesh as shipped, is held by pimple_moving_cone_flow_vs_openfoam.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=1e-8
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
T="5e-06,1e-05,1.5e-05"
TIMES="5e-06 1e-05 1.5e-05"
fail=0
say()   # <text> <PASS|FAIL>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}

# S: the shipped dictionary with staticFvMesh selected; A: the dictionary holding staticFvMesh alone
S=$W/S
cp -r "$ST" "$S"
python3 - "$S" <<'EOF'
import re, sys
d = sys.argv[1]
def sub(path, pat, rep):
    s = open(path).read()
    s2, n = re.subn(pat, rep, s, flags=re.M)
    assert n == 1, (path, pat, n)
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
for key, v in (('endTime', '1.5e-05'), ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17'),
               ('timePrecision', '8')):
    c, n = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', c)
    assert n == 1, key
open(p, 'w').write(c)
fs = d + '/system/fvSchemes'
sub(fs, r'(laplacianSchemes\s*\{\s*default\s+)Gauss linear corrected;', r'\1Gauss linear uncorrected;')
sub(fs, r'(snGradSchemes\s*\{\s*default\s+)corrected;', r'\1uncorrected;')
fv = d + '/system/fvSolution'
s = open(fv).read()
s = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', s)
s = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', s)
open(fv, 'w').write(s)
sub(d + '/constant/dynamicMeshDict', r'^dynamicFvMesh\s+dynamicMotionSolverFvMesh;', 'dynamicFvMesh   staticFvMesh;')
sub(d + '/0/U', r'type\s+movingWallVelocity;\s*value\s+\$internalField;', 'type            fixedValue;\n        value           uniform (1 0 0);')
EOF
[ $? = 0 ] || { echo "FAIL: staging"; exit 1; }
( cd "$S" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }
A=$W/A
cp -r "$S" "$A"
printf 'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      dynamicMeshDict;\n}\n\ndynamicFvMesh   staticFvMesh;\n' \
    > "$A/constant/dynamicMeshDict"

grep -Eq '^dynamicFvMesh +staticFvMesh;' "$S/constant/dynamicMeshDict" \
    && grep -Eq '^motionSolver +velocityComponentLaplacian;' "$S/constant/dynamicMeshDict" \
    && say "P: the staged dictionary selects staticFvMesh beside motionSolver velocityComponentLaplacian" PASS \
    || say "P: the staged dictionary selects staticFvMesh beside motionSolver velocityComponentLaplacian" FAIL

cp -r "$S" "$W/of"
cp -r "$A" "$W/of-A"
( cd "$W/of" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM"; tail -5 "$W/of/log"; exit 1; }
( cd "$W/of-A" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM (staticFvMesh alone)"; tail -5 "$W/of-A/log"; exit 1; }

polyMeshWrites()   # <case>: the time directories with a polyMesh, or nothing
{
    local t out=""
    for t in $TIMES; do [ -d "$1/$t/polyMesh" ] && out="$out $t"; done
    echo "$out"
}

sameFields()   # <case> <case> <files...>: "same", or the first file that differs or is missing
{
    local a=$1 b=$2 t f
    shift 2
    for t in $TIMES; do
        for f in "$@"; do
            cmp -s "$a/$t/$f" "$b/$t/$f" || { echo "$t/$f"; return; }
        done
    done
    echo same
}

grep -q '^Selecting dynamicFvMesh staticFvMesh' "$W/of/log" && [ -z "$(polyMeshWrites "$W/of")" ] \
    && say "P: OpenFOAM selects staticFvMesh and writes no polyMesh at any step" PASS \
    || say "P: OpenFOAM selects staticFvMesh and writes no polyMesh at any step" FAIL
r=$(sameFields "$W/of" "$W/of-A" U p phi)
[ "$r" = same ] && say "P: OpenFOAM's U, p and phi byte-identical to its run of staticFvMesh alone" PASS \
    || say "P: OpenFOAM's U, p and phi byte-identical to its run of staticFvMesh alone (differs at $r)" FAIL

worst()   # <brae dir>: the worst entry over the three steps, "<rel> <time> <field> <entry>"
{
    python3 "$CMP" "$W/of" "$1" "$T" U p phi > "$1.cmp"
    python3 - "$1.cmp" <<'EOF'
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

run()   # <source case> <tag> [env...]: brae on a fresh copy; returns non-zero when it fails
{
    local src=$1 b=$W/$2
    shift 2
    rm -rf "${b:?}"
    cp -r "$src" "$b"
    ( cd "$b" && env "$@" timeout 1200 "$BIN" -case . > log 2>&1 ) && return 0
    echo "  brae $(basename "$b"): $(grep -v NOTICE "$b/log" | tail -1)"
    return 1
}

within()   # <rel> <bound>: 0 when rel <= bound
{
    python3 -c "import sys; sys.exit(0 if float('$1') <= float('$2') else 1)"
}

if run "$S" br && run "$A" br-A; then
    set -- $(worst "$W/br")
    within "$1" "$BOUND" && say "S1: every entry of U, p, phi at $T within $BOUND (worst $1, $3 $4 at $2)" PASS \
        || say "S1: every entry of U, p, phi at $T within $BOUND (worst $1, $3 $4 at $2)" FAIL
    files=$(cd "$W/br-A/5e-06" && find . -type f | sort | sed 's|^\./||')
    r=$(sameFields "$W/br" "$W/br-A" $files)
    [ "$r" = same ] && [ "$(cd "$W/br/5e-06" && find . -type f | sort | sed 's|^\./||')" = "$files" ] \
        && say "S2: every file brae writes at each step byte-identical to its run of staticFvMesh alone" PASS \
        || say "S2: every file brae writes at each step byte-identical to its run of staticFvMesh alone (differs at ${r})" FAIL
    p=$(polyMeshWrites "$W/br")
    ! grep -q 'mesh motion' "$W/br/log" && [ -z "$p" ] \
        && say "S3: no mesh motion in brae's log, no polyMesh written" PASS \
        || say "S3: no mesh motion in brae's log, no polyMesh written (log: $(grep -m1 'mesh motion' "$W/br/log" | sed 's/^ *//'); polyMesh at:${p:- none})" FAIL
else
    say "S1-S3: brae runs both dictionaries" FAIL
fi

if run "$S" moves BRAE_CONTROL_STATIC_MESH_MOVES=1; then
    set -- $(worst "$W/moves")
    grep -q 'CONTROL BRAE_CONTROL_STATIC_MESH_MOVES INJECTED' "$W/moves/log" && ! within "$1" "$BOUND" \
        && say "control STATIC_MESH_MOVES: injected, and S1 goes red (worst $1, $3 $4 at $2)" PASS \
        || say "control STATIC_MESH_MOVES: injected, and S1 goes red (worst $1, $3 $4 at $2)" FAIL
else
    say "control STATIC_MESH_MOVES: brae runs" FAIL
fi

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
