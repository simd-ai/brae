#!/usr/bin/env bash
# pimpleFoam's flow on a moving mesh against OpenFOAM v2412: pimpleFoam/laminar/movingCone, U, p and phi at each step.
#
# WHAT IT HOLDS. Each field's boundary on the device keeps its own copy of the patches' deltaCoeffs, magSf and normals. They
# stayed the start's after every move, while OpenFOAM's fvPatch geometry is the mesh's, recomputed by movePoints. Every boundary
# coefficient, boundary snGrad and gradient correction therefore read the start's geometry. On this case that is the stress
# term's boundary gradient at the cone, and the relaxed diagonal at `left`, whose cells stretch. Localised against OpenFOAM's
# pimpleFoam instrumented (tools/dumpPimpleFoam) at step 1: the momentum source 2.9e-02 off on the cone's cells and the relaxed
# diagonal 1.3e-04 at `left`, while the same case held static matched to 2e-15 (Arrhenius 6092881). The motion itself is held by
# pimple_moving_mesh_motion_vs_openfoam.
# THE FIXTURE: the tutorial as its Allrun meshes it (blockMesh), laminar as shipped, with each change said here: every laplacian and
# snGrad `uncorrected` (the shipped case mixes `corrected` with cellMotionU's `uncorrected`, which this driver refuses by name);
# three steps at the tutorial's deltaT 5e-6, ASCII at writePrecision 17, timePrecision 8, the function objects removed; every
# solve tight (tolerance 1e-12, relTol 0).
# CHECK: every entry of U, p and phi at each step, each on the larger of its own and its field's internal scale.
# CONTROL, asserted red: BRAE_CONTROL_MOVING_BOUNDARY_GEOMETRY_STALE=1 (the start's boundary geometry kept, as before).
# BOUND 4e-6, a decade above the worst measured (Arrhenius 6093287): p 3.8e-07 at step 3, U 1.1e-07. The control 2.1e-03 (U).
# Also measured, below the bound: phi on the wedge patches 3.7e-09 of phi's internal scale from step 2 (OpenFOAM's ~2e-19, brae's
# ~2e-16), the same with and without the control.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=4e-6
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
fail=0
say()   # <text> <PASS|FAIL>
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
for key, v in (('endTime', '1.5e-05'), ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17'),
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
cp -r "$C" "$W/of"
( cd "$W/of" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM"; tail -5 "$W/of/log"; exit 1; }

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

arm()   # <tag> [env...]: brae's run, compared; prints worst()
{
    local tag=$1
    shift
    rm -rf "$W/$tag"
    cp -r "$C" "$W/$tag"
    ( cd "$W/$tag" && env "$@" timeout 1200 "$BIN" -case . > log 2>&1 ) || { echo "inf - RUN $(grep -v NOTICE "$W/$tag/log" | tail -1 | tr ' ' '_')"; return; }
    python3 "$CMP" "$W/of" "$W/$tag" "$T" U p phi > "$W/$tag.cmp"
    worst "$W/$tag.cmp"
}

set -- $(arm br)
python3 -c "import sys; sys.exit(0 if float('$1') <= float('$BOUND') else 1)" \
    && say "F1: U, p and phi at three steps within $BOUND (worst $1, $3 $4 at $2)" PASS \
    || say "F1: U, p and phi at three steps within $BOUND (worst $1, $3 $4 at $2)" FAIL
set -- $(arm stale BRAE_CONTROL_MOVING_BOUNDARY_GEOMETRY_STALE=1)
python3 -c "import sys; sys.exit(0 if float('$1') > float('$BOUND') else 1)" \
    && say "control MOVING_BOUNDARY_GEOMETRY_STALE: F1 goes red (worst $1, $3 $4 at $2)" PASS \
    || say "control MOVING_BOUNDARY_GEOMETRY_STALE: F1 goes red (worst $1, $3 $4 at $2)" FAIL

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
