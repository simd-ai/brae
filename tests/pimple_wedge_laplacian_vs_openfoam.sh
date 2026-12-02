#!/usr/bin/env bash
# pimpleFoam on an axisymmetric wedge against OpenFOAM v2412: laplacian(nuEff, U)'s explicit half on the wedge planes.
#
# WHAT IT HOLDS. On a wedge patch OpenFOAM's gradient coefficients are its own (transformFvPatchField.C,
# wedgeFvPatchField.C snGrad, cellT = faceT & faceT):
#     gradientInternalCoeffs = -deltaCoeffs*0.5*(1 - cellT_kk)
#     gradientBoundaryCoeffs = 0.5*deltaCoeffs*((cellT & U_c)_k - cellT_kk*U_c,k)
# The legacy momentum assembly carries a wedge in the mixed slot, whose one refValue reproduces the wedge's VALUE (faceT &
# U_c) and so its value coefficients; its gradient half was the mixed form, equal to OpenFOAM's to first order in the wedge
# angle. deviceWedgeLaplacianBC, which the SIMPLE mirror's UEqn and rhoCentralFoam's viscous term already called, now
# overwrites it there too. The term reads U as it stands, so from rest the first outer corrector cannot see it.
#
# THE FIXTURE, pimpleFoam/laminar/movingCone as its Allrun meshes it (blockMesh), with each change said here:
#   - the mesh held STATIC (dynamicMeshDict staticFvMesh) and the cone a fixedValue (1 0 0) where it was a
#     movingWallVelocity: the wedge on its own, apart from the moving mesh (which is not held here);
#   - every laplacian and snGrad `uncorrected` (the shipped case mixes `corrected` with cellMotionU's `uncorrected`, which
#     this driver refuses by name);
#   - three steps at the tutorial's deltaT 5e-6, ASCII at writePrecision 17, timePrecision 8, the function objects removed;
#   - every solve tight (tolerance 1e-12, relTol 0). nOuterCorrectors 2 as shipped: the second outer corrector is the one
#     that reads a moving U.
# ARM W1: every entry of U, p and phi at each step (pimple_entry_compare.py), each on the larger of its own scale and its
# field's internal one (phi on the wedge planes and walls is round-off beside the internal flux).
# BOUND: 6e-6, a decade above the worst measured. MEASURED (Arrhenius 6035581, 6037474): step 1 3.6e-09 (the case's own floor:
# 4.1e-09 with symmetry planes for the wedge), the worst 6.3e-07 at step 2's p, on its own scale -- after the impulsive start
# p's scale falls from ~739 to ~10, so step 1's difference reads larger there; the same with the far end fixed (6.4e-07).
# CONTROL, asserted red: BRAE_CONTROL_WEDGE_LAPLACIAN_MIXED=1, the mixed form: 8.4e-04 (2.1e-04 at step 1).
# BRAE_WEDGE_REPORT=1 reports the numbers without judging them.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=6e-6
REPORT=${BRAE_WEDGE_REPORT:-}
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
say()   # <text> <PASS|FAIL|INFO>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}

C=$W/W1
cp -r "$ST" "$C"
python3 - "$C" <<'EOF'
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
open(d + '/constant/dynamicMeshDict', 'w').write(
    'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      dynamicMeshDict;\n}\n\n'
    'dynamicFvMesh   staticFvMesh;\n')
sub(d + '/0/U', r'type\s+movingWallVelocity;\s*value\s+\$internalField;', 'type            fixedValue;\n        value           uniform (1 0 0);')
EOF
[ $? = 0 ] || { echo "FAIL: staging"; exit 1; }
( cd "$C" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }
grep -q 'type *wedge;' "$C/constant/polyMesh/boundary" || { echo "FAIL: the staged mesh has no wedge patch; the fixture's premise moved"; exit 1; }
cp -r "$C" "$C-of"
( cd "$C-of" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM"; tail -5 "$C-of/log"; exit 1; }

worst()   # <brae dir>: the worst entry over the three steps, "<rel> <time> <field> <entry>"
{
    python3 "$CMP" "$C-of" "$1" "$T" U p phi > "$1.cmp"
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

arm()   # <tag> [env...]: brae on a fresh copy, its worst entry against OpenFOAM
{
    local b=$C-$1
    shift
    rm -rf "$b"
    cp -r "$C" "$b"
    if ! ( cd "$b" && env "$@" timeout 1200 "$BIN" -case . > log 2>&1 ); then
        echo "RUN $(grep -v NOTICE "$b/log" | tail -1)"
        return
    fi
    worst "$b"
}

judge()   # <label> <"rel time field entry" | "RUN ..."> <hold|red>
{
    local label=$1 want=$3
    set -- $2
    if [ "$1" = RUN ]; then
        say "$label: brae runs" FAIL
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

judge "W1: movingCone's wedge on a static mesh, every entry of U, p, phi at $T" "$(arm br)" hold
judge "WEDGE_LAPLACIAN_MIXED: W1" "$(arm mixed BRAE_CONTROL_WEDGE_LAPLACIAN_MIXED=1)" red

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
