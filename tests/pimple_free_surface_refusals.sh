#!/usr/bin/env bash
# OpenFOAM's interface-tracking free surface is refused by name on pimpleFoam: the mesh and its two boundary conditions.
#
# WHAT IT HOLDS. freeSurfacePressure (pa + interfaceTrackingFvMesh::freeSurfacePressureJump) and freeSurfaceVelocity (its gradient
# freeSurfaceSnGradU) only forward to interfaceTrackingFvMesh, which moves a boundary-fitted free surface with the mesh on
# OpenFOAM's finite-area method (src/dynamicFaMesh, src/finiteArea). brae has neither. On another mesh OpenFOAM's error branch is
# an empty comment, so the two run as a plain fixedValue and a zero gradient with nothing said; brae refuses them by name, and the
# mesh too, rather than falling to its generic "unsupported" messages.
# ARMS:
#   A  pimpleFoam/laminar/sloshing2D as its blockMesh leaves it: refused naming interfaceTrackingFvMesh;
#   B  pimpleFoam/RAS/pitzDaily with p `freeSurfacePressure` on the outlet: refused naming it;
#   C  the same with U `freeSurfaceVelocity` on the outlet: refused naming it.
# Each arm greps the named message, so the generic refusals (what brae said before) fail it.
# Labels: fast. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: OpenFOAM not found at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
source "$OFBASHRC" > /dev/null 2>&1
set -u
SL=$FOAM_TUTORIALS/incompressible/pimpleFoam/laminar/sloshing2D
PD=$FOAM_TUTORIALS/incompressible/pimpleFoam/RAS/pitzDaily
[ -d "$SL" ] && [ -d "$PD" ] || { echo "SKIP: tutorials not found"; exit 77; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT
fail=0
say()   # <text> <PASS|FAIL>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}
refused()   # <label> <case> <text the refusal must carry>
{
    if ( cd "$2" && timeout 300 "$BIN" -case . > log 2>&1 ); then
        say "$1: refused (it ran)" FAIL
    elif grep -qF "$3" "$2/log"; then
        say "$1: refused by name" PASS
    else
        say "$1: refused by name (it stopped on: $(grep -v NOTICE "$2/log" | tail -1 | cut -c1-90))" FAIL
    fi
}

A=$W/sloshing2D
cp -r "$SL" "$A"
[ -d "$A/0.orig" ] && { rm -rf "$A/0"; cp -r "$A/0.orig" "$A/0"; }
grep -q 'interfaceTrackingFvMesh' "$A/constant/dynamicMeshDict" || { echo "FAIL: sloshing2D no longer names interfaceTrackingFvMesh"; exit 1; }
( cd "$A" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh on sloshing2D"; exit 1; }
refused "A: sloshing2D's interfaceTrackingFvMesh" "$A" "dynamicFvMesh 'interfaceTrackingFvMesh' is not implemented: OpenFOAM's interface tracking"

pitz()   # <dir> <field> <outlet entry>
{
    cp -r "$PD" "$1"
    python3 - "$1/0/$2" "$3" <<'EOF'
import re, sys
p, body = sys.argv[1], sys.argv[2]
s = open(p).read()
m = re.search(r'\n([ \t]*)outlet\s*\{[^}]*\}', s)
assert m
ind = m.group(1)
inner = ''.join('%s    %s\n' % (ind, l) for l in body.split('|'))
s = s[:m.start()] + '\n%soutlet\n%s{\n%s%s}' % (ind, ind, inner, ind) + s[m.end():]
open(p, 'w').write(s)
EOF
    [ $? = 0 ] || { echo "FAIL: staging $1"; exit 1; }
    ( cd "$1" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh $1"; exit 1; }
}
pitz "$W/B" p 'type            freeSurfacePressure;|pa              uniform 0;|value           uniform 0;'
refused "B: p freeSurfacePressure on pitzDaily's outlet" "$W/B" "uses freeSurfacePressure, OpenFOAM's interface-tracking free-surface condition"
pitz "$W/C" U 'type            freeSurfaceVelocity;|value           uniform (0 0 0);'
refused "C: U freeSurfaceVelocity on pitzDaily's outlet" "$W/C" "uses freeSurfaceVelocity, OpenFOAM's interface-tracking free-surface condition"

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
