#!/usr/bin/env bash
# brae_pimpleFoam refuses by name a moving mesh's dynamicMeshDict updateControl it does not port, where it used to never move
# the mesh and say nothing.
#
# WHAT IT HOLDS. dynamicFvMesh::controlledUpdate gates every update on timeControl (prefix `update`; timeControl.C:40-52 names
# none, always, timeStep, writeTime/outputTime, runTime, adjustable/adjustableRunTime, clockTime, cpuTime, onEnd). The driver
# moved the mesh under `always` and `timeStep` only, and any other word made the step's test false on every step: the mesh
# stayed where it started, with nothing said (found by the private port of #160). Now:
#   R1-R2  clockTime and cpuTime on movingCone: refused by name before the first step (they fire on the machine's elapsed
#          time); the other controls run since the update controls were ported (pimple_mesh_update_controls_vs_openfoam);
#   R8     `timeStep` with updateInterval 2.5: refused (OpenFOAM reads the interval as a label and stops on it);
#   P1     `timeStep` with updateInterval 1: runs, and the cone moves (a pair, so the refusal is the control's word);
#   CONTROL BRAE_CONTROL_UPDATE_CONTROL_UNCHECKED=1 on runTime: runs, and its points at the last write are
#          constant/polyMesh's -- the mesh never moved, the defect this refusal replaces.
# The default without updateControl (timeStep, not always) is held against OpenFOAM by pimple_mesh_update_interval_vs_openfoam,
# arm I4.
# THE FIXTURE: pimpleFoam/laminar/movingCone (velocityComponentLaplacian), every laplacian and snGrad `uncorrected` (the shipped
# mix is refused by name), two steps written at each, ASCII.
# Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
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
command -v blockMesh > /dev/null 2>&1 || { echo "SKIP: blockMesh not on the PATH"; exit 77; }
ST=$FOAM_TUTORIALS/incompressible/pimpleFoam/laminar/movingCone
[ -d "$ST" ] || { echo "SKIP: no movingCone tutorial"; exit 77; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT
fail=0
say()   # <text> <PASS|FAIL>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}

C=$W/case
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
for key, v in (('endTime', '1e-05'), ('writeInterval', '1'), ('writeFormat', 'ascii'), ('timePrecision', '8')):
    c, n = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', c)
    assert n == 1, key
open(p, 'w').write(c)
fs = d + '/system/fvSchemes'
sub(fs, r'(laplacianSchemes\s*\{\s*default\s+)Gauss linear corrected;', r'\1Gauss linear uncorrected;')
sub(fs, r'(snGradSchemes\s*\{\s*default\s+)corrected;', r'\1uncorrected;')
EOF
[ $? = 0 ] || { echo "FAIL: staging"; exit 1; }
( cd "$C" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }

variant()   # <dir> <updateControl> <updateInterval>: the staged case with those two entries
{
    rm -rf "$1"
    cp -r "$C" "$1"
    printf '\nupdateControl   %s;\nupdateInterval  %s;\n' "$2" "$3" >> "$1/constant/dynamicMeshDict"
}

refused()   # <label> <case> <text the refusal carries>
{
    if ( cd "$2" && timeout 600 "$BIN" -case . > log 2>&1 ); then
        say "$1: refused (it ran)" FAIL
    elif grep -qF -- "$3" "$2/log"; then
        say "$1: refused by name" PASS
    else
        say "$1: refused by name (it stopped on: $(grep -v NOTICE "$2/log" | tail -1 | cut -c1-80))" FAIL
    fi
}

ran()   # <label> <case> [env...]
{
    local label=$1 c=$2
    shift 2
    ( cd "$c" && env "$@" timeout 600 "$BIN" -case . > log 2>&1 ) && [ -f "$c/1e-05/polyMesh/points" ] && say "$label: runs" PASS \
        || say "$label: runs ($(grep -v NOTICE "$c/log" | tail -1 | cut -c1-80))" FAIL
}

# 0 when the points at the last write are constant/polyMesh's at the write's precision: blockMesh wrote constant's at 10
# significant digits (-0.007466666667), brae writes at the case's writePrecision (6: -0.00746667), so each coordinate is held
# within half a unit in its last written digit. Measured (Arrhenius 6139489): the unmoved mesh differs by 4.8e-09 at most, all
# rounding; one step of the cone's motion moves points by 5e-06.
unmoved()   # <case>
{
    python3 - "$1" <<'EOF'
import re, sys
d = sys.argv[1]
def pts(p):
    s = open(p).read()
    s = s[s.index('}', s.index('FoamFile')):]
    return [tuple(map(float, x.split())) for x in re.findall(r'\(([-0-9.eE+ ]+)\)', s)]
m = re.search(r'(?m)^writePrecision\s+([0-9]+);', open(d + '/system/controlDict').read())
prec = int(m.group(1)) if m else 6
half = 0.5 * 10.0 ** (1 - prec)
a, b = pts(d + '/constant/polyMesh/points'), pts(d + '/1e-05/polyMesh/points')
same = len(a) == len(b) and all(abs(p[i] - q[i]) <= half * abs(p[i]) for p, q in zip(a, b) for i in range(3))
sys.exit(0 if same else 1)
EOF
}

n=1
for ctrl in clockTime cpuTime; do
    variant "$W/r$n" "$ctrl" 5e-06
    refused "R$n: updateControl $ctrl on a moving mesh" "$W/r$n" "updateControl $ctrl: fires on the machine's elapsed time"
    n=$((n + 1))
done
variant "$W/r8" timeStep 2.5
refused "R8: updateControl timeStep with updateInterval 2.5" "$W/r8" "is not a whole number"

variant "$W/p1" timeStep 1
ran "P1: updateControl timeStep, updateInterval 1" "$W/p1"
unmoved "$W/p1" && say "P1: ...and the cone moved" FAIL || say "P1: ...and the cone moved" PASS

variant "$W/ctl" runTime 5e-06
ran "control UPDATE_CONTROL_UNCHECKED on runTime (no refusal, as before)" "$W/ctl" BRAE_CONTROL_UPDATE_CONTROL_UNCHECKED=1
unmoved "$W/ctl" && say "control: ...and its mesh never moved (the defect the refusal replaces)" PASS \
    || say "control: ...and its mesh never moved (the defect the refusal replaces)" FAIL

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
