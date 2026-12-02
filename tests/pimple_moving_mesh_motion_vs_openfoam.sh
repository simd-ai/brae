#!/usr/bin/env bash
# pimpleFoam's velocityComponentLaplacian mesh motion against OpenFOAM v2412: pimpleFoam/laminar/movingCone.
#
# WHAT IT HOLDS, step by step: the moved points against OpenFOAM's <t>/polyMesh/points, meshPhi against <t>/meshPhi, and the
# wall distance after the last move against OpenFOAM's on that mesh (checkMesh -writeFields '(wallDistance)'). brae's are its
# stage dumps (BRAE_DUMP_STAGE): stage_points_{x,y,z}_<n> and stage_meshPhi_<n> at the n-th move, stage_y_moved at the last.
# Two defects, each with its control:
#   - the motion was the driver's own copy, which solved cellMotionUx at a fixed 1e-9 whatever fvSolution said and did not
#     snap the wedge's points; it is now the shared port of OpenFOAM's solver (VelocityComponentLaplacianFvMotionSolver).
#     CONTROL BRAE_CONTROL_VCL_MOTION_OWN=1;
#   - the patches' geometry (face centres, normals, deltaCoeffs) stayed the start's after every move, which the next motion
#     solve and the wall distance read; it is rebuilt after each move, as fvMesh::movePoints does. CONTROL
#     BRAE_CONTROL_MOVING_PATCHES_STALE=1 (exact at the first move, which reads the start's mesh anyway).
# THE FIXTURE, the tutorial as its Allrun meshes it (blockMesh), with each change said here:
#   - kOmegaSST (k 3.75e-3, omega 37.5; wall functions on both walls, inletOutlet on `left`, zeroGradient on the far field;
#     wallDist meshWave), so the wall distance is computed on the moved mesh;
#   - every laplacian and snGrad `uncorrected` (the shipped case mixes `corrected` with cellMotionU's `uncorrected`, which
#     this driver refuses by name);
#   - three steps at the tutorial's deltaT 5e-6, ASCII at writePrecision 17, timePrecision 8, the function objects removed;
#     every solve tight (tolerance 1e-12, relTol 0).
# BOUNDS, a decade above the worst measured (Arrhenius 6037211): points 1e-11 of the step's displacement (5.2e-18 of 5e-6),
# meshPhi 5e-12 of its scale (5.3e-13), the wall distance 5e-13 per cell (4.9e-14). MEASURED under the controls: the old
# copy 1.9e-03 (meshPhi, step 1); stale patches 8.6e-04 (points, step 2), 3.6e-04 (y per cell).
# The flow on this case is NOT held here: it is an open gap of its own (U 2.1e-03 over three steps with this motion).
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
B_PTS=1e-11
B_PHI=5e-12
B_Y=5e-13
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
fail=0
say()   # <text> <PASS|FAIL|INFO>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}

stage()   # <dir> <lam|sst>
{
    local d=$1
    cp -r "$ST" "$d"
    if [ -d "$d/0.orig" ]; then
        rm -rf "$d/0"
        cp -r "$d/0.orig" "$d/0"
    fi
    python3 - "$d" "$2" <<'EOF'
import re, sys
d, arm = sys.argv[1], sys.argv[2]
def sub(path, pat, rep, flags=re.M):
    s = open(path).read()
    s2, n = re.subn(pat, rep, s, flags=flags)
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
if arm != 'sst':
    sys.exit(0)
sub(fs, r'(\n\s*div\(phi,U\)\s+Gauss linear;)', r'\1\n    div(phi,k)      Gauss upwind;\n    div(phi,omega)  Gauss upwind;')
open(fs, 'a').write('\nwallDist\n{\n    method          meshWave;\n}\n')
sub(fv, r'(\n    cellMotionUx\n)', r'''
    "(k|omega)"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-12;
        relTol          0;
        maxIter         5000;
    }

    "(k|omega)Final"
    {
        $k;
    }
\1''')
open(d + '/constant/turbulenceProperties', 'w').write(
    'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      turbulenceProperties;\n}\n\n'
    'simulationType  RAS;\n\nRAS\n{\n    RASModel        kOmegaSST;\n    turbulence      on;\n    printCoeffs     on;\n}\n')
def field(name, dims, internal, walls, left):
    def entry(p, kv):
        return '    %s\n    {\n%s    }\n' % (p, ''.join('        %s %s;\n' % (k.ljust(15), v) for k, v in kv))
    body = ''.join(entry(p, walls) for p in ('movingWall', 'fixedWall'))
    for p in ('farFieldMoving', 'farField'):
        body += entry(p, [('type', 'calculated'), ('value', 'uniform 0')] if name == 'nut' else [('type', 'zeroGradient')])
    body += entry('left', left)
    body += entry('axis', [('type', 'empty')])
    body += ''.join(entry(p, [('type', 'wedge')]) for p in ('back', 'front'))
    open(d + '/0/' + name, 'w').write(
        'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       volScalarField;\n    object      %s;\n}\n\n'
        'dimensions      %s;\n\ninternalField   uniform %s;\n\nboundaryField\n{\n%s}\n' % (name, dims, internal, body))
field('k', '[0 2 -2 0 0 0 0]', '3.75e-3', [('type', 'kqRWallFunction'), ('value', '$internalField')],
      [('type', 'inletOutlet'), ('inletValue', '$internalField'), ('value', '$internalField')])
field('omega', '[0 0 -1 0 0 0 0]', '37.5', [('type', 'omegaWallFunction'), ('value', '$internalField')],
      [('type', 'inletOutlet'), ('inletValue', '$internalField'), ('value', '$internalField')])
field('nut', '[0 2 -1 0 0 0 0]', '0', [('type', 'nutkWallFunction'), ('value', 'uniform 0')],
      [('type', 'calculated'), ('value', 'uniform 0')])
EOF
    [ $? = 0 ] || { echo "FAIL: staging $d"; exit 1; }
    ( cd "$d" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh $d"; exit 1; }
}

C=$W/S1
stage "$C" sst
cp -r "$C" "$C-of"
( cd "$C-of" && pimpleFoam > log 2>&1 && checkMesh -writeFields '(wallDistance)' -time 1.5e-05 > log.cm 2>&1 ) \
    || { echo "FAIL: OpenFOAM"; tail -5 "$C-of/log"; exit 1; }

motion()   # <tag> [env...]: brae's motion against OpenFOAM's, "<points rel> <meshPhi rel> <y per cell>" (worst over the steps)
{
    local b=$C-$1
    shift
    rm -rf "$b"
    cp -r "$C" "$b"
    mkdir -p "$b/stage"
    ( cd "$b" && env "$@" BRAE_DUMP_STAGE="$b/stage" timeout 1200 "$BIN" -case . > log 2>&1 ) || { echo "RUN"; return; }
    python3 - "$C-of" "$b/stage" "$C/constant/polyMesh" <<'EOF'
import re, sys
of, st, pm = sys.argv[1:4]
def pts(path):
    s = open(path).read()
    s = s[s.index('}', s.index('FoamFile')):]
    return [tuple(map(float, x.split())) for x in re.findall(r'\(([-0-9.eE+ ]+)\)', s)]
def st1(n):
    return [float(x) for x in open(st + '/' + n).read().split('\n')[1:] if x.strip()]
def internal(path):
    s = open(path).read()
    i = s.index('internalField')
    j = s.index('(', i)
    e = s.index(')', j)
    return [float(x) for x in s[j + 1:e].split()]
prev = pts(pm + '/points')
wp = wf = 0.0
for k, t in enumerate(('5e-06', '1e-05', '1.5e-05'), 1):
    a = pts(of + '/' + t + '/polyMesh/points')
    b = [st1('stage_points_%s_%d' % (c, k)) for c in 'xyz']
    if len(b[0]) != len(a):
        print('inf inf inf')
        sys.exit(0)
    d = max(max(abs(a[i][c] - b[c][i]) for c in range(3)) for i in range(len(a)))
    disp = max(max(abs(a[i][c] - prev[i][c]) for c in range(3)) for i in range(len(a)))
    mo = internal(of + '/' + t + '/meshPhi')
    mb = st1('stage_meshPhi_%d' % k)
    wp = max(wp, d / disp)
    wf = max(wf, max(abs(mo[q] - mb[q]) for q in range(len(mo))) / max(abs(x) for x in mo))
    prev = a
yo = internal(of + '/1.5e-05/wallDistance')
yb = st1('stage_y_moved')
wy = max(abs(yo[q] - yb[q]) / abs(yo[q]) for q in range(len(yo)) if yo[q] != 0)
print('%.3e %.3e %.3e' % (wp, wf, wy))
EOF
}

check()   # <label> <"pts phi y" | RUN> <hold|red>
{
    local label=$1 want=$3
    set -- $2
    if [ "$1" = RUN ]; then
        say "$label: brae runs" FAIL
        return
    fi
    local txt="points $1 of the step's displacement, meshPhi $2 of its scale, y $3 per cell"
    if [ "$want" = hold ]; then
        python3 -c "import sys; sys.exit(0 if float('$1') <= $B_PTS and float('$2') <= $B_PHI and float('$3') <= $B_Y else 1)" \
            && say "$label within $B_PTS / $B_PHI / $B_Y ($txt)" PASS || say "$label within $B_PTS / $B_PHI / $B_Y ($txt)" FAIL
    else
        python3 -c "import sys; sys.exit(0 if float('$1') > $B_PTS or float('$2') > $B_PHI or float('$3') > $B_Y else 1)" \
            && say "control $label goes red ($txt)" PASS || say "control $label goes red ($txt)" FAIL
    fi
}

check "M1: movingCone's motion over three steps against OpenFOAM's" "$(motion br)" hold
check "VCL_MOTION_OWN: M1" "$(motion own BRAE_CONTROL_VCL_MOTION_OWN=1)" red
check "MOVING_PATCHES_STALE: M1" "$(motion stale BRAE_CONTROL_MOVING_PATCHES_STALE=1)" red

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
