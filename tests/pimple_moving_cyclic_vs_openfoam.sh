#!/usr/bin/env bash
# pimpleFoam on a moving mesh with a cyclic pair, under Euler, backward and CrankNicolson, on its device driver, against
# OpenFOAM v2412.
#
# WHAT IT HOLDS. On a moving mesh pimpleFoam carries the face velocity Uf: phi = Sf & Uf after the move, then
# correctUf's Uf = interpolate(U) + n*(phi/magSf - (n & interpolate(U))), and fvc::ddtCorr(U, phi, Uf) reads Sf & Uf.oldTime()
# (EulerDdtScheme::fvcDdtUfCorr) and backward's Uf.oldTime().oldTime() too (backwardDdtScheme::fvcDdtUfCorr), on every face, a
# cyclic's included; CrankNicolson's reads Uf's own DDt0Field, ddtCorrDdt0(Uf) = rDtCoef0*(Uf_0 - Uf_0_0) - offCentre(itself)
# (CrankNicolsonDdtScheme.C:1199-1258), the pair's patch values among it. What brae did otherwise on a pair:
#   - interpolate(U) on a rotational pair takes the neighbour's vector turned by forwardT (cyclicFvPatchField::
#     patchNeighbourField, cyclicFvPatchField.C:131-160); brae interpolated each component alone;
#   - fvMesh::movePoints recomputes a pair's areas, weights, deltas and transform (cyclicPolyPatch::movePoints ->
#     calcTransforms, cyclicPolyPatch.C:1001-1009); brae kept the start's. The transform is calcTransforms' own formula about
#     the boundary file's rotationCentre and rotationAxis, which do not move: a rotation about that axis keeps it, a
#     translation moves it;
#   - backward's old-old level on the pair: brae refused it by name;
#   - CrankNicolson's ddtCorrDdt0(Uf) on the pair: brae refused it by name. It is written with the pair's values and read
#     back at a restart (a coupled fvsPatchField reads `value` MUST_READ, coupledFvsPatchField.H:89); a write without them is
#     refused by name;
#   - pEqn.H:13-18 adjusts phiHbyA between fvc::makeRelative and fvc::makeAbsolute when p needs a reference; brae adjusted
#     the absolute flux, and a moving wall's absolute flux the non-coupled patches do not balance stopped it by name;
#   - the non-orthogonal correction interpolates grad(p) across the pair from patchNeighbourField(), which on a rotational
#     pair turns the neighbour's gradient by forwardT (surfaceInterpolationScheme.C:284-291, fvPatchFieldNew.C:57-63);
#     brae took it unturned. A pair whose transform is an exact mirror has no correction vector there, so only tsec sees it.
#
# THE CASES, built here; every wall movingWallVelocity (the domain is closed), pcorr solved tight, six steps of 0.01, every
# step written at 17 digits:
#   chan  a 2-D channel x, y in [0, 1] at 20 x 16, laminar (nu 0.01), inlet and outlet a translational cyclic, U a
#         perturbation of (1 0 0) periodic in x; moved whole along x (solidBody oscillatingLinearMotion, amplitude 0.05,
#         omega 30): the pair's areas and transform do not change
#   sec   validation/cyclicWedge's 30-degree annular sector (r 1 to 2, axis z, rotational cyclic sides) at 24 x 12, a swirl
#         periodic over the sector, nu 0.01; rotated whole about its own axis (rotatingMotion, omega 1): the pair's areas turn,
#         its transform holds
#   tsec  the same sector moved whole along x (oscillatingLinearMotion, amplitude 0.005, omega 30): its areas hold,
#         OpenFOAM's transform moves with the faces against the fixed rotationCentre, and the walls' absolute fluxes do not
#         cancel (the two sides' areas are not opposite)
#
# ARMS, every write, every entry of U p phi Uf meshPhi on the larger of its own and its field's internal scale:
#   P   premises, per case: OpenFOAM moving against OpenFOAM static (U p), and OpenFOAM's backward against its Euler, each past
#       10 x BOUND
#   E   Euler: brae against OpenFOAM within BOUND;  B  backward: the same
#   C9  CrankNicolson 0.9: brae against OpenFOAM within CNBOUND, ddtCorrDdt0(Uf) and meshPhiCN_0 compared too;  C1  CrankNicolson
#       1: the same
#   R   sec and tsec, backward: brae from its own third write against OpenFOAM from its own, within BOUND
#   O   the same: OpenFOAM from brae's third write against OpenFOAM from its own, within BOUND
#   RC, OC  sec and tsec: R and O under CrankNicolson 0.9, within CNBOUND
#   RF  sec: brae's third CrankNicolson write with ddtCorrDdt0(Uf)'s cyclic values taken out, refused by name before anything
#       is written
# CONTROLS, each past 10 x its arm's bound on the arm it witnesses:
#   BRAE_CONTROL_ROTATIONAL_PAIR_UF_UNROTATED=1 (interpolate(U) per component on the pair) on sec E
#   BRAE_CONTROL_MOVING_CYCLIC_GEOMETRY_STALE=1 (the start's areas, weights, deltas and transform) on sec E and tsec E
#   BRAE_CONTROL_MOVING_CYCLIC_TRANSFORM_BUILDER=1 (the moved faces' transform by brae's start-up formula) on tsec E
#   BRAE_CONTROL_MOVING_PAIR_OLDOLD_AGED=1 (the pair's old-old flux aged as a value, not formed on the moved areas) on sec B
#   BRAE_CONTROL_ROTATIONAL_PAIR_GRAD_UNROTATED=1 (a scalar's neighbour gradient unturned on the pair) on tsec E
#   BRAE_CONTROL_PEQN_ADJUSTPHI_ABSOLUTE=1 (pEqn's adjustPhi on the absolute flux, as before) on tsec E: stopped by name
#   BRAE_CONTROL_BACKWARD_MOVING_CYCLIC_REFUSED=1 (backward refused by name across the pair, as before) on chan B: refused
#   BRAE_CONTROL_CN_MOVING_PAIR_DUFDT0_ZERO=1 (the pair's ddtCorrDdt0(Uf) held zero) on chan C9 and sec C9
#   BRAE_CONTROL_CN_CYCLIC_PAIR_OMITTED=1 (CrankNicolson's term on the pair omitted) on chan C9
#   BRAE_CONTROL_CN_RESTART_PAIR_DUFDT0_ZERO=1 (the pair's ddtCorrDdt0(Uf) read as zero) on sec RC
#   BRAE_CONTROL_CN_MOVING_CYCLIC_REFUSED=1 (CrankNicolson refused by name across the moving pair, as before) on chan C9
# MEASURED (Arrhenius 6262143, GH200, at d0a46c28): E/B chan 2.3e-11/4.1e-11; E/B/R/O sec 2.3e-11/6.4e-11/6.4e-11/1.7e-11;
# E/B/R/O tsec 2.4e-12/2.4e-12/2.4e-12/2.4e-13. BOUND 7e-10 is 10x the worst (6.42e-11), rounded up. Premises 1.2 (chan),
# 1.9 (sec), 1.9 (tsec) at the least; controls: UF_UNROTATED 9.7, GEOMETRY_STALE 3.5e-2 (sec) and 2.5e-3 (tsec),
# TRANSFORM_BUILDER 2.3e-3, OLDOLD_AGED 1.1e-2, GRAD_UNROTATED 1.9e-4 (before the fixes: tsec 1.9e-4, 6261614; sec p 9.7 and
# 3.5e-2; a stop on tsec). CrankNicolson (Arrhenius 6265932, at 87b9c511): C9/C1 chan 1.5e-11/4.1e-11, sec 1.7e-10/1.1e-10,
# tsec 6.6e-12/8.0e-12; RC/OC sec 1.7e-10/2.5e-10, tsec 6.6e-12/3.1e-12; CNBOUND 3e-9 is 10x the worst (2.51e-10), rounded up;
# develop refused every one by name. Premises 11 (chan), 2.9 (sec), 2.2 (tsec); controls DUFDT0_ZERO 1.8e-1 (chan) and 7.6e-1
# (sec), CN_CYCLIC_PAIR_OMITTED 7.1e-2, RESTART_PAIR_DUFDT0_ZERO 1.8. BRAE_MCY_BOUND=report prints every figure and judges none
# (how the bounds are measured); BRAE_MCY_KEEP keeps the work directory. Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_MCY_BOUND:-7e-10}
CNBOUND=${BRAE_MCY_CNBOUND:-3e-9}
FIELDS='U p phi Uf meshPhi'
CNFIELDS="$FIELDS ddtCorrDdt0(Uf) meshPhiCN_0"
CREF_SEC=''
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_MCY_KEEP:-$(mktemp -d)}
[ -n "${BRAE_MCY_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
rm -rf "${W:?}"/*
mkdir -p "$W"
fail=0
say() { printf '  %-108s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
le() { python3 -c "import sys; sys.exit(0 if float('$1') <= float('$2') else 1)"; }
gt() { python3 -c "import sys; sys.exit(0 if float('$1') > float('$2') else 1)"; }
tlist() { (cd "$1" && ls -d [0-9]* 2> /dev/null | grep -vx 0 | sort -g | paste -sd,); }

ofrun() { ( cd "$1" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM in $1"; tail -5 "$1/log"; exit 1; }; }
brrun()   # <case> [VAR=value ...]: 0 when it ran
{
    local d=$1
    shift
    ( cd "$d" && env "$@" timeout 600 "$BIN" -case . > log 2>&1 )
}
# "<rel> <time> <field> <entry>", the worst entry of <fields> at <times>, a patch's on the larger of its own and its field's
# internal scale; inf when an entry is on one side only or nothing was compared, a field written by neither run skipped
worst()   # <reference case> <case> <times> <fields>
{
    python3 "$CMP" "$1" "$2" "$3" $4 | python3 -c "
import sys
lines = [l for l in sys.stdin if l.strip() and not l.startswith('MAX') and 'missing: reference False other False' not in l]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
worst = (float('inf'), '-', '-', '-') if len(rows) != len(lines) or not rows else (0.0, '-', '-', '-')
if len(rows) != len(lines):
    bad = [l for l in lines if ' rel ' not in l][0].split()
    worst = (float('inf'), bad[0], bad[1], ' '.join(bad[2:]))
for r in rows:
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[2] != 'internal':
        sc = max(sc, internal.get((r[0], r[1]), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    if rel > worst[0]:
        worst = (rel, r[0], r[1], r[2])
print('%.3e %s %s %s' % worst)"
}
judge()   # <label> <reference case> <case> [fields] [bound, BOUND by default]
{
    local w b=${5:-$BOUND}
    w=$(worst "$2" "$3" "$(tlist "$2")" "${4:-$FIELDS}")
    if [ "$BOUND" = report ]; then say "$1 (worst $w)" INFO; return; fi
    le "${w%% *}" "$b" && say "$1 within $b (worst $w)" PASS || say "$1 within $b (worst $w)" FAIL
}
red()   # <label> <reference case> <case> [fields] [the arm's bound]: a control or premise must move its arm past 10 x it
{
    local w b=${5:-$BOUND}
    w=$(worst "$2" "$3" "$(tlist "$2")" "${4:-$FIELDS}")
    if [ "$BOUND" = report ]; then say "$1 (worst $w)" INFO; return; fi
    gt "${w%% *}" "$(python3 -c "print(10*float('$b'))")" && say "$1 red: worst $w, above 10 x $b" PASS \
        || say "$1 red: worst $w, not above 10 x $b" FAIL
}
hdr() { printf 'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       %s;\n    object      %s;\n}\n\n' "$1" "$2"; }
ddt()   # <case> <scheme>
{
    sed -i -E "s/ddtSchemes \{ default [^;]+; \}/ddtSchemes { default $2; }/" "$1/system/fvSchemes"
    grep -q "ddtSchemes { default $2; }" "$1/system/fvSchemes" || { echo "FAIL: setting $2 in $1"; exit 1; }
}

# ---- chan: the channel ----------------------------------------------------------------------------------------------------
C=$W/chan
mkdir -p "$C/system" "$C/constant" "$C/0"
{ hdr dictionary blockMeshDict; cat <<'EOF'
scale 1;
vertices ( (0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 0.1) (1 0 0.1) (1 1 0.1) (0 1 0.1) );
blocks ( hex (0 1 2 3 4 5 6 7) (20 16 1) simpleGrading (1 1 1) );
boundary
(
    inlet
    {
        type cyclic;
        neighbourPatch outlet;
        transform translational;
        separationVector (1 0 0);
        faces ( (0 4 7 3) );
    }
    outlet
    {
        type cyclic;
        neighbourPatch inlet;
        transform translational;
        separationVector (-1 0 0);
        faces ( (1 2 6 5) );
    }
    walls { type wall; faces ( (0 1 5 4) (3 7 6 2) ); }
    frontAndBack { type empty; faces ( (0 3 2 1) (4 5 6 7) ); }
);
EOF
} > "$C/system/blockMeshDict"
{ hdr dictionary fvSolution; cat <<'EOF'
solvers
{
    "(p|pFinal)" { solver PCG; preconditioner DIC; tolerance 1e-12; relTol 0; maxIter 5000; }
    "(U|UFinal)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0; maxIter 5000; }
}
PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 1; pRefCell 0; pRefValue 0; }
EOF
} > "$C/system/fvSolution"
{ hdr volVectorField U; printf 'dimensions      [0 1 -1 0 0 0 0];\ninternalField   uniform (1 0 0);\nboundaryField\n{\n    "(inlet|outlet)" { type cyclic; value uniform (1 0 0); }\n    walls { type noSlip; }\n    frontAndBack { type empty; }\n}\n'; } > "$C/0/U"
{ hdr volScalarField p; printf 'dimensions      [0 2 -2 0 0 0 0];\ninternalField   uniform 0;\nboundaryField\n{\n    "(inlet|outlet)" { type cyclic; value uniform 0; }\n    walls { type zeroGradient; }\n    frontAndBack { type empty; }\n}\n'; } > "$C/0/p"

# ---- sec: the sector ------------------------------------------------------------------------------------------------------
S=$W/sec
mkdir -p "$S/system" "$S/constant" "$S/0"
sed -E 's/\(8 6 1\)/(24 12 1)/' "$ROOT/validation/cyclicWedge/system/blockMeshDict" > "$S/system/blockMeshDict"
grep -q '(24 12 1)' "$S/system/blockMeshDict" || { echo "FAIL: cyclicWedge's blockMeshDict no longer says (8 6 1)"; exit 1; }
grep -q 'transform rotational' "$S/system/blockMeshDict" || { echo "FAIL: cyclicWedge's sides are no longer rotational"; exit 1; }
{ hdr dictionary fvSolution; cat <<'EOF'
solvers
{
    "p|pFinal"
    {
        solver          PCG;
        preconditioner  DIC;
        tolerance       1e-13;
        relTol          0;
        maxIter         5000;
    }
    "U|UFinal"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-13;
        relTol          0;
        maxIter         5000;
    }
}
PIMPLE
{
    momentumPredictor yes;
    nOuterCorrectors 1;
    nCorrectors     2;
    nNonOrthogonalCorrectors 0;
    pRefCell        0;
    pRefValue       0;
}
EOF
} > "$S/system/fvSolution"
{ hdr volScalarField p; cat <<'EOF'
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    side1           { type cyclic; }
    side2           { type cyclic; }
    inner           { type zeroGradient; }
    outer           { type zeroGradient; }
    frontAndBack    { type empty; }
}
EOF
} > "$S/0/p"
{ hdr volVectorField U; cat <<'EOF'
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{
    side1           { type cyclic; }
    side2           { type cyclic; }
    inner           { type noSlip; }
    outer           { type noSlip; }
    frontAndBack    { type empty; }
}
EOF
} > "$S/0/U"

# ---- what the two share: controls, schemes, transport, the mesh, the starting U --------------------------------------------
for c in "$C" "$S"; do
    { hdr dictionary controlDict; cat <<'EOF'
application     pimpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         0.06;
deltaT          0.01;
writeControl    timeStep;
writeInterval   1;
purgeWrite      0;
writeFormat     ascii;
writePrecision  17;
writeCompression off;
timeFormat      general;
timePrecision   10;
runTimeModifiable false;
EOF
    } > "$c/system/controlDict"
    { hdr dictionary fvSchemes; cat <<'EOF'
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default         none;
    div(phi,U)      Gauss linear;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
EOF
    } > "$c/system/fvSchemes"
    { hdr dictionary transportProperties; printf 'transportModel  Newtonian;\nnu              0.01;\n'; } > "$c/constant/transportProperties"
    { hdr dictionary turbulenceProperties; printf 'simulationType  laminar;\n'; } > "$c/constant/turbulenceProperties"
    ( cd "$c" && blockMesh > log.blockMesh 2>&1 && postProcess -func writeCellCentres -time 0 > log.centres 2>&1 ) \
        || { echo "FAIL: meshing $c"; tail -3 "$c"/log.*; exit 1; }
done
python3 - "$C" "$S" <<'EOF' || { echo "FAIL: writing the starting U"; exit 1; }
import math
import re
import sys


def centres(c):
    t = open(c + '/0/C').read()
    i = t.index('internalField')
    n = int(re.search(r'nonuniform List<vector>\s*(\d+)', t[i:]).group(1))
    body = t[t.index('(', t.index(str(n), i)) + 1:]
    pts = re.findall(r'\(([^()]+)\)', body)[:n]
    assert len(pts) == n
    return [tuple(float(v) for v in p.split()) for p in pts]


def put(c, old, rows):
    u = open(c + '/0/U').read()
    assert u.count(old) == 1
    u = u.replace(old, 'internalField   nonuniform List<vector>\n%d\n(\n%s\n)\n;' % (len(rows), '\n'.join(rows)))
    open(c + '/0/U', 'w').write(u)


# the channel: (1 + A s c, A s' s'', 0), A 0.5, periodic in x
rows = []
for x, y, _ in centres(sys.argv[1]):
    ux = 1 + 0.5*math.sin(2*math.pi*x)*math.sin(math.pi*y)
    uy = 0.5*math.cos(2*math.pi*x)*math.sin(math.pi*y)
    rows.append('(%.17g %.17g 0)' % (ux, uy))
put(sys.argv[1], 'internalField   uniform (1 0 0);', rows)
# the sector: a swirl periodic over it, f(r) ((1 + 0.3 sin 12t) e_t + 0.3 cos 12t e_r), f(r) = sin(pi (r - 1))
rows = []
for x, y, _ in centres(sys.argv[2]):
    r = math.hypot(x, y)
    th = math.atan2(y, x)
    f = math.sin(math.pi*(r - 1.0))
    ut = f*(1.0 + 0.3*math.sin(12.0*th))
    ur = f*0.3*math.cos(12.0*th)
    rows.append('(%.17g %.17g 0)' % (ur*math.cos(th) - ut*math.sin(th), ur*math.sin(th) + ut*math.cos(th)))
put(sys.argv[2], 'internalField   uniform (0 0 0);', rows)
EOF
rm -f "$C"/0/C* "$S"/0/C* "$S"/0/V
cp -r "$S" "$W/tsec"

# ---- the motions ---------------------------------------------------------------------------------------------------------
# <case> <function> <coeffs>: the whole mesh one cellZone under a solid body's motion, the walls moving with it, pcorr solved
moving()
{
    local c=$1
    { hdr dictionary dynamicMeshDict; cat <<EOF
dynamicFvMesh   dynamicMotionSolverFvMesh;
motionSolverLibs (fvMotionSolvers);
motionSolver    solidBody;
solidBodyCoeffs
{
    cellZone        all;
    solidBodyMotionFunction $2;
    $2Coeffs
    {
$3
    }
}
EOF
    } > "$c/constant/dynamicMeshDict"
    { hdr dictionary topoSetDict; printf 'actions\n(\n    { name all; type cellZoneSet; action new; source boxToCell; box (-9 -9 -9) (9 9 9); }\n);\n'; } \
        > "$c/system/topoSetDict"
    ( cd "$c" && topoSet > log.topoSet 2>&1 ) || { echo "FAIL: topoSet on $c"; tail -3 "$c/log.topoSet"; exit 1; }
    python3 - "$c" <<'PY' || { echo "FAIL: moving walls / pcorr in $c"; exit 1; }
import re
import sys
c = sys.argv[1]
u = open(c + '/0/U').read()
u2, n = re.subn(r'\{ *type +noSlip; *\}', '{ type movingWallVelocity; value uniform (0 0 0); }', u)
assert n >= 1, 'no noSlip wall'
open(c + '/0/U', 'w').write(u2)
s = open(c + '/system/fvSolution').read()
i = s.index('solvers')
j = s.index('{', i)
add = '\n    "(pcorr|pcorrFinal)" { solver PCG; preconditioner DIC; tolerance 1e-13; relTol 0; maxIter 5000; }'
open(c + '/system/fvSolution', 'w').write(s[:j + 1] + add + s[j + 1:])
PY
}
# the premise's static copy, before the motion goes in
for X in chan sec tsec; do
    cp -r "$W/$X" "$W/of_${X}_static"
done
LIN='        amplitude       (0.05 0 0);
        omega           30;'
moving "$W/chan" oscillatingLinearMotion "$LIN"
moving "$W/sec" rotatingMotion '        origin          (0 0 0);
        axis            (0 0 1);
        omega           1;'
moving "$W/tsec" oscillatingLinearMotion '        amplitude       (0.005 0 0);
        omega           30;'
for X in chan sec tsec; do
    moving "$W/of_${X}_static" rotatingMotion '        origin          (0 0 0);
        axis            (0 0 1);
        omega           0;'
    rm -f "$W/of_${X}_static/constant/dynamicMeshDict"
done
echo "  chan: $(grep -m1 nCells "$C/log.blockMesh" | tr -s ' '), sec and tsec: $(grep -m1 nCells "$S/log.blockMesh" | tr -s ' ')"

# ---- restarts ------------------------------------------------------------------------------------------------------------
# <staged case> <run> <time> <out>: the staged case with <run>'s write at <time>, started from it
seed()
{
    rm -rf "$4"
    cp -r "$1" "$4"
    # a missing write must not leave a case that starts from 0 (OpenFOAM's run from 0 is its own restart, bit for bit)
    [ -d "$2/$3" ] || { echo "FAIL: no write $3 in $2 to restart from"; exit 1; }
    cp -r "$2/$3" "$4/"
    sed -i -E 's/^(startFrom[[:space:]]+)[^;]+;/\1latestTime;/' "$4/system/controlDict"
    grep -q '^startFrom *latestTime;' "$4/system/controlDict" || { echo "FAIL: setting startFrom in $4"; exit 1; }
}
after()   # <run> <time>: a directory holding the run's writes after <time>
{
    local d=$1.after t
    rm -rf "$d"
    mkdir -p "$d"
    for t in $(tlist "$1" | tr ',' ' '); do
        python3 -c "import sys; sys.exit(0 if float('$t') > float('$2') else 1)" && cp -r "$1/$t" "$d/"
    done
    echo "$d"
}

# ---- the arms ------------------------------------------------------------------------------------------------------------
for X in chan sec tsec; do
    echo "== $X"
    ofrun "$W/of_${X}_static"
    cp -r "$W/$X" "$W/of_${X}_e"
    ofrun "$W/of_${X}_e"
    red "P $X: OpenFOAM's Euler moving against static (U p)" "$W/of_${X}_static" "$W/of_${X}_e" 'U p'
    cp -r "$W/$X" "$W/${X}_b"
    ddt "$W/${X}_b" backward
    cp -r "$W/${X}_b" "$W/of_${X}_b"
    ofrun "$W/of_${X}_b"
    red "P $X: OpenFOAM's backward against its Euler, moving" "$W/of_${X}_e" "$W/of_${X}_b"
    cp -r "$W/$X" "$W/br_${X}_e"
    brrun "$W/br_${X}_e" || say "E $X: brae runs Euler ($(grep -v NOTICE "$W/br_${X}_e/log" | tail -1 | cut -c1-90))" FAIL
    judge "E $X: Euler, brae against OpenFOAM, six steps" "$W/of_${X}_e" "$W/br_${X}_e"
    cp -r "$W/${X}_b" "$W/br_${X}_b"
    brrun "$W/br_${X}_b" || say "B $X: brae runs backward ($(grep -v NOTICE "$W/br_${X}_b/log" | tail -1 | cut -c1-90))" FAIL
    judge "B $X: backward, brae against OpenFOAM, six steps" "$W/of_${X}_b" "$W/br_${X}_b"
    for oc in 0.9 1; do
        tag=c${oc/./}
        cp -r "$W/$X" "$W/${X}_$tag"
        ddt "$W/${X}_$tag" "CrankNicolson $oc"
        cp -r "$W/${X}_$tag" "$W/of_${X}_$tag"
        ofrun "$W/of_${X}_$tag"
        [ "$oc" = 0.9 ] && red "P $X: OpenFOAM's CrankNicolson 0.9 against its Euler, moving" "$W/of_${X}_e" "$W/of_${X}_$tag" \
            "$FIELDS" "$CNBOUND"
        cp -r "$W/${X}_$tag" "$W/br_${X}_$tag"
        brrun "$W/br_${X}_$tag" \
            || say "C$oc $X: brae runs CrankNicolson $oc ($(grep -v NOTICE "$W/br_${X}_$tag/log" | tail -1 | cut -c1-80))" FAIL
        judge "C$oc $X: CrankNicolson $oc, brae against OpenFOAM, six steps" "$W/of_${X}_$tag" "$W/br_${X}_$tag" "$CNFIELDS" \
            "$CNBOUND"
    done
    [ "$X" = chan ] && continue
    T3=$(tlist "$W/of_${X}_b" | cut -d, -f3)
    if [ "$T3" != "$(tlist "$W/br_${X}_b" | cut -d, -f3)" ]
    then
        say "R, O $X: brae's third write '$(tlist "$W/br_${X}_b" | cut -d, -f3)', OpenFOAM's $T3 (no restart to judge)" FAIL
        continue
    fi
    seed "$W/${X}_b" "$W/of_${X}_b" "$T3" "$W/of_${X}_br"
    ofrun "$W/of_${X}_br"
    OREF=$(after "$W/of_${X}_br" "$T3")
    seed "$W/${X}_b" "$W/br_${X}_b" "$T3" "$W/br_${X}_br"
    brrun "$W/br_${X}_br" || say "R $X: brae restarts ($(grep -v NOTICE "$W/br_${X}_br/log" | tail -1 | cut -c1-90))" FAIL
    judge "R $X: backward, brae from its own write $T3 against OpenFOAM from its own" "$OREF" "$(after "$W/br_${X}_br" "$T3")"
    seed "$W/${X}_b" "$W/br_${X}_b" "$T3" "$W/of_${X}_bo"
    ofrun "$W/of_${X}_bo"
    judge "O $X: backward, OpenFOAM from brae's write $T3 against OpenFOAM from its own" "$OREF" "$(after "$W/of_${X}_bo" "$T3")"
    # ...and under CrankNicolson 0.9, whose writes carry its DDt0Fields
    if [ "$T3" != "$(tlist "$W/br_${X}_c09" | cut -d, -f3)" ] || [ "$T3" != "$(tlist "$W/of_${X}_c09" | cut -d, -f3)" ]
    then
        say "RC, OC $X: the CrankNicolson runs' third writes are not $T3 (no restart to judge)" FAIL
        continue
    fi
    seed "$W/${X}_c09" "$W/of_${X}_c09" "$T3" "$W/of_${X}_cr"
    ofrun "$W/of_${X}_cr"
    CREF=$(after "$W/of_${X}_cr" "$T3")
    [ "$X" = sec ] && CREF_SEC=$CREF
    seed "$W/${X}_c09" "$W/br_${X}_c09" "$T3" "$W/br_${X}_cr"
    brrun "$W/br_${X}_cr" || say "RC $X: brae restarts ($(grep -v NOTICE "$W/br_${X}_cr/log" | tail -1 | cut -c1-90))" FAIL
    judge "RC $X: CrankNicolson 0.9, brae from its own write $T3 against OpenFOAM from its own" "$CREF" \
        "$(after "$W/br_${X}_cr" "$T3")" "$CNFIELDS" "$CNBOUND"
    seed "$W/${X}_c09" "$W/br_${X}_c09" "$T3" "$W/of_${X}_co"
    ofrun "$W/of_${X}_co"
    judge "OC $X: CrankNicolson 0.9, OpenFOAM from brae's write $T3 against OpenFOAM from its own" "$CREF" \
        "$(after "$W/of_${X}_co" "$T3")" "$CNFIELDS" "$CNBOUND"
done

# ---- the controls --------------------------------------------------------------------------------------------------------
ctl()   # <case> <e|b|c09> <control>
{
    local d="$W/k_$1_$2_$3" src="$W/$1"
    [ "$2" != e ] && src="$W/$1_$2"
    cp -r "$src" "$d"
    brrun "$d" "BRAE_CONTROL_$3=1" || { say "control $3 on $1 $2: brae runs ($(grep -v NOTICE "$d/log" | tail -1 | cut -c1-80))" FAIL; return; }
    local b=$BOUND
    [ "$2" = c09 ] && b=$CNBOUND
    red "control $3 on $(echo "$2" | tr ebc EBC) $1" "$W/of_$1_$2" "$d" "$FIELDS" "$b"
}
ctl sec e ROTATIONAL_PAIR_UF_UNROTATED
ctl sec e MOVING_CYCLIC_GEOMETRY_STALE
ctl tsec e MOVING_CYCLIC_GEOMETRY_STALE
ctl tsec e MOVING_CYCLIC_TRANSFORM_BUILDER
ctl sec b MOVING_PAIR_OLDOLD_AGED
ctl tsec e ROTATIONAL_PAIR_GRAD_UNROTATED
ctl chan c09 CN_MOVING_PAIR_DUFDT0_ZERO
ctl sec c09 CN_MOVING_PAIR_DUFDT0_ZERO
ctl chan c09 CN_CYCLIC_PAIR_OMITTED
T3=$(tlist "$W/of_sec_c09" | cut -d, -f3)
# against OpenFOAM's restart, which RC sec made: without it the control has nothing to be red against
if [ -z "$CREF_SEC" ] || [ -z "$(tlist "$CREF_SEC")" ]
then
    say "control CN_RESTART_PAIR_DUFDT0_ZERO on RC sec: OpenFOAM's restart is missing (no reference)" FAIL
else
    seed "$W/sec_c09" "$W/br_sec_c09" "$T3" "$W/k_sec_cr_zero"
    if brrun "$W/k_sec_cr_zero" BRAE_CONTROL_CN_RESTART_PAIR_DUFDT0_ZERO=1
    then
        red "control CN_RESTART_PAIR_DUFDT0_ZERO on RC sec" "$CREF_SEC" "$(after "$W/k_sec_cr_zero" "$T3")" "$FIELDS" "$CNBOUND"
    else
        say "control CN_RESTART_PAIR_DUFDT0_ZERO on RC sec: brae runs ($(grep -v NOTICE "$W/k_sec_cr_zero/log" | tail -1 | cut -c1-80))" FAIL
    fi
fi
# RF: the same restart with the pair's values taken out of ddtCorrDdt0(Uf), as brae wrote it before they were carried
seed "$W/sec_c09" "$W/br_sec_c09" "$T3" "$W/rf_sec"
python3 - "$W/rf_sec/$T3/ddtCorrDdt0(Uf)" <<'EOF'
import re, sys
t = open(sys.argv[1]).read()
n = 0
for side in ('side1', 'side2'):
    pat = re.compile(r'(\n    ' + side + r'\n    \{\n        type +cyclic;\n)        value +(uniform [^;]*|nonuniform List<vector>.*?\n\)\s*);\n', re.S)
    t, k = pat.subn(r'\1', t)
    n += k
assert n == 2, n
open(sys.argv[1], 'w').write(t)
EOF
[ $? = 0 ] || { echo "FAIL: taking the pair's values out of ddtCorrDdt0(Uf)"; exit 1; }
RFREFUSAL="ddtCorrDdt0(Uf) carries no value on the cyclic patch"
if brrun "$W/rf_sec"
then
    say "RF sec: a CrankNicolson restart without the pair's ddtCorrDdt0(Uf) refused by name (it ran)" FAIL
elif grep -q -F "$RFREFUSAL" "$W/rf_sec/log" && [ "$(tlist "$W/rf_sec")" = "$T3" ]
then
    say "RF sec: a CrankNicolson restart without the pair's ddtCorrDdt0(Uf) refused by name, nothing written" PASS
else
    say "RF sec: a CrankNicolson restart without the pair's ddtCorrDdt0(Uf) refused by name ($(grep -v NOTICE "$W/rf_sec/log" | tail -1 | cut -c1-80))" FAIL
fi
ADJUST='continuity error cannot be removed by adjusting'
cp -r "$W/tsec" "$W/k_tsec_adjust"
if brrun "$W/k_tsec_adjust" BRAE_CONTROL_PEQN_ADJUSTPHI_ABSOLUTE=1
then
    red "control PEQN_ADJUSTPHI_ABSOLUTE on E tsec" "$W/of_tsec_e" "$W/k_tsec_adjust"
elif grep -q "$ADJUST" "$W/k_tsec_adjust/log"
then
    say "control PEQN_ADJUSTPHI_ABSOLUTE on E tsec: stopped by name (\"$ADJUST\")" PASS
else
    say "control PEQN_ADJUSTPHI_ABSOLUTE on E tsec: stopped ($(grep -v NOTICE "$W/k_tsec_adjust/log" | tail -1 | cut -c1-80))" FAIL
fi
REFUSAL='across a cyclic pair on a moving mesh'
cp -r "$W/chan_b" "$W/k_chan_refused"
if brrun "$W/k_chan_refused" BRAE_CONTROL_BACKWARD_MOVING_CYCLIC_REFUSED=1
then
    say "control BACKWARD_MOVING_CYCLIC_REFUSED on B chan: refused by name (it ran)" FAIL
elif grep -q "$REFUSAL" "$W/k_chan_refused/log"
then
    say "control BACKWARD_MOVING_CYCLIC_REFUSED on B chan: refused by name" PASS
else
    say "control BACKWARD_MOVING_CYCLIC_REFUSED on B chan: refused by name ($(grep -v NOTICE "$W/k_chan_refused/log" | tail -1 | cut -c1-80))" FAIL
fi
CNREFUSAL='under CrankNicolson on a moving mesh with a cyclic'
cp -r "$W/chan_c09" "$W/k_chan_cn_refused"
if brrun "$W/k_chan_cn_refused" BRAE_CONTROL_CN_MOVING_CYCLIC_REFUSED=1
then
    say "control CN_MOVING_CYCLIC_REFUSED on C9 chan: refused by name (it ran)" FAIL
elif grep -q "$CNREFUSAL" "$W/k_chan_cn_refused/log"
then
    say "control CN_MOVING_CYCLIC_REFUSED on C9 chan: refused by name" PASS
else
    say "control CN_MOVING_CYCLIC_REFUSED on C9 chan: refused by name ($(grep -v NOTICE "$W/k_chan_cn_refused/log" | tail -1 | cut -c1-80))" FAIL
fi

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
