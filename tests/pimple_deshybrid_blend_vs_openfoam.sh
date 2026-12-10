#!/usr/bin/env bash
# DEShybrid's blend in pimpleFoam's momentum equation against OpenFOAM v2412: the linear share in the matrix, on the internal
# faces and across a cyclic and a cyclicAMI pair.
#
# WHAT IT HOLDS. DEShybrid.H hands gaussConvectionScheme the weights
#     weights()    = (1 - bf)*linear.weights() + bf*linearUpwind.weights()    (linearUpwind's are upwind's, pos0(phi))
#     correction() = bf*linearUpwind.correction()                             (linear has none)
# with bf = fvc::interpolate(sigma), sigma the DES sensor per cell (calcBlendingFactor). fvm::div takes the weights into the
# matrix (lower = -weights*phi, upper = lower + phi) and the correction as an explicit source, on the internal faces and on
# a coupled patch alike (a coupled patch's weights are the scheme's too, bf there interpolated across the pair). brae
# assembled an upwind matrix and carried the whole blend explicitly, (1 - bf)*(linear - upwind) + bf*linearUpwind's
# correction, and took upwind weights with the whole linearUpwind correction on a pair's faces: the face values agree once
# the outer loop has converged, the matrix -- and with it rAU and HbyA -- does not. LUST had the same defect (its branch in
# DeviceSimpleSolver::solveMomentumPredictor).
# AND linearUpwind's correction across a cyclicAMI, which DEShybrid's share brings to every pair's faces: where the flux enters
# from the neighbour side OpenFOAM takes (Cf - pd - C[own]) & pGradVfNei (linearUpwind.C:232-235), the neighbour patch's deltas
# interpolated (cyclicAMIFvPatch::delta(), cyclicAMIFvPatch.C:157-210) dotted with the neighbour cells' gradients interpolated;
# brae interpolated the products, Sum_k w_k (grad[nbr_k] . d_k), one term only where the faces match one to one.
#
# THE CASES, built here, each six steps, written every step at 17 digits, every solve tight (1e-12, relTol 0), Euler, an LES
# model with `delta cubeRootVol` (deltaCoeff 2), and
#     div(phi,U)      Gauss DEShybrid linear linearUpwind grad(U) delta 0.65 1 <L0> <sigmaMin> <sigmaMax> 1;
#   M   pimpleFoam/laminar/movingCone on a static mesh (staticFvMesh), U from (0.5 0 0), the piston a noSlip wall,
#       laplacian and snGrad uncorrected; L0 0.028, the tutorials'
#   CYC a 2-D channel x in [0, 1], y in [0, 1], 20 x 16, nu 0.01, noSlip walls, its inlet and outlet a translational cyclic
#       pair, U from (1 + A s c, A s' s'', 0), A = 0.5, s = sin(2 pi x), c = sin(pi y), s' = cos(2 pi x), s'' = sin(pi y)
#       (tests/pimple_cn_coupled_ddtcorr_vs_openfoam.sh's channel); PIMPLE 1 x 2, one non-orthogonal corrector. L0 1: at the
#       tutorials' 0.028 the sensor's time scale L0/U0 holds it at 1 in every cell of this flow (OpenFOAM with the sensor
#       against OpenFOAM with the factor held at 1: 1.4e-13, Arrhenius 6230490)
#   AMI the same channel with a cyclicAMI pair whose sides do not match (the y-edges graded 4 at x = 0, 1 at x = 1)
# M and CYC run SpalartAllmarasDES (nuTilda 0 at the start and on the walls, nut nutUSpaldingWallFunction there,
# div(phi,nuTilda) Gauss limitedLinear 1); AMI runs Smagorinsky (nut calculated), because brae refuses the wall distance
# across a transformed cyclicAMI by name (cellWallDist) and Smagorinsky needs none.
# Each with the sensor as the tutorials write it (sigmaMin 0, sigmaMax 1) and with the factor held at 0 (sigmaMin = sigmaMax
# = 0: every face linear through DEShybrid, the case the matrix's share decides); M at 0.5 too.
#
# ARMS, every write, every entry of $FIELDS on the larger of its own and its field's internal scale, rel <= BM (M) or BC (CYC,
# AMI):
#   HS M, the sensor;  H0 M, factor 0;  HH M, factor 0.5
#   HC CYC, the sensor;  HC0 CYC, factor 0;  HA AMI, the sensor;  HA0 AMI, factor 0
#   LA AMI under `div(phi,U) Gauss linearUpwind grad(U)` (no DEShybrid): the interface's linearUpwind correction alone
# PREMISES, from OpenFOAM's own runs, each past 10 x its case's bound: on each case the factor held at 0 against the factor
# held at 1 (the weights matter there), and the sensor against the factor held at 1 and at 0 (the sensor is neither).
# CONTROLS, each a run that completes and must move its arm past 10 x its bound:
#   BRAE_CONTROL_DESHYBRID_DEFERRED=1                 every arm: the upwind matrix and the deferred blend,
#                                                     as before
#   BRAE_CONTROL_DESHYBRID_INTERFACE_LINEARUPWIND=1   HC, HC0, HA, HA0: the pair's faces upwind with the whole linearUpwind
#                                                     correction, as before, the internal faces blended
#   BRAE_CONTROL_AMI_LINEARUPWIND_PRODUCT=1           HA, LA: the interpolated products across the cyclicAMI, as before
# MEASURED (one GH200 on Arrhenius, OpenFOAM v2412 serial, job 6230735), every arm's worst entry: HS 1.5e-09, H0 1.5e-09,
# HH 1.9e-09 (all p); HC 2.0e-11, HC0 2.0e-11, HA 1.5e-10, HA0 5.8e-10, LA 3.4e-10 (all p). BM 2e-8 and BC 6e-9, ten times
# their worst, rounded up. Red: the premises 1.8e-02 to 4.1e-01; DESHYBRID_DEFERRED 7.3e-03 (HH) to 4.3e-01 (HA);
# DESHYBRID_INTERFACE_LINEARUPWIND 3.2e-02 (HC) to 1.2e-01 (HA); AMI_LINEARUPWIND_PRODUCT 2.1e-03 (HA), 8.5e-03 (LA).
# Develop fee91152 fails every arm: HS 3.5e-02, H0 1.2e-02, HH 7.3e-03, HC 9.9e-02, HC0 9.3e-02, HA 4.4e-01, HA0 2.3e-01,
# LA 8.5e-03.
# HAN, HAG: DEShybrid's nutLim on AMI, under the same bound BC (see `nutlim` below). CONTROL
# BRAE_CONTROL_DESHYBRID_NUTLIM_AS_WRITTEN=1 on HAN: the integer read as written (brae before: U 1.3e-02 off OpenFOAM on the
# private layer's DEShybrid steps arm, nutLim written 10).
# BRAE_DHB_BOUND=report prints every figure and judges none (how the bound is measured); BRAE_DHB_KEEP keeps the work.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
# M's arms and the channels' (CYC, AMI): see MEASURED above
BM=${BRAE_DHB_BOUND:-2e-8}
BC=${BRAE_DHB_BOUND:-6e-9}
FIELDS='U p phi nut nuTilda'
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
TUT=${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}
ST=$TUT/incompressible/pimpleFoam/laminar/movingCone
[ -d "$ST/system" ] || { echo "SKIP: no movingCone tutorial at $ST"; exit 77; }
W=${BRAE_DHB_KEEP:-$(mktemp -d)}
[ -n "${BRAE_DHB_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
rm -rf "${W:?}"/*
mkdir -p "$W"
fail=0
say() { printf '  %-104s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
le() { python3 -c "import sys; sys.exit(0 if float('$1') <= float('$2') else 1)"; }
gt() { python3 -c "import sys; sys.exit(0 if float('$1') > float('$2') else 1)"; }
tlist() { (cd "$1" && ls -d [0-9]* 2> /dev/null | grep -vx 0 | sort -g | paste -sd,); }
ofrun() { ( cd "$1" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM in $1"; tail -5 "$1/log"; exit 1; }; }
brrun()   # <case> [VAR=value ...]: 0 when it ran
{
    local d=$1
    shift
    ( cd "$d" && env "$@" timeout 1200 "$BIN" -case . > log 2>&1 )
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
judge()   # <label> <bound> <reference case> <case>
{
    local w
    w=$(worst "$3" "$4" "$(tlist "$3")" "$FIELDS")
    if [ "$2" = report ]; then say "$1 (worst $w)" INFO; return; fi
    le "${w%% *}" "$2" && say "$1 within $2 (worst $w)" PASS || say "$1 within $2 (worst $w)" FAIL
}
red()   # <label> <bound> <reference case> <case>: a control or premise must move its arm past 10 x the bound
{
    local w
    w=$(worst "$3" "$4" "$(tlist "$3")" "U p phi")
    if [ "$2" = report ]; then say "$1 (worst $w)" INFO; return; fi
    gt "${w%% *}" "$(python3 -c "print(10*float('$2'))")" && say "$1 red: worst $w, above 10 x $2" PASS \
        || say "$1 red: worst $w, not above 10 x $2" FAIL
}
hdr() { printf 'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       %s;\n    object      %s;\n}\n\n' "$1" "$2"; }
# <case> <sigmaMin> <sigmaMax>: DEShybrid's factor bounds in the case's div(phi,U)
factor()
{
    sed -i -E "s/(DEShybrid linear linearUpwind grad\(U\) delta 0\.65 1 [0-9.]+) [0-9.]+ [0-9.]+ 1;/\1 $2 $3 1;/" "$1/system/fvSchemes"
    grep -q -E "delta 0\.65 1 [0-9.]+ $2 $3 1;" "$1/system/fvSchemes" || { echo "FAIL: setting DEShybrid's factor in $1"; exit 1; }
}
# <case> <LES model> <L0>: the model with cubeRootVol 2; nut 0 (nutUSpaldingWallFunction on the walls under SpalartAllmarasDES,
# calculated under Smagorinsky; the pair's and the geometric patches' own types); under SpalartAllmarasDES nuTilda 0 (0 on the
# walls, inletOutlet where U is pressureInletOutletVelocity), its scheme, its wall distance and a tight solve; DEShybrid on U
# with that L0, and the library OpenFOAM loads it from
des()
{
    { hdr dictionary turbulenceProperties; cat <<EOF
simulationType  LES;

LES
{
    LESModel        $2;
    turbulence      on;
    printCoeffs     on;
    delta           cubeRootVol;
    cubeRootVolCoeffs
    {
        deltaCoeff      2;
    }
}
EOF
    } > "$1/constant/turbulenceProperties"
    python3 - "$1" "$2" "$3" <<'EOF' || { echo "FAIL: staging DEShybrid in $1"; exit 1; }
import re
import sys
c = sys.argv[1]
model = sys.argv[2]
L0 = sys.argv[3]
sa = model == 'SpalartAllmarasDES'
assert sa or model == 'Smagorinsky', model
u = open(c + '/0/U').read()
bf = u[u.index('boundaryField'):]
names = re.findall(r'(?m)^    ([A-Za-z0-9_]+)\s*\n\s*\{\s*\n\s*type\s+([A-Za-z]+);', bf)
assert names, 'no patches read from 0/U'
bnd = open(c + '/constant/polyMesh/boundary').read()
walls = set(re.findall(r'(?m)^    ([A-Za-z0-9_]+)\s*\n\s*\{\s*\n\s*type\s+wall;', bnd))
assert walls, 'no wall patch'
geometric = ('wedge', 'empty', 'cyclic', 'cyclicAMI', 'symmetryPlane', 'symmetry')
def write(name, entries):
    out = []
    for n, t in names:
        out.append('    %s\n    {\n%s\n    }' % (n, entries(n, t)))
    open(c + '/0/' + name, 'w').write(
        'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       volScalarField;\n    object      %s;\n}\n\n'
        'dimensions      [0 2 -1 0 0 0 0];\n\ninternalField   uniform 0;\n\nboundaryField\n{\n%s\n}\n' % (name, '\n'.join(out)))
def nut(n, t):
    if t in geometric:
        return '        type            %s;' % t
    if n in walls and sa:
        return '        type            nutUSpaldingWallFunction;\n        value           uniform 0;'
    return '        type            calculated;\n        value           uniform 0;'
def nuTilda(n, t):
    if t in geometric:
        return '        type            %s;' % t
    if t == 'pressureInletOutletVelocity':
        return '        type            inletOutlet;\n        inletValue      uniform 0;\n        value           uniform 0;'
    return '        type            fixedValue;\n        value           uniform 0;'
write('nut', nut)
if sa:
    write('nuTilda', nuTilda)
fs = c + '/system/fvSchemes'
s = open(fs).read()
entry = 'div(phi,U)      Gauss DEShybrid linear linearUpwind grad(U) delta 0.65 1 %s 0 1 1;' % L0
if sa:
    entry += '\n    div(phi,nuTilda) Gauss limitedLinear 1;'
s, k = re.subn(r'div\(phi,U\)\s+Gauss linear;', entry, s)
assert k == 1, 'div(phi,U) Gauss linear not found'
if sa:
    s += '\nwallDist\n{\n    method          meshWave;\n}\n'
open(fs, 'w').write(s)
cd = c + '/system/controlDict'
d = open(cd).read()
assert 'libs' not in d
open(cd, 'w').write(d + '\nlibs            (turbulenceModelSchemes);   // DEShybrid\n')
if not sa:
    sys.exit(0)
fv = c + '/system/fvSolution'
t = open(fv).read()
i = t.index('{', t.index('solvers')) + 1
blk = ('\n    nuTilda\n    {\n        solver          smoothSolver;\n        smoother        symGaussSeidel;\n'
       '        tolerance       1e-12;\n        relTol          0;\n        maxIter         5000;\n    }\n'
       '    nuTildaFinal\n    {\n        $nuTilda;\n    }\n')
open(fv, 'w').write(t[:i] + blk + t[i:])
EOF
}

# ---- M: movingCone on a static mesh ---------------------------------------------------------------------------------------
M=$W/m
cp -r "$ST" "$M"
python3 - "$M" <<'EOF' || { echo "FAIL: staging movingCone"; exit 1; }
import re
import sys
c = sys.argv[1]
p = c + '/system/controlDict'
s = open(p).read()
if '\nfunctions' in s:
    i = s.index('\nfunctions')
    j = s.index('{', i)
    d = 0
    for k in range(j, len(s)):
        d += {'{': 1, '}': -1}.get(s[k], 0)
        if d == 0:
            break
    s = s[:i] + s[k + 1:]
for key, v in (('startFrom', 'startTime'), ('startTime', '0'), ('endTime', '3e-05'), ('writeControl', 'timeStep'),
               ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17'), ('timePrecision', '10'),
               ('adjustTimeStep', 'no')):
    s, k = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', s)
    if k == 0:
        s += '\n%s %s;\n' % (key.ljust(15), v)
open(p, 'w').write(s)
f = c + '/system/fvSolution'
t = open(f).read()
i = t.index('solvers')
j = t.index('PIMPLE')
blk = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', t[i:j])
blk = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', blk)
blk = re.sub(r'(\bsolver\s+[^;]+;)', r'\g<1>\n        maxIter         5000;', blk)
open(f, 'w').write(t[:i] + blk + t[j:])
f = c + '/system/fvSchemes'
t = open(f).read()
t, k = re.subn(r'(ddtSchemes\s*\{[^}]*?\bdefault\s+)[^;]+;', r'\g<1>Euler;', t)
assert k == 1
t, k = re.subn(r'(laplacianSchemes\s*\{[^}]*?\bdefault\s+)Gauss linear corrected;', r'\g<1>Gauss linear uncorrected;', t)
assert k == 1
t, k = re.subn(r'(snGradSchemes\s*\{[^}]*?\bdefault\s+)corrected;', r'\g<1>uncorrected;', t)
assert k == 1
open(f, 'w').write(t)
open(c + '/constant/dynamicMeshDict', 'w').write(
    'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      dynamicMeshDict;\n}\n\n'
    'dynamicFvMesh   staticFvMesh;\n')
u = c + '/0/U'
t = open(u).read()
t, k = re.subn(r'(?m)^internalField\s.*;', 'internalField   uniform (0.5 0 0);', t)
assert k == 1
t, k = re.subn(r'movingWallVelocity;', 'noSlip;', t)
assert k == 1
open(u, 'w').write(t)
EOF
( cd "$M" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: meshing movingCone"; tail -3 "$M/log.blockMesh"; exit 1; }
des "$M" SpalartAllmarasDES 0.028

# ---- CYC, AMI: the channel ------------------------------------------------------------------------------------------------
mkchan()   # <dir> <cyclic|cyclicAMI> <LES model>
{
    local c=$1 pair=$2 model=$3 grading
    mkdir -p "$c/system" "$c/constant" "$c/0"
    [ "$pair" = cyclic ] && grading='1 1 1 1  1 1 1 1  1 1 1 1' || grading='1 1 1 1  4 1 1 4  1 1 1 1'
    { hdr dictionary blockMeshDict; cat <<EOF
scale 1;
vertices ( (0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 0.1) (1 0 0.1) (1 1 0.1) (0 1 0.1) );
blocks ( hex (0 1 2 3 4 5 6 7) (20 16 1) edgeGrading ($grading) );
boundary
(
    inlet
    {
        type $pair;
        neighbourPatch outlet;
        transform translational;
        separationVector (1 0 0);
        faces ( (0 4 7 3) );
    }
    outlet
    {
        type $pair;
        neighbourPatch inlet;
        transform translational;
        separationVector (-1 0 0);
        faces ( (1 2 6 5) );
    }
    walls { type wall; faces ( (0 1 5 4) (3 7 6 2) ); }
    frontAndBack { type empty; faces ( (0 3 2 1) (4 5 6 7) ); }
);
EOF
    } > "$c/system/blockMeshDict"
    { hdr dictionary controlDict; cat <<'EOF'
application     pimpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         0.06;
deltaT          0.01;
writeControl    timeStep;
writeInterval   1;
writeFormat     ascii;
writePrecision  17;
timePrecision   18;
adjustTimeStep  no;
EOF
    } > "$c/system/controlDict"
    { hdr dictionary fvSchemes; cat <<'EOF'
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) Gauss linear; div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
EOF
    } > "$c/system/fvSchemes"
    { hdr dictionary fvSolution; cat <<'EOF'
solvers
{
    "(p|pFinal)" { solver PCG; preconditioner DIC; tolerance 1e-12; relTol 0; maxIter 5000; }
    "(U|UFinal)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0; maxIter 5000; }
}
PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 1; pRefCell 0; pRefValue 0; }
EOF
    } > "$c/system/fvSolution"
    { hdr dictionary transportProperties; printf 'transportModel  Newtonian;\nnu              0.01;\n'; } > "$c/constant/transportProperties"
    { hdr volVectorField U; printf 'dimensions      [0 1 -1 0 0 0 0];\n\ninternalField   uniform (1 0 0);\n\nboundaryField\n{\n    inlet\n    {\n        type            %s;\n    }\n    outlet\n    {\n        type            %s;\n    }\n    walls\n    {\n        type            noSlip;\n    }\n    frontAndBack\n    {\n        type            empty;\n    }\n}\n' "$pair" "$pair"; } > "$c/0/U"
    { hdr volScalarField p; printf 'dimensions      [0 2 -2 0 0 0 0];\n\ninternalField   uniform 0;\n\nboundaryField\n{\n    inlet\n    {\n        type            %s;\n    }\n    outlet\n    {\n        type            %s;\n    }\n    walls\n    {\n        type            zeroGradient;\n    }\n    frontAndBack\n    {\n        type            empty;\n    }\n}\n' "$pair" "$pair"; } > "$c/0/p"
    ( cd "$c" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: meshing $c"; tail -5 "$c/log.blockMesh"; exit 1; }
    grep -q 'separationVector' "$c/constant/polyMesh/boundary" || { echo "FAIL: $c's boundary file has no separationVector"; exit 1; }
    # the starting U on the cell centres OpenFOAM computes (see the header)
    ( cd "$c" && postProcess -func writeCellCentres -time 0 > log.centres 2>&1 ) \
        || { echo "FAIL: cell centres of $c"; tail -5 "$c/log.centres"; exit 1; }
    python3 - "$c/0" <<'PY' || { echo "FAIL: the starting U of $c"; exit 1; }
import math
import re
import sys
d = sys.argv[1]
s = open(d + '/C').read()
body = s[s.index('internalField'):]
n = int(re.search(r'nonuniform\s+List<vector>\s+(\d+)', body).group(1))
pts = re.findall(r'\(([-+0-9.eE]+) ([-+0-9.eE]+) ([-+0-9.eE]+)\)', body)[:n]
assert len(pts) == n
a = 0.5
rows = []
for x, y, _ in pts:
    x = float(x)
    y = float(y)
    ux = 1 + a*math.sin(2*math.pi*x)*math.sin(math.pi*y)
    uy = a*math.cos(2*math.pi*x)*math.sin(math.pi*y)
    rows.append('(%.17g %.17g 0)' % (ux, uy))
u = open(d + '/U').read()
old = 'internalField   uniform (1 0 0);'
assert u.count(old) == 1
u = u.replace(old, 'internalField   nonuniform List<vector>\n%d\n(\n%s\n)\n;' % (n, '\n'.join(rows)))
open(d + '/U', 'w').write(u)
PY
    rm -f "$c/0/C" "$c/0/Cx" "$c/0/Cy" "$c/0/Cz"
    des "$c" "$model" 1
}
mkchan "$W/cyc" cyclic SpalartAllmarasDES
mkchan "$W/ami" cyclicAMI Smagorinsky

# ---- the variants, OpenFOAM's runs and the premises ----------------------------------------------------------------------
variant()   # <base> <name> <sigmaMin> <sigmaMax>
{
    rm -rf "$W/$2"
    cp -r "$1" "$W/$2"
    factor "$W/$2" "$3" "$4"
}
variant "$M" hs 0 1
variant "$M" h0 0 0
variant "$M" hh 0.5 0.5
variant "$M" h1 1 1
variant "$W/cyc" hc 0 1
variant "$W/cyc" hc0 0 0
variant "$W/cyc" hc1 1 1
variant "$W/ami" ha 0 1
variant "$W/ami" ha0 0 0
variant "$W/ami" ha1 1 1
# HAN, HAG: the sensor with DEShybrid's optional seventh number, nutLim (the GAM extension above 1), on AMI, whose Smagorinsky nut
# is not zero where the flow shears (M's and CYC's SpalartAllmarasDES nut stays 0 from nuTilda 0, where nutLim changes nothing).
# Written `10`, an integer: OpenFOAM v2412 reads it with readScalarOrDefault, whose token::scalarToken() on an integer token is a
# parse error that does not stop the run, and 0 (scalar.C:43-58, tokenI.H:698-711): the extension off, as without the number.
# Written `10.0`: the extension on
nutlim()   # <variant> <nutLim as written>
{
    sed -i -E "s/(DEShybrid linear linearUpwind grad\(U\) delta 0\.65 1 [0-9.]+ 0 1 1);/\1 $2;/" "$W/$1/system/fvSchemes"
    grep -q -E "delta 0\.65 1 [0-9.]+ 0 1 1 $2;" "$W/$1/system/fvSchemes" || { echo "FAIL: setting nutLim in $1"; exit 1; }
}
variant "$W/ami" han 0 1
nutlim han 10
variant "$W/ami" hag 0 1
nutlim hag 10.0
rm -rf "$W/la"
cp -r "$W/ami" "$W/la"
sed -i -E 's/div\(phi,U\) +Gauss DEShybrid [^;]*;/div(phi,U)      Gauss linearUpwind grad(U);/' "$W/la/system/fvSchemes"
grep -q 'div(phi,U)      Gauss linearUpwind grad(U);' "$W/la/system/fvSchemes" || { echo "FAIL: staging LA"; exit 1; }
for v in hs h0 hh h1 hc hc0 hc1 ha ha0 ha1 han hag la; do
    cp -r "$W/$v" "$W/$v.of"
    ofrun "$W/$v.of" &
done
wait
for v in hs h0 hh h1 hc hc0 hc1 ha ha0 ha1 han hag la; do
    [ "$(tlist "$W/$v.of" | tr ',' '\n' | grep -c .)" -eq 6 ] || { echo "FAIL: OpenFOAM wrote $(tlist "$W/$v.of") in $v, not six steps"; exit 1; }
done
red "premise: OpenFOAM on M, the factor held at 0 against 1" "$BM" "$W/h1.of" "$W/h0.of"
red "premise: OpenFOAM on M, the sensor against the factor held at 1" "$BM" "$W/h1.of" "$W/hs.of"
red "premise: OpenFOAM on M, the sensor against the factor held at 0" "$BM" "$W/h0.of" "$W/hs.of"
red "premise: OpenFOAM on CYC, the factor held at 0 against 1" "$BC" "$W/hc1.of" "$W/hc0.of"
red "premise: OpenFOAM on CYC, the sensor against the factor held at 1" "$BC" "$W/hc1.of" "$W/hc.of"
red "premise: OpenFOAM on CYC, the sensor against the factor held at 0" "$BC" "$W/hc0.of" "$W/hc.of"
red "premise: OpenFOAM on AMI, the factor held at 0 against 1" "$BC" "$W/ha1.of" "$W/ha0.of"
red "premise: OpenFOAM on AMI, the sensor against the factor held at 1" "$BC" "$W/ha1.of" "$W/ha.of"
red "premise: OpenFOAM on AMI, the sensor against the factor held at 0" "$BC" "$W/ha0.of" "$W/ha.of"
red "premise: OpenFOAM on AMI, nutLim 10.0 against none (the GAM extension moves the sensor)" "$BC" "$W/ha.of" "$W/hag.of"
judge "premise: OpenFOAM on AMI, nutLim written 10 against none (read as 0)" "$BC" "$W/ha.of" "$W/han.of"

# ---- the arms -------------------------------------------------------------------------------------------------------------
arm()   # <label> <bound> <variant> [control ...]: brae against OpenFOAM, then each control red
{
    local lab=$1 bnd=$2 v=$3 ctl
    shift 3
    cp -r "$W/$v" "$W/$v.b"
    brrun "$W/$v.b" || say "$lab: brae runs ($(grep -v NOTICE "$W/$v.b/log" | tail -1 | cut -c1-120))" FAIL
    judge "$lab: brae against OpenFOAM, six steps" "$bnd" "$W/$v.of" "$W/$v.b"
    for ctl in "$@"; do
        rm -rf "$W/$v.$ctl"
        cp -r "$W/$v" "$W/$v.$ctl"
        brrun "$W/$v.$ctl" "BRAE_CONTROL_$ctl=1" \
            || say "$lab, control $ctl: brae runs ($(grep -v NOTICE "$W/$v.$ctl/log" | tail -1 | cut -c1-100))" FAIL
        red "control $ctl on $lab" "$bnd" "$W/$v.of" "$W/$v.$ctl"
    done
}
arm "HS: M, the sensor" "$BM" hs DESHYBRID_DEFERRED
arm "H0: M, the factor held at 0" "$BM" h0 DESHYBRID_DEFERRED
arm "HH: M, the factor held at 0.5" "$BM" hh DESHYBRID_DEFERRED
arm "HC: CYC, the sensor" "$BC" hc DESHYBRID_DEFERRED DESHYBRID_INTERFACE_LINEARUPWIND
arm "HC0: CYC, the factor held at 0" "$BC" hc0 DESHYBRID_DEFERRED DESHYBRID_INTERFACE_LINEARUPWIND
arm "HA: AMI, the sensor" "$BC" ha DESHYBRID_DEFERRED DESHYBRID_INTERFACE_LINEARUPWIND AMI_LINEARUPWIND_PRODUCT
arm "HA0: AMI, the factor held at 0" "$BC" ha0 DESHYBRID_DEFERRED DESHYBRID_INTERFACE_LINEARUPWIND
arm "LA: AMI, Gauss linearUpwind grad(U)" "$BC" la AMI_LINEARUPWIND_PRODUCT
arm "HAN: AMI, the sensor, nutLim written 10" "$BC" han DESHYBRID_NUTLIM_AS_WRITTEN
arm "HAG: AMI, the sensor, nutLim 10.0" "$BC" hag

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
