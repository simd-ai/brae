#!/usr/bin/env bash
# A scalar's gradient across a rotational pair, cyclic and cyclicAMI, on pimpleFoam's device driver, against OpenFOAM v2412.
#
# WHAT IT HOLDS. A laplacian's explicit non-orthogonal correction interpolates grad(f) across a coupled face from
# patchNeighbourField() (surfaceInterpolationScheme.C:284-291). A gradient's patch field on a cyclic or a cyclicAMI is the
# patch's own (fvPatchFieldNew.C:57-63), and on a rotational pair its patchNeighbourField turns the neighbour's vector by
# forwardT: the cyclic's cell by cell (cyclicFvPatchField.C), the cyclicAMI's after interpolating it
# (cyclicAMIFvPatchField.C:317-319). brae took the neighbour's gradient unturned, for p and for a transported scalar. Where
# the pair's two sides are mirror images the correction vectors on its faces are zero and nothing shows; here they are not.
# And the tracer's write: scalarTransport::write is s.write(), at IOstream::defaultPrecision, which Time sets from
# writePrecision (TimeIO.C:375-383), each cyclicAMI patch with its evaluated value (cyclicAMIFvPatchField::write); brae
# wrote 12 digits and the start file's cyclicAMI entry, which has none.
#
# THE CASES, built here: validation/cyclicWedge's 30-degree annular sector (r 1 to 2, axis z) at 24 x 12, graded 4:1 around
# the axis, so the cells beside side1 are thinner than those beside side2. The two sides' faces still match one to one,
# but the owner and the turned neighbour sit at different distances from them. A swirl periodic over the sector, nu 0.01,
# the walls noSlip (p needs a reference), a static mesh, six steps of 0.01 under Euler, every solve tight, every step written
# at 17 digits; a tracer T (scalarTransport, D 0.01, limitedLinear 1) varying around the axis and along the radius:
#   cy   the sides a rotational cyclic
#   ami  the sides a rotational cyclicAMI
#
# ARMS, every write, every entry of U p phi T on the larger of its own and its field's internal scale:
#   P   per case, OpenFOAM's corrected against its uncorrected laplacian and snGrad, past 10 x BOUND (the correction acts)
#   E   brae against OpenFOAM within BOUND
#   D   cy: brae's T carries as many digits as OpenFOAM's (the case's writePrecision)
# CONTROLS, each past 10 x BOUND on the fields it names:
#   BRAE_CONTROL_ROTATIONAL_PAIR_GRAD_UNROTATED=1 on cy (U p phi T); =transport on cy (T): the tracer's alone
#   BRAE_CONTROL_AMI_ROTATIONAL_GRAD_UNROTATED=1 on ami (U p phi T); =transport on ami (T): the tracer's alone
#   BRAE_CONTROL_AMI_TEMPLATE_VALUES=1 on ami (T): the start file's cyclicAMI entry written
#   BRAE_CONTROL_TRACER_PRECISION_12=1 on cy: T written at 12 digits, not OpenFOAM's
# MEASURED (Arrhenius 6263335, GH200, at 80fe6015): E cy 9.4e-13, E ami 9.4e-13; BOUND 1e-11 is 10x the worst, rounded up.
# Premises 1.2e-2 (cy) and 2.3e-2 (ami). Controls: GRAD_UNROTATED=1 4.7e-2, =transport 1.4e-4; AMI_..._UNROTATED=1 2.1e-1,
# =transport 1.4e-4; AMI_TEMPLATE_VALUES T's sides unwritten; TRACER_PRECISION_12 12 digits against 17. Before: brae's T at 12
# digits and none on the cyclicAMI's sides (6263253); U p phi 7.4e-13 (cy, after the cyclic's turn) and 2.2e-1 (ami).
# BRAE_RPG_BOUND=report prints every figure and judges none (how the bound is measured); BRAE_RPG_KEEP keeps the work
# directory. Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_RPG_BOUND:-1e-11}
FIELDS='U p phi T'
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_RPG_KEEP:-$(mktemp -d)}
[ -n "${BRAE_RPG_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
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
judge()   # <label> <reference case> <case> [fields]
{
    local w
    w=$(worst "$2" "$3" "$(tlist "$2")" "${4:-$FIELDS}")
    if [ "$BOUND" = report ]; then say "$1 (worst $w)" INFO; return; fi
    le "${w%% *}" "$BOUND" && say "$1 within $BOUND (worst $w)" PASS || say "$1 within $BOUND (worst $w)" FAIL
}
red()   # <label> <reference case> <case> [fields]: a control or premise must move its arm past 10 x BOUND
{
    local w
    w=$(worst "$2" "$3" "$(tlist "$2")" "${4:-$FIELDS}")
    if [ "$BOUND" = report ]; then say "$1 (worst $w)" INFO; return; fi
    gt "${w%% *}" "$(python3 -c "print(10*float('$BOUND'))")" && say "$1 red: worst $w, above 10 x $BOUND" PASS \
        || say "$1 red: worst $w, not above 10 x $BOUND" FAIL
}
digits()   # <file>: the most significant digits among its internal values
{
    python3 - "$1" <<'EOF'
import sys
t = open(sys.argv[1]).read()
i = t.index('internalField')
body = t[t.index('(', i) + 1:t.index(')', i)]
best = 0
for v in body.split():
    m = v.lstrip('+-').split('e')[0].split('E')[0].replace('.', '').lstrip('0')
    best = max(best, len(m))
print(best)
EOF
}
hdr() { printf 'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       %s;\n    object      %s;\n}\n\n' "$1" "$2"; }

# ---- the sector, graded around its axis -------------------------------------------------------------------------------------
S=$W/cy
mkdir -p "$S/system" "$S/constant" "$S/0"
sed -E -e 's/\(8 6 1\)/(24 12 1)/' -e 's/simpleGrading \(1 1 1\)/simpleGrading (1 4 1)/' \
    "$ROOT/validation/cyclicWedge/system/blockMeshDict" > "$S/system/blockMeshDict"
grep -q '(24 12 1) simpleGrading (1 4 1)' "$S/system/blockMeshDict" \
    || { echo "FAIL: cyclicWedge's blockMeshDict no longer says (8 6 1) simpleGrading (1 1 1)"; exit 1; }
[ "$(grep -c 'type cyclic; neighbourPatch side[12]; transform rotational;' "$S/system/blockMeshDict")" = 2 ] \
    || { echo "FAIL: cyclicWedge's sides are no longer a rotational cyclic"; exit 1; }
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
functions
{
    tracer
    {
        type            scalarTransport;
        libs            (solverFunctionObjects);
        writeControl    writeTime;
        field           T;
        D               0.01;
    }
}
EOF
} > "$S/system/controlDict"
{ hdr dictionary fvSchemes; cat <<'EOF'
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default         none;
    div(phi,U)      Gauss linear;
    div(phi,T)      Gauss limitedLinear 1;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
EOF
} > "$S/system/fvSchemes"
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
    "U|UFinal|T"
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
{ hdr dictionary transportProperties; printf 'transportModel  Newtonian;\nnu              0.01;\n'; } > "$S/constant/transportProperties"
{ hdr dictionary turbulenceProperties; printf 'simulationType  laminar;\n'; } > "$S/constant/turbulenceProperties"
field()   # <class> <name> <dimensions> <internal> <wall entry>
{
    { hdr "$1" "$2"; cat <<EOF
dimensions      $3;
internalField   $4;
boundaryField
{
    side1           { type cyclic; }
    side2           { type cyclic; }
    inner           { $5 }
    outer           { $5 }
    frontAndBack    { type empty; }
}
EOF
    } > "$S/0/$2"
}
field volVectorField U '[0 1 -1 0 0 0 0]' 'uniform (0 0 0)' 'type noSlip;'
field volScalarField p '[0 2 -2 0 0 0 0]' 'uniform 0' 'type zeroGradient;'
field volScalarField T '[0 0 0 0 0 0 0]' 'uniform 0' 'type zeroGradient;'
( cd "$S" && blockMesh > log.blockMesh 2>&1 && postProcess -func writeCellCentres -time 0 > log.centres 2>&1 ) \
    || { echo "FAIL: meshing $S"; tail -3 "$S"/log.*; exit 1; }
python3 - "$S" <<'EOF' || { echo "FAIL: writing the starting U and T"; exit 1; }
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


def put(c, name, old, kind, rows):
    u = open(c + '/0/' + name).read()
    assert u.count(old) == 1
    u = u.replace(old, 'internalField   nonuniform List<%s>\n%d\n(\n%s\n)\n;' % (kind, len(rows), '\n'.join(rows)))
    open(c + '/0/' + name, 'w').write(u)


# a swirl periodic over the sector, f(r) ((1 + 0.3 sin 12t) e_t + 0.3 cos 12t e_r), f(r) = sin(pi (r - 1)); T varies around
# the axis and along the radius, so its gradient has both parts at the sides
U = []
T = []
for x, y, _ in centres(sys.argv[1]):
    r = math.hypot(x, y)
    th = math.atan2(y, x)
    f = math.sin(math.pi*(r - 1.0))
    ut = f*(1.0 + 0.3*math.sin(12.0*th))
    ur = f*0.3*math.cos(12.0*th)
    U.append('(%.17g %.17g 0)' % (ur*math.cos(th) - ut*math.sin(th), ur*math.sin(th) + ut*math.cos(th)))
    T.append('%.17g' % (1.0 + 0.5*f*math.sin(12.0*th) + 0.4*(r - 1.0)))
put(sys.argv[1], 'U', 'internalField   uniform (0 0 0);', 'vector', U)
put(sys.argv[1], 'T', 'internalField   uniform 0;', 'scalar', T)
EOF
rm -f "$S"/0/C* "$S"/0/V
# the same mesh, its sides a rotational cyclicAMI
A=$W/ami
cp -r "$S" "$A"
sed -i -E 's/type cyclic; (neighbourPatch side[12]; transform rotational;)/type cyclicAMI; \1/' "$A/system/blockMeshDict"
[ "$(grep -c 'type cyclicAMI; neighbourPatch side[12]; transform rotational;' "$A/system/blockMeshDict")" = 2 ] \
    || { echo "FAIL: making the cyclicAMI's blockMeshDict"; exit 1; }
sed -i -E 's/\{ type cyclic; \}/{ type cyclicAMI; }/' "$A"/0/U "$A"/0/p "$A"/0/T
rm -rf "$A/constant/polyMesh"
( cd "$A" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: meshing $A"; tail -3 "$A/log.blockMesh"; exit 1; }
grep -q 'cyclicAMI' "$A/constant/polyMesh/boundary" || { echo "FAIL: $A has no cyclicAMI"; exit 1; }
echo "  cy and ami: $(grep -m1 -o 'nCells: [0-9]*' "$S/log.blockMesh")"

# ---- the arms ----------------------------------------------------------------------------------------------------------------
for X in cy ami; do
    echo "== $X"
    cp -r "$W/$X" "$W/of_${X}_unc"
    sed -i -E -e 's/laplacianSchemes \{ default Gauss linear corrected; \}/laplacianSchemes { default Gauss linear uncorrected; }/' \
        -e 's/snGradSchemes \{ default corrected; \}/snGradSchemes { default uncorrected; }/' "$W/of_${X}_unc/system/fvSchemes"
    grep -q 'Gauss linear uncorrected' "$W/of_${X}_unc/system/fvSchemes" || { echo "FAIL: uncorrecting $X"; exit 1; }
    ofrun "$W/of_${X}_unc"
    cp -r "$W/$X" "$W/of_$X"
    ofrun "$W/of_$X"
    red "P $X: OpenFOAM's corrected against its uncorrected" "$W/of_${X}_unc" "$W/of_$X"
    cp -r "$W/$X" "$W/br_$X"
    brrun "$W/br_$X" || say "E $X: brae runs ($(grep -v NOTICE "$W/br_$X/log" | tail -1 | cut -c1-90))" FAIL
    judge "E $X: brae against OpenFOAM, six steps" "$W/of_$X" "$W/br_$X"
done
DOF=$(digits "$W/of_cy/0.06/T")
DBR=$(digits "$W/br_cy/0.06/T" 2> /dev/null || echo none)
[ "$DBR" = "$DOF" ] && say "D cy: brae's T written at OpenFOAM's digits ($DOF)" PASS \
    || say "D cy: brae's T written at OpenFOAM's digits ($DOF; brae $DBR)" FAIL

# ---- the controls --------------------------------------------------------------------------------------------------------
ctl()   # <case> <control> <value> <fields>
{
    local d="$W/k_$1_$2_$3"
    cp -r "$W/$1" "$d"
    brrun "$d" "BRAE_CONTROL_$2=$3" || { say "control $2=$3 on $1: brae runs ($(grep -v NOTICE "$d/log" | tail -1 | cut -c1-80))" FAIL; return; }
    red "control $2=$3 on $1 ($4)" "$W/of_$1" "$d" "$4"
}
ctl cy ROTATIONAL_PAIR_GRAD_UNROTATED 1 'U p phi T'
ctl cy ROTATIONAL_PAIR_GRAD_UNROTATED transport 'T'
ctl ami AMI_ROTATIONAL_GRAD_UNROTATED 1 'U p phi T'
ctl ami AMI_ROTATIONAL_GRAD_UNROTATED transport 'T'
ctl ami AMI_TEMPLATE_VALUES 1 'T'
cp -r "$W/cy" "$W/k_cy_precision"
if brrun "$W/k_cy_precision" BRAE_CONTROL_TRACER_PRECISION_12=1
then
    DK=$(digits "$W/k_cy_precision/0.06/T" 2> /dev/null || echo none)
    [ "$DK" != "$DOF" ] && say "control TRACER_PRECISION_12 on cy: T at $DK digits, not OpenFOAM's $DOF" PASS \
        || say "control TRACER_PRECISION_12 on cy: T at $DK digits, OpenFOAM's $DOF" FAIL
else
    say "control TRACER_PRECISION_12 on cy: brae runs ($(grep -v NOTICE "$W/k_cy_precision/log" | tail -1 | cut -c1-80))" FAIL
fi

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
