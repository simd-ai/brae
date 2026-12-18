#!/usr/bin/env bash
# SpalartAllmaras's grad(nuTilda) across a cyclicAMI pair, in pimpleFoam, against OpenFOAM v2412.
#
# WHAT IT HOLDS. SpalartAllmarasBase's Cb2 term takes fvc::grad(nuTilda) (SpalartAllmarasBase.C:471), whose Gauss sum
# carries every patch's face value, a cyclicAMI's w*nuTilda[own] + (1 - w)*nuTilda interpolated from the other side
# (gaussGrad.C:89-101, through cyclicAMIFvPatchField::patchNeighbourField). brae's left the AMI's faces out, as it had a
# cyclic pair's: the cell beside the interface lost its face's Sf*nuTilda_f, a gradient of order nuTilda/dx, which the Cb2
# term squares into a source.
#
# THE CASE, built here: a 2-D channel x in [0, 1], y in [0, 1], two blocks meeting at x = 0.5 through a cyclicAMI pair
# (transform noOrdering) whose sides do not match (16 cells on the left, 11 on the right); U (1 0 0) at the inlet, p 0 at
# the outlet, noSlip walls top and bottom with nutUSpaldingWallFunction and nuTilda 0, nu 1e-3, nuTilda 3e-3 at the inlet
# and a smooth profile in the cells (see the start, below). The interface is not transformed, so the wall distance
# crosses it (FaceCellWave, as brae's does).
# RAS SpalartAllmaras, Euler, six steps of 0.01 written every step, every solve tight.
#
# ARM, every write, every entry of U p phi nuTilda nut on the larger of its own and its field's internal scale
# (tests/pimple_entry_compare.py): brae against OpenFOAM within BOUND.
# CONTROL, which must exceed 10 x BOUND: BRAE_CONTROL_SA_GRAD_AMI_OMITTED=1 (the AMI's faces left out, as before).
# MEASURED (Arrhenius 6907173): the arm's worst 1.641e-11 (nut, 0.06); the control's 2.271e-01 (nut, 0.06). BOUND 1e-8
# is over 500 x the arm and 2e7 times below the control.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_SAAMI_BOUND:-1e-8}
FIELDS='U p phi nuTilda nut'
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_SAAMI_KEEP:-$(mktemp -d)}
[ -n "${BRAE_SAAMI_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
le() { python3 -c "import sys; sys.exit(0 if float('$1') <= float('$2') else 1)"; }
gt() { python3 -c "import sys; sys.exit(0 if float('$1') > float('$2') else 1)"; }
tlist() { (cd "$1" && ls -d [0-9]* 2> /dev/null | grep -vx 0 | sort -g | paste -sd,); }
hdr() { printf 'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       %s;\n    object      %s;\n}\n\n' "$1" "$2"; }
# "<rel> <time> <field> <entry>", the worst entry of <fields> at <times>, a patch's on the larger of its own and its field's
# internal scale; inf when an entry is on one side only, nan (which passes neither judgement) when nothing was compared
worst()   # <reference case> <case> <times> <fields>
{
    python3 "$CMP" "$1" "$2" "$3" $4 | python3 -c "
import sys
lines = [l for l in sys.stdin if l.strip() and not l.startswith('MAX') and 'missing: reference False other False' not in l]
rows = [l.split() for l in lines if ' rel ' in l]
if not rows:
    print('nan - - -')
    sys.exit(0)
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

# ---- the case
C=$W/case
mkdir -p "$C/system" "$C/constant" "$C/0"
{ hdr dictionary blockMeshDict; cat <<'EOF'
scale 1;
vertices
(
    (0 0 0) (0.5 0 0) (0.5 1 0) (0 1 0) (0 0 0.1) (0.5 0 0.1) (0.5 1 0.1) (0 1 0.1)
    (0.5 0 0) (1 0 0) (1 1 0) (0.5 1 0) (0.5 0 0.1) (1 0 0.1) (1 1 0.1) (0.5 1 0.1)
);
blocks
(
    hex (0 1 2 3 4 5 6 7) (10 16 1) simpleGrading (1 1 1)
    hex (8 9 10 11 12 13 14 15) (10 11 1) simpleGrading (1 1 1)
);
boundary
(
    AMI1 { type cyclicAMI; neighbourPatch AMI2; transform noOrdering; faces ( (2 6 5 1) ); }
    AMI2 { type cyclicAMI; neighbourPatch AMI1; transform noOrdering; faces ( (8 12 15 11) ); }
    inlet { type patch; faces ( (0 4 7 3) ); }
    outlet { type patch; faces ( (10 14 13 9) ); }
    walls { type wall; faces ( (3 7 6 2) (11 15 14 10) (1 5 4 0) (9 13 12 8) ); }
    frontAndBack { type empty; faces ( (0 3 2 1) (4 5 6 7) (8 11 10 9) (12 13 14 15) ); }
);
EOF
} > "$C/system/blockMeshDict"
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
adjustTimeStep  no;
EOF
} > "$C/system/controlDict"
{ hdr dictionary fvSchemes; cat <<'EOF'
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default         none;
    div(phi,U)      Gauss linear;
    div(phi,nuTilda) Gauss limitedLinear 1;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
EOF
} > "$C/system/fvSchemes"
{ hdr dictionary fvSolution; cat <<'EOF'
solvers
{
    "(p|pFinal)" { solver PCG; preconditioner DIC; tolerance 1e-12; relTol 0; maxIter 5000; }
    "(U|UFinal|nuTilda|nuTildaFinal)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0; maxIter 5000; }
}
PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 1; }
EOF
} > "$C/system/fvSolution"
{ hdr dictionary transportProperties; printf 'transportModel  Newtonian;\nnu              0.001;\n'; } > "$C/constant/transportProperties"
{ hdr dictionary turbulenceProperties; printf 'simulationType  RAS;\n\nRAS\n{\n    RASModel        SpalartAllmaras;\n    turbulence      on;\n    printCoeffs     on;\n}\n'; } \
    > "$C/constant/turbulenceProperties"
field()   # <file> <class> <dimensions> <internal> <inlet> <outlet> <walls>
{
    { hdr "$2" "$(basename "$1")"; printf 'dimensions      %s;\n\ninternalField   %s;\n\nboundaryField\n{\n' "$3" "$4"
      printf '    inlet\n    {\n%s\n    }\n    outlet\n    {\n%s\n    }\n    walls\n    {\n%s\n    }\n' "$5" "$6" "$7"
      printf '    "AMI.*"\n    {\n        type            cyclicAMI;\n    }\n    frontAndBack\n    {\n        type            empty;\n    }\n}\n'
    } > "$1"
}
field "$C/0/U" volVectorField '[0 1 -1 0 0 0 0]' 'uniform (1 0 0)' \
    '        type            fixedValue;
        value           uniform (1 0 0);' \
    '        type            zeroGradient;' \
    '        type            noSlip;'
field "$C/0/p" volScalarField '[0 2 -2 0 0 0 0]' 'uniform 0' \
    '        type            zeroGradient;' \
    '        type            fixedValue;
        value           uniform 0;' \
    '        type            zeroGradient;'
field "$C/0/nuTilda" volScalarField '[0 2 -1 0 0 0 0]' 'uniform 0.003' \
    '        type            fixedValue;
        value           uniform 0.003;' \
    '        type            zeroGradient;' \
    '        type            fixedValue;
        value           uniform 0;'
field "$C/0/nut" volScalarField '[0 2 -1 0 0 0 0]' 'uniform 0' \
    '        type            calculated;
        value           uniform 0;' \
    '        type            calculated;
        value           uniform 0;' \
    '        type            nutUSpaldingWallFunction;
        value           uniform 0;'
( cd "$C" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: meshing the channel"; tail -5 "$C/log.blockMesh"; exit 1; }
grep -q 'cyclicAMI' "$C/constant/polyMesh/boundary" || { echo "FAIL: the channel has no cyclicAMI pair"; exit 1; }
# THE START IS NOT UNIFORM. With nuTilda uniform in the cells every face's difference phiN - phiP is zero or round-off, and
# limitedLinear's r (NVDTVD.H:76-93: 2*(d & gradc)/(phiN - phiP) - 1, or +-2001 once |d & gradc| >= 1000*|phiN - phiP|)
# takes its sign from round-off -- across the AMI, from the last bit of the interpolated neighbour value and of the AMI's
# d-vector (cyclicAMIFvPatch.C:157-213), which the two codes sum in different orders. The limiter then jumps between
# upwind and linear at a face. Measured on that start (Arrhenius 6906222): Gauss upwind 2.3e-13, Gauss limitedLinear 1
# 2.2e-03, nuTilda only, in the cells beside the AMI. So nuTilda starts at 3e-3*(1 + 0.3*x + 0.2*sin(pi*y)): differences of
# 1e-5 and more on every face, far from that edge.
( cd "$C" && postProcess -func writeCellCentres -time 0 > log.writeCellCentres 2>&1 ) \
    || { echo "FAIL: writeCellCentres"; tail -5 "$C/log.writeCellCentres"; exit 1; }
python3 - "$C" <<'NTEOF' || { echo "FAIL: staging the nuTilda start"; exit 1; }
import math, re, sys
d = sys.argv[1]
def cells(name):
    t = open(d + '/0/' + name).read()
    m = re.search(r'internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(([^)]*)\)', t)
    v = [float(a) for a in m.group(2).split()]
    assert len(v) == int(m.group(1)), name
    return v
x = cells('Cx')
y = cells('Cy')
vals = ['%.17g' % (3e-3*(1 + 0.3*a + 0.2*math.sin(math.pi*b))) for a, b in zip(x, y)]
q = d + '/0/nuTilda'
t = open(q).read()
old = 'internalField   uniform 0.003;'
assert t.count(old) == 1
t = t.replace(old, 'internalField   nonuniform List<scalar> %d\n(\n%s\n)\n;' % (len(vals), '\n'.join(vals)))
open(q, 'w').write(t)
print('  nuTilda starts at 3e-3*(1 + 0.3*x + 0.2*sin(pi*y)) in %d cells' % len(vals))
NTEOF
rm -f "$C/0/C" "$C/0/Cx" "$C/0/Cy" "$C/0/Cz"

# ---- OpenFOAM, then brae and its control from the same start
cp -r "$C" "$W/of"
( cd "$W/of" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM's pimpleFoam"; tail -5 "$W/of/log"; exit 1; }
[ -n "$(tlist "$W/of")" ] || { echo "FAIL: OpenFOAM wrote no time"; exit 1; }
brrun()   # <case> [VAR=value ...]
{
    local d=$1
    shift
    cp -r "$C" "$d"
    ( cd "$d" && env "$@" timeout 1200 "$BIN" -case . > log 2>&1 )
}
if brrun "$W/brae"; then
    w=$(worst "$W/of" "$W/brae" "$(tlist "$W/of")" "$FIELDS")
    if [ "$BOUND" = report ]; then
        say "A: brae against OpenFOAM (worst $w)" INFO
    else
        le "${w%% *}" "$BOUND" && say "A: brae against OpenFOAM within $BOUND (worst $w)" PASS \
            || say "A: brae against OpenFOAM within $BOUND (worst $w)" FAIL
    fi
else
    say "A: brae ran (log $W/brae/log: $(tail -2 "$W/brae/log" | tr '\n' ' '))" FAIL
fi
if brrun "$W/ctl" BRAE_CONTROL_SA_GRAD_AMI_OMITTED=1; then
    w=$(worst "$W/of" "$W/ctl" "$(tlist "$W/of")" "$FIELDS")
    lim=$(python3 -c "print(10*float('${BOUND/report/1e-8}'))")
    gt "${w%% *}" "$lim" && say "CONTROL SA_GRAD_AMI_OMITTED red: worst $w, above $lim" PASS \
        || say "CONTROL SA_GRAD_AMI_OMITTED red: worst $w, not above $lim" FAIL
else
    say "CONTROL SA_GRAD_AMI_OMITTED ran (log $W/ctl/log)" FAIL
fi
[ "$fail" = 0 ] && echo PASS || echo FAIL
exit "$fail"
