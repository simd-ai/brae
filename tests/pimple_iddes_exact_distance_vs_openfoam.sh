#!/usr/bin/env bash
# IDDES ON AN exactDistance CASE AGAINST REAL OPENFOAM: the wall distance y and IDDESDelta's hmax and delta, cell by cell,
# from OpenFOAM's own SpalartAllmarasIDDES (tools/dumpSAIDDES, which writes them inside the step's correct()) and from
# brae's stage dump, one step. IDDESDelta takes y and the wall normal n from the case's wallDist method (IDDESDelta.C:54
# and 92-104); exactDistance's n is the wall surface's normal at the nearest point (exactPatchDistMethod.C). brae gave an
# IDDES case meshWave's y and n whatever it named: pimpleFoam/LES/wallMountedHump's SA-IDDES at step 1 was nuTilda 7.4e-2
# off OpenFOAM's in the first cell layer of the bottom wall, as far as OpenFOAM's own meshWave run is from its
# exactDistance run (the user's decision of 2026-12-18 for the defects the stock tutorials end to end found).
# THE BOX: 8 x 20 x 2 cells over a bottom wall that rises 0.3 of its length, so the cell columns are not normal to it
# and above the first layer the nearest wall point is not the nearest face centre: meshWave's y and the exact one differ.
# Planar wall faces, so the triangulation OpenFOAM measures to and the polygons brae measures to are the same surface.
# BOUND 1e-8, relative to the field's largest value, in every cell.
# Control BRAE_CONTROL_IDDES_EXACT_AS_WAVE=1 (meshWave under IDDES, as before) must leave the bound in y.
# Labels: slow. Honours OFBASHRC and BRAE_BIN; exits 77 without OpenFOAM, a GPU, the binary or libdumpSAIDDES.so.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}
BOUND=1e-8
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
for t in blockMesh pimpleFoam; do
    command -v "$t" > /dev/null 2>&1 || { echo "SKIP: $t not on PATH"; exit 77; }
done
[ -f "${FOAM_USER_LIBBIN:-/nonexistent}/libdumpSAIDDES.so" ] \
    || { echo "SKIP: libdumpSAIDDES.so not built (wmake libso in tools/dumpSAIDDES)"; exit 77; }
W=${BRAE_IDDES_EXACT_KEEP:-$(mktemp -d)}
[ -n "${BRAE_IDDES_EXACT_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say()
{
    printf '  %-100s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1 || true
}

C=$W/box
mkdir -p "$C/system" "$C/constant" "$C/0"
python3 - "$C" <<'PY'
import sys
d = sys.argv[1]
nx, ny, nz = 8, 20, 2
lx, ly, lz = 4e-2, 1e-2, 1e-2
rise = 0.3*lx
nu = 1e-6
def head(cls, obj):
    return 'FoamFile { version 2.0; format ascii; class %s; object %s; }\n' % (cls, obj)
open(d + '/system/blockMeshDict', 'w').write(head('dictionary', 'blockMeshDict') + '''scale 1;
vertices
(
    (0 0 0) (%g %g 0) (%g %g 0) (0 %g 0) (0 0 %g) (%g %g %g) (%g %g %g) (0 %g %g)
);
blocks ( hex (0 1 2 3 4 5 6 7) (%d %d %d) simpleGrading (1 1 1) );
edges ();
boundary
(
    bottom { type wall; faces ((1 5 4 0)); }
    top { type patch; faces ((3 7 6 2)); }
    inlet { type patch; faces ((0 4 7 3)); }
    outlet { type patch; faces ((2 6 5 1)); }
    sides { type patch; faces ((0 3 2 1) (4 5 6 7)); }
);
mergePatchPairs ();
''' % (lx, rise, lx, rise + ly, ly, lz, lx, rise, lz, lx, rise + ly, lz, ly, lz, nx, ny, nz))
open(d + '/system/controlDict', 'w').write(head('dictionary', 'controlDict') + '''application pimpleFoam;
libs ("libdumpSAIDDES.so");
startFrom startTime; startTime 0; stopAt endTime; endTime 1e-6; deltaT 1e-6;
writeControl timeStep; writeInterval 1; writeFormat ascii; writePrecision 17; timePrecision 12;
runTimeModifiable false;
''')
open(d + '/system/fvSchemes', 'w').write(head('dictionary', 'fvSchemes') + '''ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default none;
    div(phi,U) Gauss linear;
    div(phi,nuTilda) Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method exactDistance; nRequired yes; }
''')
open(d + '/system/fvSolution', 'w').write(head('dictionary', 'fvSolution') + '''solvers
{
    p { solver PCG; preconditioner DIC; tolerance 1e-14; relTol 0; maxIter 5000; }
    pFinal { solver PCG; preconditioner DIC; tolerance 1e-14; relTol 0; maxIter 5000; }
    "(U|nuTilda)" { solver PBiCGStab; preconditioner DILU; tolerance 1e-14; relTol 0; }
    "(U|nuTilda)Final" { solver PBiCGStab; preconditioner DILU; tolerance 1e-14; relTol 0; }
}
PIMPLE { nOuterCorrectors 1; nCorrectors 1; nNonOrthogonalCorrectors 0; }
''')
open(d + '/constant/transportProperties', 'w').write(head('dictionary', 'transportProperties')
    + 'transportModel Newtonian;\nnu %g;\n' % nu)
open(d + '/constant/turbulenceProperties', 'w').write(head('dictionary', 'turbulenceProperties')
    + '''simulationType LES;
LES
{
    LESModel SpalartAllmarasIDDES;
    printCoeffs on;
    turbulence on;
    delta IDDESDelta;
    IDDESDeltaCoeffs
    {
        hmax maxDeltaxyz;
        maxDeltaxyzCoeffs {}
    }
}
''')
def field(cls, obj, dims, internal, patches):
    return (head(cls, obj) + 'dimensions %s;\ninternalField %s;\nboundaryField\n{\n' % (dims, internal)
            + ''.join('    %s { %s }\n' % kv for kv in patches) + '}\n')
open(d + '/0/U', 'w').write(field('volVectorField', 'U', '[0 1 -1 0 0 0 0]', 'uniform (1 0.3 0)',
    [('bottom', 'type noSlip;'), ('top', 'type zeroGradient;'), ('inlet', 'type fixedValue; value uniform (1 0.3 0);'),
     ('outlet', 'type zeroGradient;'), ('sides', 'type zeroGradient;')]))
open(d + '/0/p', 'w').write(field('volScalarField', 'p', '[0 2 -2 0 0 0 0]', 'uniform 0',
    [('bottom', 'type zeroGradient;'), ('top', 'type zeroGradient;'), ('inlet', 'type zeroGradient;'),
     ('outlet', 'type fixedValue; value uniform 0;'), ('sides', 'type zeroGradient;')]))
open(d + '/0/nuTilda', 'w').write(field('volScalarField', 'nuTilda', '[0 2 -1 0 0 0 0]', 'uniform 1e-5',
    [('bottom', 'type fixedValue; value uniform 0;'), ('top', 'type zeroGradient;'),
     ('inlet', 'type fixedValue; value uniform 1e-5;'), ('outlet', 'type zeroGradient;'), ('sides', 'type zeroGradient;')]))
open(d + '/0/nut', 'w').write(field('volScalarField', 'nut', '[0 2 -1 0 0 0 0]', 'uniform 0',
    [(p, 'type calculated; value uniform 0;') for p in ('bottom', 'top', 'inlet', 'outlet', 'sides')]))
PY
( cd "$C" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; tail -5 "$C/log.blockMesh"; exit 1; }
cp -r "$C" "$C-of"
sed -i 's/^\( *LESModel *\)SpalartAllmarasIDDES;/\1SpalartAllmarasIDDESDump;/' "$C-of/constant/turbulenceProperties"
( cd "$C-of" && BRAE_DUMP_ITER=1 pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM"; tail -5 "$C-of/log"; exit 1; }
[ -s "$C-of/saIddes_dump.txt" ] || { echo "FAIL: OpenFOAM wrote no dump"; tail -5 "$C-of/log"; exit 1; }
# the premise: the method matters on this box (OpenFOAM's own meshWave y is not its exactDistance y)
cp -r "$C" "$C-ofwave"
sed -i 's/^\( *LESModel *\)SpalartAllmarasIDDES;/\1SpalartAllmarasIDDESDump;/' "$C-ofwave/constant/turbulenceProperties"
sed -i 's/method exactDistance;/method meshWave;/' "$C-ofwave/system/fvSchemes"
( cd "$C-ofwave" && BRAE_DUMP_ITER=1 pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM (meshWave)"; tail -5 "$C-ofwave/log"; exit 1; }

dumpcmp()   # dumpcmp <OpenFOAM dump> <brae stage dir or second dump> <y|hmax|delta>: "<worst rel> <cells off>"
{
    python3 - "$1" "$2" "$3" "$BOUND" <<'EOF'
import os
import sys
def dump(p):
    return [l.split() for l in open(p) if not l.startswith('#') and l.strip()]
col, name = {'y': (0, 'stage_y'), 'hmax': (1, 'stage_hmax'), 'delta': (2, 'stage_iddes_delta')}[sys.argv[3]]
of = [float(r[col]) for r in dump(sys.argv[1])]
if os.path.isdir(sys.argv[2]):
    br = [float(x) for x in open(os.path.join(sys.argv[2], name)).read().split('\n')[1:] if x.strip()]
else:
    br = [float(r[col]) for r in dump(sys.argv[2])]
if len(br) != len(of):
    print('inf %d' % len(of))
    sys.exit(0)
sc = max(abs(x) for x in of)
rel = [abs(a - b) / sc for a, b in zip(of, br)]
print('%.3e %d' % (max(rel), sum(1 for x in rel if x > float(sys.argv[4]))))
EOF
}

brae_run()   # brae_run <tag> [NAME=VALUE...]: brae one step with its stage dump in <box>-<tag>/stage
{
    local tag=$1
    shift
    rm -rf "$C-$tag"
    cp -r "$C" "$C-$tag"
    mkdir -p "$C-$tag/stage"
    ( cd "$C-$tag" && env "$@" BRAE_DUMP_STAGE="$C-$tag/stage" "$BIN" -case . > log 2>&1 ) || return 1
    return 0
}

set -- $(dumpcmp "$C-of/saIddes_dump.txt" "$C-ofwave/saIddes_dump.txt" y)
awk -v d="$1" -v b="$BOUND" 'BEGIN { exit !(d > 100*b) }' \
    && say "premise: OpenFOAM's meshWave y is off its exactDistance y on this box ($1, $2 cells)" PASS \
    || say "premise: OpenFOAM's meshWave y is off its exactDistance y on this box (only $1): the box cannot witness" FAIL
if brae_run fixed
then
    for q in y hmax delta
    do
        set -- $(dumpcmp "$C-of/saIddes_dump.txt" "$C-fixed/stage" $q)
        [ "$2" = 0 ] && say "$q: every cell within $BOUND of OpenFOAM's exactDistance run (worst $1)" PASS \
            || say "$q: $2 cells off OpenFOAM's exactDistance run (worst $1)" FAIL
    done
else
    say "brae runs the box" FAIL
    tail -5 "$C-fixed/log"
fi
if brae_run ctl BRAE_CONTROL_IDDES_EXACT_AS_WAVE=1
then
    set -- $(dumpcmp "$C-of/saIddes_dump.txt" "$C-ctl/stage" y)
    [ "$2" != 0 ] && say "control IDDES_EXACT_AS_WAVE goes red in y ($2 cells, worst $1)" PASS \
        || say "control IDDES_EXACT_AS_WAVE goes red in y (no cell moved)" FAIL
else
    say "control IDDES_EXACT_AS_WAVE: brae runs" FAIL
fi

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
