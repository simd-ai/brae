#!/usr/bin/env bash
# grad(U) made once a momentum assembly (BRAE_MEMX_GRADU_ONCE) and held for the assembly's other grad(U) sites whose own form is
# the same bits: DEShybrid's factor (BRAE_MEMX_MOM_DESHELD), limitedLinearV's limiter, the predictor's linearUpwind and
# non-orthogonal gradients as views of its blocks (BRAE_MEMX_MOM_GLU), the capped laplacian's fluxes folded early
# (BRAE_MEMX_MOM3_LAPEARLY), and the closure's grad(U) memo back after its last read (BRAE_MEMX_MOM_MEMO). Each must write what
# the solver wrote without them, byte for byte.
#   memx_gradu_identity.sh <brae> <pitzDaily|pitzDailyLim|pitzDailyLV|pitzDailyLap|pitzDailyT|chanDES|pipeCyclic|rhoBox>
# Arms: off (the five =0), on (the profile), check (BRAE_GRADU_ONCE_CHECK=1: every site that takes the tensor makes its own too
# and the run stops on one differing bit; it must run and name the sites the case has), and the controls: the first assembly's
# tensor held across every later U (BRAE_CONTROL_GRADU_ONCE_STALE=1) must write other bytes, and under the check must stop;
# every gradient family released before the loop (BRAE_CONTROL_PSTEP_GRADU_ALL=1) must stop or write other bytes where the loop
# reads the held blocks. pitzDaily also names a leastSquares grad(U), on which a forced BRAE_MEMX_GRADU_ONCE=1 is refused.
set -u
BRAE="${1:?brae binary (the front door)}"
KIND="${2:?pitzDaily, pitzDailyLim, pitzDailyLV, pitzDailyLap, pitzDailyT, chanDES, pipeCyclic or rhoBox}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
TUT=${BRAE_OF_TUTORIALS:-/usr/lib/openfoam/openfoam2412/tutorials}

[ -x "$BRAE" ] || { echo "SKIP: no brae at $BRAE"; exit 77; }
BRAE="$(cd "$(dirname "$BRAE")" && pwd)/$(basename "$BRAE")"
[ -f "$OFBASHRC" ] || { echo "SKIP: real OpenFOAM not available (its blockMesh stages the case)"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
set --
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v blockMesh > /dev/null 2>&1 || { echo "SKIP: blockMesh not on PATH"; exit 77; }

W=${BRAE_GATE_OUT:-$(mktemp -d)}
mkdir -p "$W"
[ -n "${BRAE_GATE_OUT:-}" ] || trap 'rm -rf "$W"' EXIT
export PYTHONDONTWRITEBYTECODE=1
fail=0
say() { printf '  %-110s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
SWITCHES="BRAE_MEMX_GRADU_ONCE BRAE_MEMX_MOM_DESHELD BRAE_MEMX_MOM_GLU BRAE_MEMX_MOM3_LAPEARLY BRAE_MEMX_MOM_MEMO"
OFF=()
for s in $SWITCHES
do
    OFF+=("$s=0")
done
# edit <controlDict> key value ...: the entries set, the function objects removed
edit()
{
    python3 - "$@" << 'PY'
import re, sys
c = sys.argv[1]; s = open(c).read()
s = re.sub(r'functions\s*\{.*\n\}', 'functions\n{\n}', s, flags=re.S)
kv = sys.argv[2:]
for key, value in zip(kv[::2], kv[1::2]):
    s, n = re.subn(r'(?m)^%s\s+[^;]*;' % key, '%-15s %s;' % (key, value), s)
    if n == 0:
        s += '\n%-15s %s;\n' % (key, value)
open(c, 'w').write(s)
PY
}
# refine <blockMeshDict> <k>: every block's cell counts times k (the third only where it is more than one)
refine()
{
    python3 - "$1" "$2" << 'PY'
import re, sys
p, k = sys.argv[1], int(sys.argv[2])
s = open(p).read()
def sub(m):
    n = [int(x) for x in m.group(2).split()]
    n = [n[0]*k, n[1]*k, n[2]*k if n[2] > 1 else 1]
    return m.group(1) + '(%d %d %d)' % tuple(n)
s, c = re.subn(r'(hex\s*\([^)]*\)\s*(?:\w+\s*)?)\(\s*(\d+\s+\d+\s+\d+)\s*\)', sub, s)
if c == 0:
    sys.exit('refine: no block in ' + p)
open(p, 'w').write(s)
PY
}
residuals_off()
{
    python3 - "$1" << 'PY'
import re, sys
p = sys.argv[1]; s = open(p).read()
open(p, 'w').write(re.sub(r'residualControl\s*\{[^}]*\}', 'residualControl\n    {\n    }', s, flags=re.S))
PY
}
# schemes <fvSchemes> <python re> <replacement> ...: each pattern must match once
schemes()
{
    python3 - "$@" << 'PY'
import re, sys
p = sys.argv[1]; s = open(p).read()
kv = sys.argv[2:]
for pat, rep in zip(kv[::2], kv[1::2]):
    s, n = re.subn(pat, rep, s)
    if n != 1:
        sys.exit('schemes: %r matched %d times in %s' % (pat, n, p))
open(p, 'w').write(s)
PY
}
# arm <stage> <name> [NAME=VALUE ...]: a copy of the stage run through the front door; its exit code in <arm>/exit.txt
arm()
{
    local st=$1 a=$2
    shift 2
    rm -rf "${W:?}/$a"
    cp -r "$st" "$W/$a"
    rm -f "$W/$a"/constant/polyMesh/.brae_*
    ( cd "$W/$a" && env "$@" timeout 1500 "$BRAE" -case . > log.brae 2> err.brae
      echo $? > exit.txt )
}
timedirs()
{
    find "$1" -maxdepth 1 -mindepth 1 -type d -regextype posix-extended -regex '.*/[0-9][0-9.eE+-]*' ! -name 0 -printf '%f\n' \
        | sort -g | tr '\n' ' '
}
# same <a> <b>: every file of every written time directory of a, byte for byte in b; prints "<files> <differing>"
same()
{
    local t=0 n=0 d f
    for d in $(timedirs "$W/$1")
    do
        for f in $(cd "$W/$1/$d" && find . -type f | LC_ALL=C sort)
        do
            t=$((t + 1))
            cmp -s "$W/$1/$d/$f" "$W/$2/$d/$f" || n=$((n + 1))
        done
    done
    [ "$(timedirs "$W/$1")" = "$(timedirs "$W/$2")" ] || n=$((n + 1))
    echo "$t $n"
}
ran() { [ "$(cat "$W/$1/exit.txt" 2> /dev/null)" = 0 ]; }
said() { grep -aq -- "$2" "$W/$1/log.brae" "$W/$1/err.brae"; }
stage_pitz()
{
    local S=$1 SRC=$2 k=$3
    [ -d "$SRC" ] || { echo "SKIP: no tutorial at $SRC"; exit 77; }
    rm -rf "$S"
    mkdir -p "$S"
    cp -r "$SRC/0" "$SRC/constant" "$SRC/system" "$S/"
    [ "$k" -gt 1 ] && { refine "$S/system/blockMeshDict" "$k" || { echo "FAIL: refine"; exit 1; }; }
    ( cd "$S" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh $SRC"; exit 1; }
}
hdr() { printf 'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       %s;\n    object      %s;\n}\n\n' "$1" "$2"; }
# a periodic channel, 64 x 32 cells, pimpleFoam with Smagorinsky (cubeRootVol) and DEShybrid on U over a cellLimited grad(U);
# U starts from a vortex row on the uniform cell centres, so every gradient site sees a sheared field from the first step
stage_chan()
{
    local c=$1
    rm -rf "$c"
    mkdir -p "$c/system" "$c/constant" "$c/0"
    { hdr dictionary blockMeshDict; cat << 'EOF'
scale 1;
vertices ( (0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 0.1) (1 0 0.1) (1 1 0.1) (0 1 0.1) );
blocks ( hex (0 1 2 3 4 5 6 7) (64 32 1) simpleGrading (1 1 1) );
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
    } > "$c/system/blockMeshDict"
    { hdr dictionary controlDict; cat << 'EOF'
application     pimpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         0.2;
deltaT          0.01;
writeControl    timeStep;
writeInterval   10;
writeFormat     ascii;
writePrecision  17;
timePrecision   12;
adjustTimeStep  no;
libs            (turbulenceModelSchemes);
EOF
    } > "$c/system/controlDict"
    { hdr dictionary fvSchemes; cat << 'EOF'
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes
{
    default none;
    div(phi,U) Gauss DEShybrid linear linearUpwind grad(U) delta 0.65 1 1 0 1 1;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
EOF
    } > "$c/system/fvSchemes"
    { hdr dictionary fvSolution; cat << 'EOF'
solvers
{
    "(p|pFinal)" { solver PCG; preconditioner DIC; tolerance 1e-10; relTol 0; maxIter 5000; }
    "(U|UFinal)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-10; relTol 0; maxIter 5000; }
}
PIMPLE { nOuterCorrectors 2; nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }
EOF
    } > "$c/system/fvSolution"
    { hdr dictionary transportProperties; printf 'transportModel  Newtonian;\nnu              0.001;\n'; } \
        > "$c/constant/transportProperties"
    { hdr dictionary turbulenceProperties; cat << 'EOF'
simulationType  LES;
LES
{
    LESModel        Smagorinsky;
    turbulence      on;
    printCoeffs     on;
    delta           cubeRootVol;
    cubeRootVolCoeffs
    {
        deltaCoeff      2;
    }
}
EOF
    } > "$c/constant/turbulenceProperties"
    local pf
    for pf in "p zeroGradient [0 2 -2 0 0 0 0] 0" "nut calculated [0 2 -1 0 0 0 0] 0" "k zeroGradient [0 2 -2 0 0 0 0] 0"
    do
        set -- $pf
        { hdr volScalarField "$1"
          printf 'dimensions      %s %s %s %s %s %s %s;\n\ninternalField   uniform %s;\n\nboundaryField\n{\n' $3 $4 $5 $6 $7 $8 $9 "${10}"
          printf '    inlet\n    {\n        type            cyclic;\n    }\n    outlet\n    {\n        type            cyclic;\n    }\n'
          if [ "$2" = calculated ]
          then
              printf '    walls\n    {\n        type            calculated;\n        value           uniform 0;\n    }\n'
          else
              printf '    walls\n    {\n        type            %s;\n    }\n' "$2"
          fi
          printf '    frontAndBack\n    {\n        type            empty;\n    }\n}\n'
        } > "$c/0/$1"
    done
    python3 - "$c/0/U" << 'PY'
import math, sys
nx, ny = 64, 32
rows = []
for j in range(ny):
    for i in range(nx):
        x = (i + 0.5) / nx
        y = (j + 0.5) / ny
        ux = 1 + 0.5 * math.sin(2 * math.pi * x) * math.sin(math.pi * y)
        uy = 0.5 * math.cos(2 * math.pi * x) * math.sin(math.pi * y)
        rows.append('(%.17g %.17g 0)' % (ux, uy))
open(sys.argv[1], 'w').write(
    'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       volVectorField;\n    object      U;\n}\n\n'
    'dimensions      [0 1 -1 0 0 0 0];\n\ninternalField   nonuniform List<vector>\n%d\n(\n%s\n)\n;\n\nboundaryField\n{\n'
    '    inlet\n    {\n        type            cyclic;\n    }\n    outlet\n    {\n        type            cyclic;\n    }\n'
    '    walls\n    {\n        type            noSlip;\n    }\n    frontAndBack\n    {\n        type            empty;\n    }\n}\n'
    % (nx * ny, '\n'.join(rows)))
PY
    ( cd "$c" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh chanDES"; tail -5 "$c/log.blockMesh"; exit 1; }
}

S=$W/stage
# the sites each case's check arm must name, and those it must not (a site whose own form differs makes its own)
SITES=()
NOT_SITES=()
case $KIND in
    pitzDaily|pitzDailyLim|pitzDailyLV|pitzDailyLap|pitzDailyT)
        [ "$KIND" = pitzDailyT ] && SRC="$TUT/incompressible/pimpleFoam/RAS/pitzDaily" \
                                 || SRC="$TUT/incompressible/simpleFoam/pitzDaily"
        [ "$KIND" = pitzDailyT ] && k=2 || k=5
        stage_pitz "$S" "$SRC" $k
        if [ "$KIND" = pitzDailyT ]
        then
            edit "$S/system/controlDict" deltaT 5e-06 endTime 0.0001 adjustTimeStep no writeControl timeStep \
                 writeInterval 10 purgeWrite 0
        else
            edit "$S/system/controlDict" endTime 20 writeControl timeStep writeInterval 20 purgeWrite 0
            residuals_off "$S/system/fvSolution"
        fi
        SITES=("the predictor's linearUpwind gradient" "the predictor's non-orthogonal correction")
        case $KIND in
            pitzDailyLim|pitzDailyLap)
                schemes "$S/system/fvSchemes" \
                    'gradSchemes\s*\{[^}]*\}' 'gradSchemes\n{\n    default Gauss linear;\n    limited cellLimited Gauss linear 1;\n    grad(U) $limited;\n}' \
                    'div\(phi,U\)\s+[^;]+;' 'div(phi,U) bounded Gauss linearUpwind limited;' \
                    || { echo "FAIL: staging $KIND"; exit 1; }
                ;;
            pitzDailyLV)
                schemes "$S/system/fvSchemes" 'div\(phi,U\)\s+[^;]+;' 'div(phi,U) bounded Gauss limitedLinearV 1;' \
                    || { echo "FAIL: staging $KIND"; exit 1; }
                SITES=("limitedLinearV's limiter" "the predictor's non-orthogonal correction")
                ;;
        esac
        if [ "$KIND" = pitzDailyLap ]
        then
            schemes "$S/system/fvSchemes" \
                'laplacianSchemes\s*\{[^}]*\}' 'laplacianSchemes\n{\n    default Gauss linear limited corrected 0.33;\n}' \
                'snGradSchemes\s*\{[^}]*\}' 'snGradSchemes\n{\n    default limited corrected 0.33;\n}' \
                || { echo "FAIL: staging $KIND"; exit 1; }
        fi
        ;;
    chanDES)
        stage_chan "$S"
        SITES=("DEShybrid's factor" "the predictor's linearUpwind gradient" "the predictor's non-orthogonal correction")
        ;;
    rhoBox)
        SRC="$ROOT/validation/rhoBox"
        [ -d "$SRC" ] || { echo "SKIP: fixture $SRC missing"; exit 77; }
        rm -rf "$S"
        cp -r "$SRC" "$S"
        rm -rf "$S"/[1-9]* "$S"/log.*
        mkdir -p "$S/0" && cp "$S"/0.orig/* "$S/0/"
        refine "$S/system/blockMeshDict" 16 || { echo "FAIL: refine"; exit 1; }
        ( cd "$S" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }
        edit "$S/system/controlDict" endTime 40 writeControl timeStep writeInterval 40 purgeWrite 0
        residuals_off "$S/system/fvSolution"
        ;;
    pipeCyclic)
        SRC="$ROOT/validation/pipeCyclic"
        [ -f "$SRC/constant/polyMesh/owner" ] || { echo "SKIP: fixture $SRC missing"; exit 77; }
        rm -rf "$S"
        cp -r "$SRC" "$S"
        rm -rf "$S"/[1-9]* "$S"/0.[0-9]* "$S"/postProcessing "$S"/log.* "$S"/processor*
        sed -i '/useImplicit/d' "$S"/0/*
        edit "$S/system/controlDict" endTime 10 writeControl timeStep writeInterval 10 purgeWrite 0
        residuals_off "$S/system/fvSolution"
        # its outlet is inletOutlet, whose stored values the stress term reads and limitedLinearV's own form re-derives: the
        # limiter makes its own, and the non-orthogonal correction, left the only reader, makes its own after the matrix
        grep -q 'limitedLinearV' "$S/system/fvSchemes" && grep -q 'inletOutlet' "$S/0/U" \
            || { echo "FAIL: pipeCyclic is not the limitedLinearV case with an inletOutlet U"; exit 1; }
        NOT_SITES=("limitedLinearV's limiter" "the predictor's non-orthogonal correction")
        ;;
    *)
        echo "FAIL: no case $KIND"
        exit 1
        ;;
esac
cells=$(grep -a -m 1 -o 'nCells: *[0-9]*' "$S/constant/polyMesh/owner" | grep -o '[0-9]*$')
echo "== $KIND: $cells cells"

TRANSIENT=0
case $KIND in pitzDailyT|chanDES) TRANSIENT=1 ;; esac
arm "$S" off "${OFF[@]}"
[ "$TRANSIENT" = 1 ] && arm "$S" off2 "${OFF[@]}"
arm "$S" on BRAE_MEMX_VERBOSE=1
arm "$S" check BRAE_MEMX_VERBOSE=1 BRAE_GRADU_ONCE_CHECK=1
arm "$S" control-stale BRAE_CONTROL_GRADU_ONCE_STALE=1
arm "$S" control-stale-check BRAE_CONTROL_GRADU_ONCE_STALE=1 BRAE_GRADU_ONCE_CHECK=1
# the loop reads the held blocks where the linearUpwind family takes them
case $KIND in pitzDaily|pitzDailyLim|pitzDailyT|chanDES) arm "$S" control-gradu BRAE_CONTROL_PSTEP_GRADU_ALL=1 ;; esac
if [ "$KIND" = pitzDaily ]
then
    L=$W/stage-lsq
    rm -rf "$L"
    cp -r "$S" "$L"
    schemes "$L/system/fvSchemes" 'gradSchemes\s*\{[^}]*\}' 'gradSchemes\n{\n    default Gauss linear;\n    grad(U) leastSquares;\n}' \
        || { echo "FAIL: staging the leastSquares variant"; exit 1; }
    arm "$L" forced-lsq BRAE_MEMX_GRADU_ONCE=1
fi
for a in off on check
do
    ran "$a" && say "arm $a runs" ok || say "arm $a runs ($(tail -n 1 "$W/$a/err.brae" | cut -c1-120))" FAIL
done
[ "$fail" = 0 ] || { echo "FAIL: memx_gradu_identity $KIND"; exit 1; }

# the premises: each switch says where it acts on the profile's arm, none on the off arm
ACTS="BRAE_MEMX_GRADU_ONCE BRAE_MEMX_MOM_GLU BRAE_MEMX_MOM_MEMO"
[ "$KIND" = chanDES ] && ACTS="$ACTS BRAE_MEMX_MOM_DESHELD"
[ "$KIND" = pitzDailyLap ] && ACTS="$ACTS BRAE_MEMX_MOM3_LAPEARLY"
for s in $ACTS
do
    if said on "brae: memx: $s (memory profile single):" && ! said off "brae: memx: $s"
    then
        say "PREMISE  $s acts on the profile's arm, not on the off arm" ok
    else
        say "PREMISE  $s acts on the profile's arm, not on the off arm" FAIL
    fi
done
for site in "${SITES[@]}"
do
    said check "brae: BRAE_GRADU_ONCE_CHECK: $site takes the held grad(U), the bits of its own" \
        && say "PREMISE  under the check $site takes the held grad(U), bit for bit its own" ok \
        || say "PREMISE  under the check $site takes the held grad(U), bit for bit its own" FAIL
done
for site in "${NOT_SITES[@]}"
do
    ! said check "brae: BRAE_GRADU_ONCE_CHECK: $site takes the held grad(U)" \
        && say "PREMISE  under the check $site makes its own grad(U)" ok \
        || say "PREMISE  under the check $site makes its own grad(U)" FAIL
done
if [ "$TRANSIENT" = 1 ]
then
    read -r t n <<< "$(same off off2)"
    [ "$t" -gt 0 ] && [ "$n" = 0 ] && say "PREMISE  the off arm twice: $t files, $n differ" ok \
        || say "PREMISE  the off arm twice: $t files, $n differ (not reproducible here: byte identity cannot be asked)" FAIL
fi

# the gate
read -r t n <<< "$(same off on)"
[ "$t" -gt 0 ] && [ "$n" = 0 ] && say "on against off: $t written files, $n differ" ok \
    || say "on against off: $t written files, $n differ" FAIL
read -r t n <<< "$(same off check)"
[ "$t" -gt 0 ] && [ "$n" = 0 ] && say "the check arm against off: $t written files, $n differ" ok \
    || say "the check arm against off: $t written files, $n differ" FAIL
for c in control-stale control-gradu
do
    [ -d "$W/$c" ] || continue
    if ran "$c"
    then
        read -r t n <<< "$(same off "$c")"
        [ "$n" != 0 ] && say "CONTROL  $c: the run ends and $n of $t files differ" ok \
            || say "CONTROL  $c: the run ends and $n of $t files differ" FAIL
    else
        say "CONTROL  $c: the run stops (exit $(cat "$W/$c/exit.txt"))" ok
    fi
done
grep -q "CONTROL BRAE_CONTROL_GRADU_ONCE_STALE INJECTED" "$W/control-stale/log.brae" \
    && say "PREMISE  the stale control says it is injected" ok \
    || say "PREMISE  the stale control says it is injected" FAIL
! ran control-stale-check && said control-stale-check "BRAE_GRADU_ONCE_CHECK: the held grad(U) the stress term takes is not the one it makes" \
    && say "CONTROL  the stale tensor under the check: the run stops, refused by name" ok \
    || say "CONTROL  the stale tensor under the check: the run stops, refused by name" FAIL
if [ "$KIND" = pitzDaily ]
then
    ! ran forced-lsq && said forced-lsq "BRAE_MEMX_GRADU_ONCE=1: a leastSquares grad(U)" \
        && say "a forced BRAE_MEMX_GRADU_ONCE=1 on a leastSquares grad(U) is refused by name" ok \
        || say "a forced BRAE_MEMX_GRADU_ONCE=1 on a leastSquares grad(U) is refused by name" FAIL
fi
[ "$fail" = 0 ] && { echo "PASS: memx_gradu_identity $KIND"; exit 0; }
echo "FAIL: memx_gradu_identity $KIND"
exit 1
