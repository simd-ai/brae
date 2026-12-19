#!/usr/bin/env bash
# simpleFoam's meanVelocityForce state, <time>/uniform/<name>Properties, read and written as OpenFOAM v2412 does.
#
# WHAT IT HOLDS. meanVelocityForce's constructor reads `gradient` from the start's uniform/<name>Properties when the file
# exists (meanVelocityForce.C:104-117), and correct() writes gradP0_ + dGradP_ there at every write time (writeProps,
# :49-73, 186). simpleFoam calls fvOptions.correct(U) after the momentum solve and after the corrector (simpleFoam's UEqn.H:23,
# pEqn.H's last line), so it writes the file as pimpleFoam does; LES/periodicHill/steadyState is how the transient gets its
# start gradient. brae's simpleFoam read none (a restart started from 0) and wrote none.
#
# THE CASE, built here: a 2-D channel x in [0, 1], y in [0, 1], 20 x 16, its inlet and outlet a translational cyclic pair,
# noSlip walls, laminar, nu 0.01, p 0 and a periodic swirl in U at the start; meanVelocityForce on every cell, Ubar (1 0 0), SIMPLEC (consistent,
# U relaxed 0.9, as periodicHill/steadyState), every solve tight, written every iteration.
#
# ARMS
#   W  brae from 0 to NA: every entry of U p phi on its own scale (tests/pimple_entry_compare.py) within BOUND of OpenFOAM's,
#      and its NA/uniform/momentumSourceProperties holds OpenFOAM's gradient within BOUND (relative)
#   R  brae restarted from OpenFOAM's NA to NB, against OpenFOAM restarted from the same NA: U p phi and the NB gradient within
#      BOUND
# PREMISES: OpenFOAM's NA holds a nonzero gradient; OpenFOAM restarted from NA without the file is past 10 x BOUND off its
# restart with it (the file moves the run).
# CONTROL BRAE_CONTROL_MVF_GRADIENT_UNREAD=1 (neither read nor written, as before): R past 10 x BOUND, and W writes no file.
# MEASURED (Arrhenius 6906080): OpenFOAM's NA gradient 0.26459; its restart without the file 1.871e-03 off (p). W fields
# 3.632e-11, W gradient 1.001e-13; R fields 8.730e-11, R gradient 4.124e-13; the control's R 1.871e-03 and no file. BOUND
# 1e-8 is over 100 x the worst arm and under 1/100 of the control.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_SMVF_BOUND:-1e-8}
NA=5
NB=10
FIELDS='U p phi'
PROPS=uniform/momentumSourceProperties
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v simpleFoam > /dev/null 2>&1 || { echo "SKIP: simpleFoam not on PATH"; exit 77; }
W=${BRAE_SMVF_KEEP:-$(mktemp -d)}
[ -n "${BRAE_SMVF_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
le() { python3 -c "import sys; sys.exit(0 if float('$1') <= float('$2') else 1)"; }
gt() { python3 -c "import sys; sys.exit(0 if float('$1') > float('$2') else 1)"; }
hdr() { printf 'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       %s;\n    object      %s;\n}\n\n' "$1" "$2"; }
grad() { sed -n 's/^gradient[ \t]\+\([^;]*\);.*/\1/p' "$1" 2> /dev/null; }
# |a - b|/|b| of two gradients; nan when either is missing
relg() { python3 -c "
a, b = '$1', '$2'
print('%.3e' % (abs(float(a) - float(b))/abs(float(b))) if a and b and float(b) != 0 else 'nan')"; }
# the worst rel of <fields> at <times> (pimple_entry_compare.py's MAX line); nan, which passes neither judgement, when
# nothing was compared
worst()   # <reference case> <case> <times> <fields>
{
    python3 "$CMP" "$1" "$2" "$3" $4 2> /dev/null | awk '/^MAX/ { m = $2 " " $3 " " $4 " " $5 } END { print (m == "" ? "nan" : m) }'
}
judge()   # <label> <worst> [red]: within BOUND, or (red) past 10 x BOUND
{
    local w=$2
    if [ "$BOUND" = report ]; then say "$1 (worst $w)" INFO; return; fi
    if [ "${3:-}" = red ]; then
        gt "${w%% *}" "$(python3 -c "print(10*float('$BOUND'))")" && say "$1 red: $w, above 10 x $BOUND" PASS \
            || say "$1 red: $w, not above 10 x $BOUND" FAIL
    else
        le "${w%% *}" "$BOUND" && say "$1 within $BOUND ($w)" PASS || say "$1 within $BOUND ($w)" FAIL
    fi
}

# ---- the case
C=$W/case
mkdir -p "$C/system" "$C/constant" "$C/0"
{ hdr dictionary blockMeshDict; cat <<'EOF'
scale 1;
vertices ( (0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 0.1) (1 0 0.1) (1 1 0.1) (0 1 0.1) );
blocks ( hex (0 1 2 3 4 5 6 7) (20 16 1) simpleGrading (1 1 1) );
boundary
(
    inlet { type cyclic; neighbourPatch outlet; transform translational; separationVector (1 0 0); faces ( (0 4 7 3) ); }
    outlet { type cyclic; neighbourPatch inlet; transform translational; separationVector (-1 0 0); faces ( (1 2 6 5) ); }
    walls { type wall; faces ( (0 1 5 4) (3 7 6 2) ); }
    frontAndBack { type empty; faces ( (0 3 2 1) (4 5 6 7) ); }
);
EOF
} > "$C/system/blockMeshDict"
{ hdr dictionary controlDict; cat <<EOF
application     simpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         $NA;
deltaT          1;
writeControl    timeStep;
writeInterval   1;
writeFormat     ascii;
writePrecision  17;
EOF
} > "$C/system/controlDict"
{ hdr dictionary fvSchemes; cat <<'EOF'
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linear;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
EOF
} > "$C/system/fvSchemes"
{ hdr dictionary fvSolution; cat <<'EOF'
solvers
{
    p { solver PCG; preconditioner DIC; tolerance 1e-12; relTol 0; maxIter 5000; }
    U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0; maxIter 5000; }
}
SIMPLE { nNonOrthogonalCorrectors 0; consistent yes; pRefCell 0; pRefValue 0; }
relaxationFactors { equations { U 0.9; } }
EOF
} > "$C/system/fvSolution"
{ hdr dictionary fvOptions; cat <<'EOF'
momentumSource
{
    type            meanVelocityForce;
    selectionMode   all;
    fields          (U);
    Ubar            (1 0 0);
}
EOF
} > "$C/system/fvOptions"
{ hdr dictionary transportProperties; printf 'transportModel  Newtonian;\nnu              0.01;\n'; } > "$C/constant/transportProperties"
{ hdr dictionary turbulenceProperties; printf 'simulationType  laminar;\n'; } > "$C/constant/turbulenceProperties"
for f in U p; do
    if [ $f = U ]; then cls=volVectorField; dim='[0 1 -1 0 0 0 0]'; v='uniform (0 0 0)'; wall=noSlip; else cls=volScalarField; dim='[0 2 -2 0 0 0 0]'; v='uniform 0'; wall=zeroGradient; fi
    { hdr $cls $f; printf 'dimensions      %s;\n\ninternalField   %s;\n\nboundaryField\n{\n' "$dim" "$v"
      printf '    inlet\n    {\n        type            cyclic;\n    }\n    outlet\n    {\n        type            cyclic;\n    }\n'
      printf '    walls\n    {\n        type            %s;\n    }\n    frontAndBack\n    {\n        type            empty;\n    }\n}\n' "$wall"
    } > "$C/0/$f"
done
( cd "$C" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: meshing the channel"; tail -5 "$C/log.blockMesh"; exit 1; }
# A periodic swirl on the start, so the pressure carries a field the codes can disagree on: the body force alone drives
# a channel with a uniform pressure, round-off in both codes. The one block's cells are numbered x first, at the centres
# ((i + 0.5)/20, (j + 0.5)/16)
python3 - "$C/0/U" <<'PY' || { echo "FAIL: the starting U"; exit 1; }
import math
import sys
p = sys.argv[1]
rows = []
for j in range(16):
    for i in range(20):
        x = (i + 0.5)/20
        y = (j + 0.5)/16
        rows.append('(%.17g %.17g 0)' % (0.5*math.sin(2*math.pi*x)*math.sin(math.pi*y), 0.5*math.cos(2*math.pi*x)*math.sin(math.pi*y)))
u = open(p).read()
old = 'internalField   uniform (0 0 0);'
assert u.count(old) == 1
open(p, 'w').write(u.replace(old, 'internalField   nonuniform List<vector>\n%d\n(\n%s\n)\n;' % (len(rows), '\n'.join(rows))))
PY

endat() { sed -i -E "s/^(startTime[ \t]+)[^;]*;/\1$2;/; s/^(endTime[ \t]+)[^;]*;/\1$3;/" "$1/system/controlDict"; }
ofrun() { ( cd "$1" && simpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM in $1"; tail -5 "$1/log"; exit 1; }; }
brrun()   # <case> [VAR=value ...]: 0 when it ran
{
    local d=$1
    shift
    ( cd "$d" && env "$@" timeout 1200 "$BIN" -case . > log 2>&1 )
}
# a restart from OpenFOAM's NA: the case, OpenFOAM's NA, run to NB
restart()   # <dir> [no-props]
{
    mkdir -p "$1"
    cp -r "$C/system" "$C/constant" "$1/"
    cp -r "$W/of/$NA" "$1/$NA"
    [ "${2:-}" = no-props ] && rm -f "$1/$NA/$PROPS"
    endat "$1" "$NA" "$NB"
}

# ---- OpenFOAM: 0 to NA, then restarted from its NA with and without the file
cp -r "$C" "$W/of"
ofrun "$W/of"
gOF=$(grad "$W/of/$NA/$PROPS")
[ -n "$gOF" ] && gt "$(python3 -c "print(abs($gOF))")" 0 && say "premise: OpenFOAM's $NA holds a gradient ($gOF)" PASS \
    || say "premise: OpenFOAM's $NA holds a nonzero gradient ('$gOF')" FAIL
restart "$W/ofR"
ofrun "$W/ofR"
restart "$W/ofR0" no-props
ofrun "$W/ofR0"
judge "premise: OpenFOAM restarted without the file against with it" "$(worst "$W/ofR" "$W/ofR0" "$NB" "$FIELDS")" red

# ---- W: brae from 0 to NA
cp -r "$C" "$W/bW"
if brrun "$W/bW"; then
    judge "W: brae 0 to $NA, U p phi at $NA" "$(worst "$W/of" "$W/bW" "$NA" "$FIELDS")"
    judge "W: brae's $NA/$PROPS gradient ($(grad "$W/bW/$NA/$PROPS"))" "$(relg "$(grad "$W/bW/$NA/$PROPS")" "$gOF")"
else
    say "W: brae ran ($(tail -2 "$W/bW/log" | tr '\n' ' '))" FAIL
fi

# ---- R: brae restarted from OpenFOAM's NA
restart "$W/bR"
if brrun "$W/bR"; then
    judge "R: brae from OpenFOAM's $NA to $NB, U p phi at $NB" "$(worst "$W/ofR" "$W/bR" "$NB" "$FIELDS")"
    judge "R: brae's $NB gradient" "$(relg "$(grad "$W/bR/$NB/$PROPS")" "$(grad "$W/ofR/$NB/$PROPS")")"
else
    say "R: brae ran ($(tail -2 "$W/bR/log" | tr '\n' ' '))" FAIL
fi

# ---- the control: neither read nor written
restart "$W/cR"
if brrun "$W/cR" BRAE_CONTROL_MVF_GRADIENT_UNREAD=1; then
    judge "CONTROL MVF_GRADIENT_UNREAD on R" "$(worst "$W/ofR" "$W/cR" "$NB" "$FIELDS")" red
    [ ! -e "$W/cR/$NB/$PROPS" ] && say "CONTROL MVF_GRADIENT_UNREAD writes no $PROPS" PASS \
        || say "CONTROL MVF_GRADIENT_UNREAD writes no $PROPS" FAIL
else
    say "CONTROL MVF_GRADIENT_UNREAD ran ($(tail -2 "$W/cR/log" | tr '\n' ' '))" FAIL
fi
[ "$fail" = 0 ] && echo PASS || echo FAIL
exit "$fail"
