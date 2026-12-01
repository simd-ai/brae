#!/usr/bin/env bash
# A translational cyclicAMI on pimpleFoam's device driver, against OpenFOAM v2412.
#
# WHAT IT HOLDS. cyclicAMIPolyPatch reads a translational pair's separationVector MUST_READ (cyclicAMIPolyPatch.C:733-735) and
# moves the neighbour's points by it before building the AMI (resetAMI, transformPosition). brae took the difference of the two
# patches' mean face centres instead, which is the period only where both sides are faceted alike.
#
# THE ARM, built here: a 2-D channel x in [0, 1], y in [0, 1], laminar, its inlet and outlet a translational cyclicAMI pair
# (separationVector (1 0 0) and (-1 0 0)); the cells' y-edges graded 4 at x = 0 and 1 at x = 1, so the two sides do not match
# and their mean face centres differ in y. Three steps at deltaT 0.01, every solve tight; every entry of p and U (the AMI
# patches' own included) on the larger of its own and its field's internal scale, rel <= BOUND.
# CONTROL: BRAE_CONTROL_AMI_INFERRED_SEPARATION=1 (the centroid difference, as before) must exceed BOUND or be refused by brae's
# coverage check -- the shifted target leaves faces uncovered, which is what develop did with this case.
# MEASURED (Arrhenius 5980041): A1 1.8e-11, so BOUND 2e-10 is a decade over it; the control refused (2 of 16 outlet faces under
# 99% covered).
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=2e-10
REPORT=${BRAE_ATR_REPORT:-}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_ATR_KEEP:-$(mktemp -d)}
[ -n "${BRAE_ATR_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-96s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

# the gate's measure over a comparison file and a set of fields, "<worst> <worst p>": each patch entry on the larger of its own
# scale and its field's internal one (header), the AMI patches' own entries included
worst()
{
    python3 - "$@" <<'EOF'
import sys
want = set(sys.argv[2:])
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
# a missing file, an entry written on one side only, sizes that differ: no rel, and never a pass
worst = float('inf') if len(rows) != len(lines) or not rows else 0.0
pw = 0.0
for r in rows:
    if r[1] not in want:
        continue
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[2] != 'internal':
        sc = max(sc, internal.get((r[0], r[1]), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    worst = max(worst, rel)
    if r[1] == 'p':
        pw = max(pw, rel)
print('%.3e %.3e' % (worst, pw))
EOF
}

# ---- the channel
C=$W/chan
mkdir -p "$C/system" "$C/constant" "$C/0"
hdr() { printf 'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       %s;\n    object      %s;\n}\n' "$1" "$2"; }
{ hdr dictionary blockMeshDict; cat <<'EOF'
scale 1;
vertices ( (0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 0.1) (1 0 0.1) (1 1 0.1) (0 1 0.1) );
blocks ( hex (0 1 2 3 4 5 6 7) (20 16 1) edgeGrading (1 1 1 1  4 1 1 4  1 1 1 1) );
boundary
(
    inlet
    {
        type cyclicAMI;
        neighbourPatch outlet;
        transform translational;
        separationVector (1 0 0);
        faces ( (0 4 7 3) );
    }
    outlet
    {
        type cyclicAMI;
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
{ hdr dictionary controlDict; cat <<'EOF'
application     pimpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         0.03;
deltaT          0.01;
writeControl    timeStep;
writeInterval   1;
writeFormat     ascii;
writePrecision  17;
EOF
} > "$C/system/controlDict"
{ hdr dictionary fvSchemes; cat <<'EOF'
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) Gauss linear; div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
EOF
} > "$C/system/fvSchemes"
{ hdr dictionary fvSolution; cat <<'EOF'
solvers
{
    "(p|pFinal)" { solver PCG; preconditioner DIC; tolerance 1e-12; relTol 0; maxIter 5000; }
    "(U|UFinal)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0; maxIter 5000; }
}
PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 1; pRefCell 0; pRefValue 0; }
EOF
} > "$C/system/fvSolution"
{ hdr dictionary transportProperties; printf 'transportModel  Newtonian;\nnu              0.01;\n'; } > "$C/constant/transportProperties"
{ hdr dictionary turbulenceProperties; printf 'simulationType  laminar;\n'; } > "$C/constant/turbulenceProperties"
{ hdr volVectorField U; printf 'dimensions      [0 1 -1 0 0 0 0];\ninternalField   uniform (1 0 0);\nboundaryField\n{\n    "(inlet|outlet)" { type cyclicAMI; value uniform (1 0 0); }\n    walls { type noSlip; }\n    frontAndBack { type empty; }\n}\n'; } > "$C/0/U"
{ hdr volScalarField p; printf 'dimensions      [0 2 -2 0 0 0 0];\ninternalField   uniform 0;\nboundaryField\n{\n    "(inlet|outlet)" { type cyclicAMI; value uniform 0; }\n    walls { type zeroGradient; }\n    frontAndBack { type empty; }\n}\n'; } > "$C/0/p"
( cd "$C" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: meshing the channel"; tail -5 "$C/log.blockMesh"; exit 1; }
grep -q 'separationVector' "$C/constant/polyMesh/boundary" || { echo "FAIL: the boundary file has no separationVector"; exit 1; }

cp -r "$C" "$C-of"
cp -r "$C" "$C-br"
( cd "$C-of" && nice -n 10 pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM on the channel"; tail -5 "$C-of/log"; exit 1; }
T=$(cd "$C-of" && ls -d [0-9]* | grep -E '^[0-9.e+-]+$' | grep -v '^0$' | sort -g | paste -sd,)
if ( cd "$C-br" && "$BIN" -case . > log 2>&1 ); then
    python3 "$CMP" "$C-of" "$C-br" "$T" p U > "$W/br.cmp"
    sed 's/^/      /' "$W/br.cmp"
    read -r m mp < <(worst "$W/br.cmp" p U)
    if [ -n "$REPORT" ]; then
        say "A1: translational cyclicAMI channel, every entry of p,U at $T, rel $m (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$m') <= float('$BOUND') else 1)" \
            && say "A1: translational cyclicAMI channel, every entry of p,U at $T within $BOUND (worst $m)" PASS \
            || say "A1: translational cyclicAMI channel, every entry of p,U at $T within $BOUND (worst $m)" FAIL
    fi
else
    say "A1: translational cyclicAMI channel: brae runs ($(grep -v NOTICE "$C-br/log" | tail -1))" FAIL
fi

# the control: the centroid difference, either refused by the coverage check or off OpenFOAM
cp -r "$C" "$C-ctl"
if ( cd "$C-ctl" && env BRAE_CONTROL_AMI_INFERRED_SEPARATION=1 "$BIN" -case . > log 2>&1 ); then
    python3 "$CMP" "$C-of" "$C-ctl" "$T" p U > "$W/ctl.cmp"
    read -r r rp < <(worst "$W/ctl.cmp" p U)
    if [ -n "$REPORT" ]; then
        say "control AMI_INFERRED_SEPARATION: ran, rel $r (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$r') > float('$BOUND') else 1)" \
            && say "control AMI_INFERRED_SEPARATION: A1 goes red (rel $r)" PASS \
            || say "control AMI_INFERRED_SEPARATION: A1 goes red (rel $r)" FAIL
    fi
elif grep -q 'source faces are less than 99% covered' "$C-ctl/log"; then
    say "control AMI_INFERRED_SEPARATION: refused by the coverage check (the shifted target leaves faces uncovered)" PASS
else
    say "control AMI_INFERRED_SEPARATION: red ($(grep -v NOTICE "$C-ctl/log" | tail -1))" FAIL
fi

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
