#!/usr/bin/env bash
# fvc::ddtCorr across a rotational cyclic, on pimpleFoam's device driver, against OpenFOAM v2412.
#
# WHAT IT HOLDS. pEqn.H's fvc::ddtCorr(U, phi) takes, on every face, phi.oldTime() less the face flux of U.oldTime()
# (EulerDdtScheme::fvcDdtPhiCorr, backwardDdtScheme::fvcDdtPhiCorr). On a cyclic that flux is fvc::dotInterpolate(Sf, U.oldTime()),
# whose neighbour value is cyclicFvPatchField::patchNeighbourField: the neighbour cell's vector turned by forwardT when the
# pair is rotational (cyclicFvPatchField.C:131-160). ddtCouplingCoeff does not zero it on a cyclic (ddtScheme.C:174-185). brae
# built that flux, and backward's older one, with the neighbour's vector as it stands (advanceTime), so a rotational pair's
# correction compared the old flux with another field's. CrankNicolson's form (CrankNicolsonDdtScheme::fvcDdtPhiCorr) also
# takes the flux of ddtCorrDdt0(U), the same dotInterpolate, so the same turn; brae refused it by name across a rotational pair.
#
# THE CASE, built here: validation/cyclicWedge's 30-degree annular sector (r 1 to 2, axis z, rotational cyclic sides, walls,
# 2-D) at 24 x 12 cells; laminar, nu 0.01; U a swirl periodic over the sector, f(r) ((1 + 0.3 sin 12t) e_t + 0.3 cos 12t e_r),
# f(r) = sin(pi (r - 1)); p's reference in cell 0; tight solves; six steps of 0.01, every step written at 17 digits.
#
# ARMS, every write, every entry of U p phi on the larger of its own and its field's internal scale:
#   P   premise: OpenFOAM with ddtCorr against OpenFOAM without, under Euler, past 10 x BOUND (the case can see the term)
#   E   Euler: brae against OpenFOAM within BOUND
#   B   backward: brae against OpenFOAM within BOUND
#   C9  CrankNicolson 0.9: brae against OpenFOAM within CNBOUND;  C1  CrankNicolson 1 the same
#   R9  CrankNicolson 0.9, brae from its own third write against OpenFOAM's restart from its own, within CNBOUND
#   B9  OpenFOAM from brae's third write against the same, within CNBOUND
#   PC  premise: OpenFOAM's CrankNicolson 0.9 against its Euler, past 10 x CNBOUND
#   RM  CrankNicolson 0.9 on the sector moved whole (solidBody, oscillatingLinearMotion), a moving mesh with a cyclic whose
#       correction reads the pair's ddtCorrDdt0(Uf): brae against OpenFOAM within RMBOUND (refused by name before)
# CONTROLS, each past 10 x its arm's bound: BRAE_CONTROL_ROTATIONAL_PAIR_UOLD_UNROTATED=1 (U.oldTime()'s neighbour vector
# unturned, as before) on E and on B; BRAE_CONTROL_ROTATIONAL_PAIR_DDT0U_UNROTATED=1 (ddtCorrDdt0(U)'s unturned) on C9;
# BRAE_CONTROL_CN_PAIR_OMITTED=1 (CrankNicolson's correction omitted on every face, as before #180) on C9;
# BRAE_CONTROL_CN_MOVING_PAIR_DUFDT0_ZERO=1 (the pair's ddtCorrDdt0(Uf) held zero) on RM.
# MEASURED (Arrhenius 6210922, GH200), worst entry of each arm: E 2.1e-13, B 7.0e-13; develop 37.3 and 56.1 (its continuity
# error 0.20 at the sixth step, the fix's 3e-15), the control 37.3 and 56.1; premise ddtCorr 0.52, backward against Euler 1.07.
# BOUND ten times the worst, 8e-12. CrankNicolson (Arrhenius 6224989): C9 6.1e-13, C1 8.6e-13, R9 5.0e-13, B9 5.1e-13; develop
# refused them by name; the controls 8.3 (DDT0U_UNROTATED) and 8.0 (CN_PAIR_OMITTED); premise 1.32. CNBOUND ten times the
# worst, 9e-12. RM (Arrhenius 6266018, after the pair's ddtCorrDdt0(Uf) was carried): 1.25e-11, RMBOUND 2e-10; develop
# refused it by name. BRAE_RCD_BOUND=report prints every figure and judges none (how the bounds are measured); BRAE_RCD_KEEP keeps the
# work directory. Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_RCD_BOUND:-8e-12}
CNBOUND=${BRAE_RCD_CNBOUND:-9e-12}
RMBOUND=${BRAE_RCD_RMBOUND:-2e-10}
[ "$BOUND" = report ] && CNBOUND=report
FIELDS='U p phi'
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_RCD_KEEP:-$(mktemp -d)}
[ -n "${BRAE_RCD_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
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
judge()   # <label> <bound> <reference case> <case>
{
    local w
    w=$(worst "$3" "$4" "$(tlist "$3")" "$FIELDS")
    if [ "$2" = report ]; then say "$1 (worst $w)" INFO; return; fi
    le "${w%% *}" "$2" && say "$1 within $2 (worst $w)" PASS || say "$1 within $2 (worst $w)" FAIL
}
red()   # <label> <arm's bound> <reference case> <case>: a control or premise must move its arm past 10 x the bound
{
    local w
    w=$(worst "$3" "$4" "$(tlist "$3")" "$FIELDS")
    if [ "$2" = report ]; then say "$1 (worst $w)" INFO; return; fi
    gt "${w%% *}" "$(python3 -c "print(10*float('$2'))")" && say "$1 red: worst $w, above 10 x $2" PASS \
        || say "$1 red: worst $w, not above 10 x $2" FAIL
}
hdr() { printf 'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       %s;\n    object      %s;\n}\n\n' "$1" "$2"; }

# ---- the case -------------------------------------------------------------------------------------------------------------
C=$W/case
mkdir -p "$C/system" "$C/constant" "$C/0"
sed -E 's/\(8 6 1\)/(24 12 1)/' "$ROOT/validation/cyclicWedge/system/blockMeshDict" > "$C/system/blockMeshDict"
grep -q '(24 12 1)' "$C/system/blockMeshDict" || { echo "FAIL: cyclicWedge's blockMeshDict no longer says (8 6 1)"; exit 1; }
grep -q 'transform rotational' "$C/system/blockMeshDict" || { echo "FAIL: cyclicWedge's sides are no longer rotational"; exit 1; }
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
} > "$C/system/controlDict"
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
} > "$C/system/fvSchemes"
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
} > "$C/system/fvSolution"
{ hdr dictionary transportProperties; printf 'transportModel  Newtonian;\nnu              0.01;\n'; } > "$C/constant/transportProperties"
{ hdr dictionary turbulenceProperties; printf 'simulationType  laminar;\n'; } > "$C/constant/turbulenceProperties"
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
} > "$C/0/p"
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
} > "$C/0/U"
( cd "$C" && blockMesh > log.blockMesh 2>&1 && postProcess -func writeCellCentres -time 0 > log.centres 2>&1 ) \
    || { echo "FAIL: meshing the sector"; tail -3 "$C"/log.*; exit 1; }
python3 - "$C" <<'EOF' || { echo "FAIL: writing the swirl"; exit 1; }
import math
import re
import sys
c = sys.argv[1]
t = open(c + '/0/C').read()
i = t.index('internalField')
n = int(re.search(r'nonuniform List<vector>\s*(\d+)', t[i:]).group(1))
body = t[t.index('(', t.index(str(n), i)) + 1:]
pts = re.findall(r'\(([^()]+)\)', body)[:n]
out = []
for p in pts:
    x, y, _ = (float(v) for v in p.split())
    r = math.hypot(x, y)
    th = math.atan2(y, x)
    f = math.sin(math.pi*(r - 1.0))
    ut = f*(1.0 + 0.3*math.sin(12.0*th))
    ur = f*0.3*math.cos(12.0*th)
    out.append('(%.17g %.17g 0)' % (ur*math.cos(th) - ut*math.sin(th), ur*math.sin(th) + ut*math.cos(th)))
u = open(c + '/0/U').read()
u = u.replace('internalField   uniform (0 0 0);', 'internalField   nonuniform List<vector>\n%d\n(\n%s\n)\n;' % (n, '\n'.join(out)))
open(c + '/0/U', 'w').write(u)
EOF
rm -f "$C"/0/C "$C"/0/Cx "$C"/0/Cy "$C"/0/Cz "$C"/0/V
echo "  the sector: $(grep -m1 -E 'nCells' "$C/log.blockMesh" | tr -s ' ') cells, rotational cyclic sides"

ddt()   # <case> <scheme>
{
    sed -i -E "s/ddtSchemes \{ default [^;]+; \}/ddtSchemes { default $2; }/" "$1/system/fvSchemes"
    grep -q "ddtSchemes { default $2; }" "$1/system/fvSchemes" || { echo "FAIL: setting $2 in $1"; exit 1; }
}

# ---- P: the case can see the term -----------------------------------------------------------------------------------------
cp -r "$C" "$W/of_e"
ofrun "$W/of_e"
cp -r "$C" "$W/of_nc"
sed -i -E 's/^( *)pRefValue( +)0;/\1pRefValue\20;\n\1ddtCorr         no;/' "$W/of_nc/system/fvSolution"
grep -q 'ddtCorr *no;' "$W/of_nc/system/fvSolution" || { echo "FAIL: setting ddtCorr no"; exit 1; }
ofrun "$W/of_nc"
red "P: OpenFOAM's Euler with ddtCorr against without" "$BOUND" "$W/of_e" "$W/of_nc"

# ---- E and B -------------------------------------------------------------------------------------------------------------
cp -r "$C" "$W/b_e"
brrun "$W/b_e" || say "E: brae runs Euler ($(grep -v NOTICE "$W/b_e/log" | tail -1 | cut -c1-120))" FAIL
judge "E: Euler across the rotational cyclic, brae against OpenFOAM, six steps" "$BOUND" "$W/of_e" "$W/b_e"
cp -r "$C" "$W/bw"
ddt "$W/bw" backward
cp -r "$W/bw" "$W/of_b"
ofrun "$W/of_b"
red "P: OpenFOAM's backward against its Euler (the scheme is seen)" "$BOUND" "$W/of_b" "$W/of_e"
cp -r "$W/bw" "$W/b_b"
brrun "$W/b_b" || say "B: brae runs backward ($(grep -v NOTICE "$W/b_b/log" | tail -1 | cut -c1-120))" FAIL
judge "B: backward across the rotational cyclic, brae against OpenFOAM, six steps" "$BOUND" "$W/of_b" "$W/b_b"

# ---- C9, C1, R9, B9: CrankNicolson across the rotational cyclic -----------------------------------------------------------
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
cp -r "$C" "$W/cn"
ddt "$W/cn" "CrankNicolson 0.9"
cp -r "$W/cn" "$W/of_c"
ofrun "$W/of_c"
red "PC: OpenFOAM's CrankNicolson 0.9 against its Euler (the scheme is seen)" "$CNBOUND" "$W/of_c" "$W/of_e"
cp -r "$W/cn" "$W/b_c"
brrun "$W/b_c" || say "C9: brae runs CrankNicolson 0.9 ($(grep -v NOTICE "$W/b_c/log" | tail -1 | cut -c1-120))" FAIL
judge "C9: CrankNicolson 0.9 across the rotational cyclic, brae against OpenFOAM, six steps" "$CNBOUND" "$W/of_c" "$W/b_c"
cp -r "$C" "$W/cn1"
ddt "$W/cn1" "CrankNicolson 1"
cp -r "$W/cn1" "$W/of_c1"
ofrun "$W/of_c1"
cp -r "$W/cn1" "$W/b_c1"
brrun "$W/b_c1" || say "C1: brae runs CrankNicolson 1 ($(grep -v NOTICE "$W/b_c1/log" | tail -1 | cut -c1-120))" FAIL
judge "C1: CrankNicolson 1 across the rotational cyclic, brae against OpenFOAM, six steps" "$CNBOUND" "$W/of_c1" "$W/b_c1"
T3=$(tlist "$W/of_c" | cut -d, -f3)
if [ "$T3" != "$(tlist "$W/b_c" | cut -d, -f3)" ]
then
    say "R9, B9: brae's third write '$(tlist "$W/b_c" | cut -d, -f3)', OpenFOAM's $T3 (no restart to judge)" FAIL
else
    seed "$W/cn" "$W/of_c" "$T3" "$W/of_cr"
    ofrun "$W/of_cr"
    OREF=$(after "$W/of_cr" "$T3")
    seed "$W/cn" "$W/b_c" "$T3" "$W/b_cr"
    brrun "$W/b_cr" || say "R9: brae restarts from its own write ($(grep -v NOTICE "$W/b_cr/log" | tail -1 | cut -c1-100))" FAIL
    judge "R9: CrankNicolson 0.9, brae from its own write $T3 against OpenFOAM from its own" "$CNBOUND" "$OREF" "$(after "$W/b_cr" "$T3")"
    seed "$W/cn" "$W/b_c" "$T3" "$W/of_cb"
    ofrun "$W/of_cb"
    judge "B9: CrankNicolson 0.9, OpenFOAM from brae's write $T3 against OpenFOAM from its own" "$CNBOUND" "$OREF" "$(after "$W/of_cb" "$T3")"
fi

# ---- RM: CrankNicolson on a moving mesh with a cyclic, against OpenFOAM ---------------------------------------------------
cp -r "$C" "$W/rm"
ddt "$W/rm" "CrankNicolson 0.9"
# the walls move with the mesh: noSlip there leaves a closed domain whose mesh flux adjustPhi cannot balance
sed -i -E 's/\{ type noSlip; \}/{ type movingWallVelocity; value uniform (0 0 0); }/' "$W/rm/0/U"
[ "$(grep -c 'movingWallVelocity' "$W/rm/0/U")" = 2 ] || { echo "FAIL: setting the sector's walls moving"; exit 1; }
{ hdr dictionary dynamicMeshDict; cat <<'EOF'
dynamicFvMesh   dynamicMotionSolverFvMesh;
motionSolverLibs (fvMotionSolvers);
motionSolver    solidBody;
solidBodyCoeffs
{
    cellZone        all;
    solidBodyMotionFunction oscillatingLinearMotion;
    oscillatingLinearMotionCoeffs
    {
        amplitude       (1e-3 0 0);
        omega           10;
    }
}
EOF
} > "$W/rm/constant/dynamicMeshDict"
{ hdr dictionary topoSetDict; printf 'actions\n(\n    { name all; type cellZoneSet; action new; source boxToCell; box (-9 -9 -9) (9 9 9); }\n);\n'; } \
    > "$W/rm/system/topoSetDict"
( cd "$W/rm" && topoSet > log.topoSet 2>&1 ) || { echo "FAIL: topoSet on the sector"; tail -3 "$W/rm/log.topoSet"; exit 1; }
# a moving mesh's CorrectPhi solves pcorr with pcorrFinal's controls (CorrectPhi.C:108-110), which OpenFOAM requires
python3 - "$W/rm/system/fvSolution" <<'EOF' || { echo "FAIL: adding pcorr to the moved sector"; exit 1; }
import sys
s = open(sys.argv[1]).read()
j = s.index('{', s.index('solvers'))
add = '\n    "(pcorr|pcorrFinal)" { solver PCG; preconditioner DIC; tolerance 1e-13; relTol 0; maxIter 5000; }'
open(sys.argv[1], 'w').write(s[:j + 1] + add + s[j + 1:])
EOF
cp -r "$W/rm" "$W/of_rm"
cp -r "$W/rm" "$W/k_rm"
ofrun "$W/of_rm"
if brrun "$W/rm"
then
    judge "RM: CrankNicolson 0.9 on the sector moved whole, brae against OpenFOAM, six steps" "$RMBOUND" "$W/of_rm" "$W/rm"
    if brrun "$W/k_rm" BRAE_CONTROL_CN_MOVING_PAIR_DUFDT0_ZERO=1
    then
        red "control CN_MOVING_PAIR_DUFDT0_ZERO on RM" "$RMBOUND" "$W/of_rm" "$W/k_rm"
    else
        say "control CN_MOVING_PAIR_DUFDT0_ZERO on RM: brae runs ($(grep -v NOTICE "$W/k_rm/log" | tail -1 | cut -c1-90))" FAIL
    fi
else
    say "RM: brae runs CrankNicolson 0.9 on the sector moved whole ($(grep -v NOTICE "$W/rm/log" | tail -1 | cut -c1-90))" FAIL
fi
# ---- the control ---------------------------------------------------------------------------------------------------------
cp -r "$C" "$W/k_e"
brrun "$W/k_e" BRAE_CONTROL_ROTATIONAL_PAIR_UOLD_UNROTATED=1 || say "control on E: brae runs" FAIL
red "control ROTATIONAL_PAIR_UOLD_UNROTATED on E" "$BOUND" "$W/of_e" "$W/k_e"
cp -r "$W/bw" "$W/k_b"
brrun "$W/k_b" BRAE_CONTROL_ROTATIONAL_PAIR_UOLD_UNROTATED=1 || say "control on B: brae runs" FAIL
red "control ROTATIONAL_PAIR_UOLD_UNROTATED on B" "$BOUND" "$W/of_b" "$W/k_b"
for v in ROTATIONAL_PAIR_DDT0U_UNROTATED CN_PAIR_OMITTED; do
    cp -r "$W/cn" "$W/k_$v"
    brrun "$W/k_$v" "BRAE_CONTROL_$v=1" || { say "control $v on C9: brae runs ($(grep -v NOTICE "$W/k_$v/log" | tail -1 | cut -c1-90))" FAIL; continue; }
    red "control $v on C9" "$CNBOUND" "$W/of_c" "$W/k_$v"
done

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
