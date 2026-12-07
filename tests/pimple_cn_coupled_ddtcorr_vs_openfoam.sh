#!/usr/bin/env bash
# CrankNicolson's fvc::ddtCorr on a static mesh with a cyclic or cyclicAMI pair, against OpenFOAM v2412.
#
# WHAT IT HOLDS. CrankNicolsonDdtScheme::fvcDdtPhiCorr (CrankNicolsonDdtScheme.C:1262-1320) corrects
#     ddtCouplingCoeff*((rDtCoef*phi_o + offCentre(dphidt0)) - (Sf & interpolate(rDtCoef*U_o + offCentre(ddt0))))
# on every face where fvcDdtPhiCoeff leaves the coefficient: it is zeroed where U fixes its value and on a cyclicAMI
# (ddtScheme.C:174-185), not on a cyclic. ddtCorrDdt0(phi) carries the pair's faces with the rest, and OpenFOAM writes and
# reads their values (coupledFvsPatchField.C:106-110, .H:89); phi_0's pair values are the old-old flux a restart reads.
# brae omitted the correction on EVERY face of a mesh with such a pair, under a notice.
#
# THE CASES, built here: a 2-D channel x in [0, 1], y in [0, 1], laminar (nu 0.01) between noSlip walls, its inlet and outlet
# a translational pair: CYC a cyclic on a 20 x 16 mesh, AMI a cyclicAMI whose sides do not match (the y-edges graded 4 at
# x = 0, 1 at x = 1). U starts as (1 + A s c, A s' s'', 0) with A = 0.5, s = sin(2 pi x), c = sin(pi y), s' = cos(2 pi x),
# s'' = sin(pi y), periodic in x and zero at the walls past the mean: from uniform (1 0 0) the flow stays uniform along x, p
# stays at round-off (1e-14) and a correction omitted on every face matches OpenFOAM as well as one applied (Arrhenius
# 6209471). deltaT 0.01, six steps, every solve tight, PIMPLE 1 x 2 with one non-orthogonal corrector.
#
# ARMS, every write, every entry of $FIELDS on the larger of its own and its field's internal scale, rel <= BOUND:
#   P   premise: OpenFOAM with `ddtCorr no` against OpenFOAM, CYC at 0.9, past 10 x BOUND (the case can see the term)
#   C9  CYC, CrankNicolson 0.9, brae against OpenFOAM;  C1 the same at CrankNicolson 1;  A9 AMI at 0.9
#   V   CYC at 0.9, adjustTimeStep yes (maxCo 0.3): the same number of writes, times within TIMES, paired by index
#   PR  premise: OpenFOAM restarted from its own step-3 write against its continuous run (reported)
#   R   CYC at 0.9: brae from its own step 3 against OpenFOAM from its own, steps 4-6
#   O   CYC at 0.9: brae from OpenFOAM's step 3 against OpenFOAM from the same write
#   B   CYC at 0.9: OpenFOAM from brae's step 3 against OpenFOAM from its own
#   AO, AB  O and B on AMI
#   RF  CYC at 0.9: brae from its own step 3 with ddtCorrDdt0(phi)'s cyclic values taken out, refused by name with nothing
#       written; RF0 the same with phi_0's. OpenFOAM stops on such a file (a coupled fvsPatchField's value is MUST_READ,
#       coupledFvsPatchField.H:89); brae's reader padded the patch with zeros and ran on them
# On the cyclicAMI patches OpenFOAM writes ddt0(U) and ddtCorrDdt0(U) with a `value` (cyclicAMIFvPatchField::write), the
# field algebra of the old levels' stored patch values; brae writes the type alone. Neither code reads them back into a
# result: interpolation across a coupled patch takes the neighbour's cells and the coupling coefficient is zero on a
# cyclicAMI. Those entries are left out of the AMI arms and counted (AMIFILE); AB is OpenFOAM reading brae's write.
# CONTROLS, each a run that completes and must move its arm past 10 x BOUND:
#   BRAE_CONTROL_CN_PAIR_OMITTED=1          C9 and A9: omitted on every face, as before
#   BRAE_CONTROL_CN_CYCLIC_PAIR_OMITTED=1   C9: the pair's term omitted, the internal faces' kept
#   BRAE_CONTROL_CN_CYCLIC_EULER_FORM=1     C9: Euler's form across the pair
#   BRAE_CONTROL_CN_PAIR_AGED_OLDOLD=1      C9: the pair's aged old-old flux at the first evaluation, not the copy
#   BRAE_CONTROL_CN_AMI_PAIR_APPLIED=1      A9: the term applied across the cyclicAMI
#   BRAE_CONTROL_CN_PAIR_PHI0_UNREAD=1      O: the start's phi_0 pair values not read
#   BRAE_CONTROL_CN_PAIR_DPHIDT0_UNREAD=1   O: the start's ddtCorrDdt0(phi) pair values not read (left zero)
#   BRAE_CONTROL_RESTART_COUPLED_VALUES_UNREQUIRED=1  RF and RF0: the files without the values read as zero, as before, against
#                                                     OpenFOAM from its own step 3
# MEASURED (Arrhenius 6210051, GH200), every arm's worst entry: C9 1.4e-11, C1 2.8e-11, A9 2.1e-10, V 3.0e-11 (write times
# 3.7e-15), O 4.8e-12, B 1.7e-11, R 1.3e-11, AO 1.3e-11, AB 2.2e-10; BOUND 3e-9 and TIMES 4e-14, ten times the worst. Red:
# P 15.9; CN_PAIR_OMITTED 15.9 (C9) and 13.0 (A9), as develop's binary (15.9, C1 28.3, A9 13.7); CN_CYCLIC_PAIR_OMITTED 0.10;
# CN_CYCLIC_EULER_FORM 0.10; CN_PAIR_AGED_OLDOLD 0.15; CN_AMI_PAIR_APPLIED 0.44; CN_PAIR_PHI0_UNREAD 0.45;
# CN_PAIR_DPHIDT0_UNREAD 0.22. RF and RF0 refused by name; RESTART_COUPLED_VALUES_UNREQUIRED 0.22 (RF) and 12.9 (RF0)
# (Arrhenius 6266461).
# BRAE_CNP_BOUND=report prints every figure and judges none (how the bounds are measured).
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_CNP_BOUND:-3e-9}
TIMES=${BRAE_CNP_TIMES:-4e-14}
[ "$BOUND" = report ] && TIMES=report
FIELDS='U p phi phi_0 ddt0(U) ddtCorrDdt0(U) ddtCorrDdt0(phi)'
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_CNP_KEEP:-$(mktemp -d)}
[ -n "${BRAE_CNP_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
le() { python3 -c "import sys; sys.exit(0 if float('$1') <= float('$2') else 1)"; }
gt() { python3 -c "import sys; sys.exit(0 if float('$1') > float('$2') else 1)"; }
ofrun() { ( cd "$1" && pimpleFoam > "log.$2" 2>&1 ) || { echo "FAIL: OpenFOAM in $1 ($2)"; tail -5 "$1/log.$2"; exit 1; }; }
# <case> <tag> [VAR=value ...]: a run that must complete; its log must not name an omitted ddtCorr unless a control is set
brrun()
{
    local d=$1 tag=$2
    shift 2
    ( cd "$d" && env "$@" timeout 1200 "$BIN" -case . > "log.$tag" 2>&1 ) \
        || { echo "FAIL: brae in $d ($tag)"; grep -v NOTICE "$d/log.$tag" | tail -5; exit 1; }
}
tlist() { (cd "$1" && ls -d [0-9]* 2> /dev/null | grep -vx 0 | sort -g | paste -sd,); }
nth() { echo "$1" | cut -d, -f"$2"; }
# "<rel> <time> <field> <entry>", the worst entry of <fields> at <times>, a patch's on the larger of its own and its field's
# internal scale; inf when an entry is on one side only or nothing was compared, a field written by neither run skipped
worst()   # <reference case> <case> <times> <fields>
{
    python3 "$CMP" "$1" "$2" "$3" $4 | python3 -c "
import sys
import os, re
skip = os.environ.get('WORST_SKIP', '')
lines = [l for l in sys.stdin if l.strip() and not l.startswith('MAX') and 'missing: reference False other False' not in l]
lines = [l for l in lines if not (skip and re.search(skip, l))]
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
judge()   # <label> <bound> <reference case> <case> <times> [<fields>]
{
    local w
    w=$(worst "$3" "$4" "$5" "${6:-$FIELDS}")
    if [ "$2" = report ]; then say "$1 (worst $w)" INFO; return; fi
    le "${w%% *}" "$2" && say "$1 within $2 (worst $w)" PASS || say "$1 within $2 (worst $w)" FAIL
}
red()   # <label> <arm's bound> <reference case> <case> <times>: a control or premise must move its arm past 10 x the bound
{
    local w
    w=$(worst "$3" "$4" "$5" "U p phi")
    if [ "$2" = report ]; then say "$1 (worst $w)" INFO; return; fi
    gt "${w%% *}" "$(python3 -c "print(10*float('$2'))")" && say "$1 red: worst $w, above 10 x $2" PASS \
        || say "$1 red: worst $w, not above 10 x $2" FAIL
}
announced()   # <label> <log> <pattern>: a control's run must say it ran so
{
    grep -q -E "$3" "$2" && say "$1 announces itself" PASS || say "$1 announces itself (no '$3' in $2)" FAIL
}
startFrom()   # <source case> <time> <dest>
{
    rm -rf "$3"
    mkdir -p "$3"
    cp -r "$1/constant" "$1/system" "$1/$2" "$3/"
    sed -i -E 's/^(startFrom[[:space:]]+)[^;]*;/\1latestTime;/' "$3/system/controlDict"
}
# <src> <reference> <dest>: src's writes renamed to the reference's times by their index
paired()
{
    local tsrc tref
    rm -rf "$3"
    mkdir -p "$3"
    cp -r "$1/constant" "$3/"
    tsrc=$(tlist "$1")
    tref=$(tlist "$2")
    paste -d' ' <(echo "$tref" | tr ',' '\n') <(echo "$tsrc" | tr ',' '\n') | while read -r a b; do
        [ -n "$a" ] && [ -n "$b" ] && cp -r "$1/$b" "$3/$a"
    done
}

# ---- the channel -------------------------------------------------------------------------------------------------------
hdr() { printf 'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       %s;\n    object      %s;\n}\n' "$1" "$2"; }
# the AMI arms' file-only entries (see the header)
AMIFILE='^[^ ]+ (ddt0\(U\)|ddtCorrDdt0\(U\)) +(inlet|outlet) '
mkchan()   # <dir> <cyclic|cyclicAMI> <ddt default entry>
{
    local c=$1 pair=$2 ddt=$3 grading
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
maxCo           0.3;
EOF
    } > "$c/system/controlDict"
    { hdr dictionary fvSchemes; cat <<EOF
ddtSchemes { default $ddt; }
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
    { hdr dictionary turbulenceProperties; printf 'simulationType  laminar;\n'; } > "$c/constant/turbulenceProperties"
    { hdr volVectorField U; printf 'dimensions      [0 1 -1 0 0 0 0];\ninternalField   uniform (1 0 0);\nboundaryField\n{\n    "(inlet|outlet)" { type %s; value uniform (1 0 0); }\n    walls { type noSlip; }\n    frontAndBack { type empty; }\n}\n' "$pair"; } > "$c/0/U"
    { hdr volScalarField p; printf 'dimensions      [0 2 -2 0 0 0 0];\ninternalField   uniform 0;\nboundaryField\n{\n    "(inlet|outlet)" { type %s; value uniform 0; }\n    walls { type zeroGradient; }\n    frontAndBack { type empty; }\n}\n' "$pair"; } > "$c/0/p"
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
}
mkchan "$W/cyc9" cyclic 'CrankNicolson 0.9'
mkchan "$W/cyc1" cyclic 'CrankNicolson 1'
mkchan "$W/ami9" cyclicAMI 'CrankNicolson 0.9'
for c in cyc9 cyc1 ami9; do
    cp -r "$W/$c" "$W/of_$c"
    ofrun "$W/of_$c" cont
done
T=$(tlist "$W/of_cyc9")
[ "$(echo "$T" | tr ',' '\n' | wc -l)" -eq 6 ] || { echo "FAIL: OpenFOAM wrote $T, not six steps"; exit 1; }
T3=$(nth "$T" 3)
L4=$(echo "$T" | cut -d, -f4-)
for f in 'ddtCorrDdt0(phi)' 'ddtCorrDdt0(U)' phi_0; do
    [ -f "$W/of_cyc9/$T3/$f" ] || { echo "FAIL: OpenFOAM's step-3 write holds no $f; the premise moved"; exit 1; }
done

# P: the case can see the term
cp -r "$W/cyc9" "$W/of_nc"
sed -i -E 's/(PIMPLE \{)/\1 ddtCorr no;/' "$W/of_nc/system/fvSolution"
ofrun "$W/of_nc" cont
red "P: OpenFOAM with ddtCorr no against OpenFOAM, CYC at 0.9" "$BOUND" "$W/of_cyc9" "$W/of_nc" "$T"

# C9, C1, A9
for c in cyc9 cyc1 ami9; do
    cp -r "$W/$c" "$W/b_$c"
    brrun "$W/b_$c" cont
    if grep -q -E 'fvc::ddtCorr is omitted|correction is omitted' "$W/b_$c/log.cont"; then
        say "$c: brae's log names an omitted ddtCorr" FAIL
    fi
done
judge "C9: CYC, CrankNicolson 0.9, brae against OpenFOAM" "$BOUND" "$W/of_cyc9" "$W/b_cyc9" "$T"
judge "C1: CYC, CrankNicolson 1, brae against OpenFOAM" "$BOUND" "$W/of_cyc1" "$W/b_cyc1" "$T"
WORST_SKIP="$AMIFILE" judge "A9: AMI, CrankNicolson 0.9, brae against OpenFOAM" "$BOUND" "$W/of_ami9" "$W/b_ami9" "$T"
nf=$(python3 "$CMP" "$W/of_ami9" "$W/b_ami9" "$T" $FIELDS | grep -c -E "$AMIFILE")
nw=$(python3 "$CMP" "$W/of_ami9" "$W/b_ami9" "$T" $FIELDS | grep -E "$AMIFILE" | grep -c 'written by the reference only')
say "A9: ddt0(U), ddtCorrDdt0(U) on the cyclicAMI patches left out: $nf entries, $nw written by OpenFOAM alone" INFO
for c in cyc9 ami9; do
    for f in 'ddtCorrDdt0(phi)' 'ddtCorrDdt0(U)' phi_0; do
        [ -f "$W/b_$c/$T3/$f" ] || say "$c: brae's step-3 write holds $f (it does not)" FAIL
    done
done

# V: adjustTimeStep
cp -r "$W/cyc9" "$W/cycv"
sed -i -E 's/^(adjustTimeStep[[:space:]]+)no;/\1yes;/' "$W/cycv/system/controlDict"
cp -r "$W/cycv" "$W/of_cycv"
ofrun "$W/of_cycv" cont
cp -r "$W/cycv" "$W/b_cycv"
brrun "$W/b_cycv" cont
TV=$(tlist "$W/of_cycv")
na=$(echo "$TV" | tr ',' '\n' | wc -l)
nb=$(tlist "$W/b_cycv" | tr ',' '\n' | wc -l)
dtr=$(paste -d' ' <(tlist "$W/of_cycv" | tr ',' '\n') <(tlist "$W/b_cycv" | tr ',' '\n') \
    | python3 -c "import sys; print('%.3e' % max([abs(float(a) - float(b)) / float(a) for a, b in (l.split() for l in sys.stdin if len(l.split()) == 2)] or [float('inf')]))")
if [ "$TIMES" = report ]; then
    say "V: writes OpenFOAM $na, brae $nb, times within $dtr" INFO
elif [ "$na" = "$nb" ] && [ "$na" -ge 4 ] && le "$dtr" "$TIMES"; then
    say "V: the same $na writes as OpenFOAM's under adjustTimeStep, times within $TIMES ($dtr)" PASS
else
    say "V: writes OpenFOAM $na, brae $nb, times within $TIMES ($dtr)" FAIL
fi
paired "$W/b_cycv" "$W/of_cycv" "$W/b_cycvp"
judge "V: adjustTimeStep, CYC at 0.9, brae against OpenFOAM, every write" "$BOUND" "$W/of_cycv" "$W/b_cycvp" "$TV"

# PR, R, O, B on CYC; AO, AB on AMI
restarts()   # <case tag> <arm prefix>
{
    local c=$1 a=$2
    startFrom "$W/of_$c" "$T3" "$W/of_r_$c"
    ofrun "$W/of_r_$c" rest
    startFrom "$W/b_$c" "$T3" "$W/of_b_$c"
    ofrun "$W/of_b_$c" rest
    startFrom "$W/of_$c" "$T3" "$W/b_o_$c"
    brrun "$W/b_o_$c" rest
    judge "${a}PR: OpenFOAM from its own step 3 against its continuous run (reported)" report "$W/of_$c" "$W/of_r_$c" "$L4"
    judge "${a}O: brae from OpenFOAM's step 3 against OpenFOAM from the same write" "$BOUND" "$W/of_r_$c" "$W/b_o_$c" "$L4"
    judge "${a}B: OpenFOAM from brae's step 3 against OpenFOAM from its own" "$BOUND" "$W/of_r_$c" "$W/of_b_$c" "$L4"
}
restarts cyc9 ''
startFrom "$W/b_cyc9" "$T3" "$W/b_r_cyc9"
brrun "$W/b_r_cyc9" rest
judge "R: brae from its own step 3 against OpenFOAM from its own, steps 4-6" "$BOUND" "$W/of_r_cyc9" "$W/b_r_cyc9" "$L4"
WORST_SKIP="$AMIFILE" restarts ami9 A

# RF, RF0: a restart file without the pair's values, refused by name; the control reads it as zero, as before
brtry() { ( cd "$1" && env "${@:3}" timeout 1200 "$BIN" -case . > "log.$2" 2>&1 ); }
unvalue()   # <file>: take the `value` out of its two cyclic patches, inlet and outlet
{
    python3 - "$1" <<'EOF'
import re, sys
t = open(sys.argv[1]).read()
n = 0
for side in ('inlet', 'outlet'):
    pat = re.compile(r'(\n    ' + side + r'\n    \{\n        type +cyclic;\n)        value +(uniform [^;]*|nonuniform List<scalar>.*?\n\)\s*);\n', re.S)
    t, k = pat.subn(r'\1', t)
    n += k
assert n == 2, n
open(sys.argv[1], 'w').write(t)
EOF
}
for f in 'ddtCorrDdt0(phi)' phi_0; do
    a=RF
    [ "$f" = phi_0 ] && a=RF0
    startFrom "$W/b_cyc9" "$T3" "$W/rf_$a"
    unvalue "$W/rf_$a/$T3/$f" || { echo "FAIL: taking the pair's values out of $f"; exit 1; }
    if brtry "$W/rf_$a" rf
    then
        say "$a: a restart whose $f lacks the pair's values refused by name (it ran)" FAIL
    elif grep -q -F "$f carries no value on the cyclic patch" "$W/rf_$a/log.rf" && [ "$(tlist "$W/rf_$a")" = "$T3" ]
    then
        say "$a: a restart whose $f lacks the pair's values refused by name, nothing written" PASS
    else
        say "$a: a restart whose $f lacks the pair's values refused by name ($(grep -v NOTICE "$W/rf_$a/log.rf" | tail -1 | cut -c1-70))" FAIL
    fi
    cp -r "$W/rf_$a" "$W/k_unrequired_$a"
    rm -f "$W/k_unrequired_$a/log.rf"
    if brtry "$W/k_unrequired_$a" ctl BRAE_CONTROL_RESTART_COUPLED_VALUES_UNREQUIRED=1
    then
        red "control RESTART_COUPLED_VALUES_UNREQUIRED on $a" "$BOUND" "$W/of_r_cyc9" "$W/k_unrequired_$a" "$L4"
    else
        say "control RESTART_COUPLED_VALUES_UNREQUIRED on $a: brae runs ($(grep -v NOTICE "$W/k_unrequired_$a/log.ctl" | tail -1 | cut -c1-70))" FAIL
    fi
done

# ---- controls ------------------------------------------------------------------------------------------------------------
control()   # <variable> <case tag> <label>
{
    local v=$1 c=$2
    cp -r "$W/$c" "$W/k_${v}_$c"
    brrun "$W/k_${v}_$c" ctl "BRAE_CONTROL_$v=1"
    red "control $v on $3" "$BOUND" "$W/of_$c" "$W/k_${v}_$c" "$T"
}
control CN_PAIR_OMITTED cyc9 C9
announced "control CN_PAIR_OMITTED" "$W/k_CN_PAIR_OMITTED_cyc9/log.ctl" 'omitted on every face'
WORST_SKIP="$AMIFILE" control CN_PAIR_OMITTED ami9 A9
control CN_CYCLIC_PAIR_OMITTED cyc9 C9
control CN_CYCLIC_EULER_FORM cyc9 C9
control CN_PAIR_AGED_OLDOLD cyc9 C9
WORST_SKIP="$AMIFILE" control CN_AMI_PAIR_APPLIED ami9 A9
for v in CN_PAIR_PHI0_UNREAD CN_PAIR_DPHIDT0_UNREAD; do
    startFrom "$W/of_cyc9" "$T3" "$W/k_${v}_o"
    brrun "$W/k_${v}_o" ctl "BRAE_CONTROL_$v=1"
    red "control $v on O" "$BOUND" "$W/of_r_cyc9" "$W/k_${v}_o" "$L4"
done

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
