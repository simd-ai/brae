#!/usr/bin/env bash
# backward and CrankNicolson under a solid body's motion, on pimpleFoam's device driver, against OpenFOAM v2412.
#
# WHAT IT HOLDS. A solid body's motion (solidBodyMotionSolver) changes no cell's volume, so V0 and V00 equal V, but the ddt
# schemes' moving-mesh forms still differ from Euler's wherever the motion is not steady: backward makes the flux relative
# with its own mesh flux (backwardDdtScheme::meshPhi), CrankNicolson with meshPhiCN_0 and corrects on the face velocity
# (fvcDdtUfCorr, CrankNicolsonDdtScheme.C). brae runs the code tests/pimple_backward_moving_vs_openfoam.sh holds on a
# velocityComponentLaplacian mesh; under a solid body's motion it refused both schemes by name, as no gate held them there.
#
# THE CASES, built here:
#   L   pimpleFoam/laminar/movingCone, its whole mesh one cellZone under oscillatingLinearMotion, amplitude (2e-5 0 0) and
#       omega 60000 (0.3 rad a step at its deltaT 5e-6), laplacian and snGrad uncorrected, every solve tight, six steps
#   LV  L under adjustTimeStep (maxCo 0.2) to the same end time
#   RS  pimpleFoam/laminar/mixerVesselAMI2D, its rotor under rotatingMotion as shipped, every solve tight, six steps at its
#       deltaT. The rotor turns inside a cyclicAMI, whose weights put brae's run of it at 1e-6 to 1e-5 of OpenFOAM's under any
#       scheme (pimple_ami_coupling_vs_openfoam.sh), so it is judged on its own bound, RSBOUND, with Euler's figure beside
#       it. A steady rotation at a fixed deltaT leaves backward's and CrankNicolson's mesh flux equal to Euler's. Under
#       CrankNicolson the cyclicAMI's ddtCorr term is zero, as OpenFOAM's ddtCouplingCoeff zeroes every cyclicAMI patch
#       (ddtScheme.C:174-185), moving or not; brae refused CrankNicolson on it by name until this arm held it.
#
# ARMS, every write, every entry of U p phi Uf meshPhi on the larger of its own and its field's internal scale:
#   P    premise: OpenFOAM's scheme against OpenFOAM's Euler on L, past 10 x BOUND (the case can see the scheme)
#   L    brae against OpenFOAM within BOUND;  LV the same under adjustTimeStep, the same writes at times within TIMES
#   RS   within RSBOUND; RSE, Euler on the same, reported. CrankNicolson: RSP, OpenFOAM's scheme against its Euler on the
#        rotor, past 10 x RSBOUND (the arm sees the scheme)
# CONTROLS on L, each a run that completes and must move the arm past 10 x BOUND:
#   backward       BRAE_CONTROL_BACKWARD_MESH_PHI_RAW=1    the mesh flux Euler's, not backward's
#   CrankNicolson  BRAE_CONTROL_CN_MESH_PHI_RAW=1          the mesh flux Euler's, not meshPhiCN_0's blend
#                  BRAE_CONTROL_CN_UF_DDTCORR_OMITTED=1    fvc::ddtCorr omitted
# CONTROLS on RS under CrankNicolson, each past 10 x RSBOUND:
#                  BRAE_CONTROL_CN_AMI_PAIR_APPLIED=1      the cyclicAMI's term applied, its coefficient 1 where OpenFOAM's is 0
#                  BRAE_CONTROL_CN_UF_DDTCORR_OMITTED=1    fvc::ddtCorr omitted
#   and BRAE_CONTROL_CN_MOVING_AMI_REFUSED=1 (refused by name, as before) must stop it before anything is written.
# (BRAE_CONTROL_BACKWARD_V00_AS_V0 and BRAE_CONTROL_CN_DDT0_STATIC_FORM are blind here: the volumes do not change.
# BRAE_CONTROL_CN_MESH_PHI_RAW is blind on RS: the rotation is steady, 2.5e-5 with it as without.)
# MEASURED (Arrhenius 6210643, GH200), worst entry of each arm:
#   backward           L 1.6e-10, LV 7.2e-10, RS 2.3e-5 (Euler on RS 2.3e-5); P 0.89; BACKWARD_MESH_PHI_RAW 0.67
#   CrankNicolson 0.9  L 1.3e-9, LV 3.3e-9; P 2.8; CN_MESH_PHI_RAW 3.1, CN_UF_DDTCORR_OMITTED 12.2
#   CrankNicolson 1    L 9.1e-10, LV 3.2e-9; P 3.4; CN_MESH_PHI_RAW 3.4, CN_UF_DDTCORR_OMITTED 11.1
#   on RS (Arrhenius 6226855): CrankNicolson 0.9 2.5e-5, 1 2.5e-5 (Euler 2.3e-5); RSP 1.16, 1.22; CN_AMI_PAIR_APPLIED 1.8,
#   2.5; CN_UF_DDTCORR_OMITTED 16.5, 32.0. Develop fee91152 refused RS under CrankNicolson by name.
#   LV's write times equal OpenFOAM's under every scheme. BOUND ten times the scheme's worst L or LV (backward 8e-9,
#   CrankNicolson 4e-8), RSBOUND ten times the worst RS, rounded up (3e-4), TIMES 1e-14. Develop 9ad656fc refused every arm by
#   name.
# BRAE_SBD_DDT is the ddt entry: backward (default), 'CrankNicolson 0.9', 'CrankNicolson 1'. BRAE_SBD_BOUND=report prints every
# figure and judges none (how the bounds are measured); BRAE_SBD_KEEP keeps the work directory.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, m4, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
DDT=${BRAE_SBD_DDT:-backward}
case "$DDT" in
    backward)
        BOUND_DEFAULT=8e-9
        RSBOUND_DEFAULT=3e-4
        TIMES_DEFAULT=1e-14
        CONTROLS='BACKWARD_MESH_PHI_RAW'
        RSCONTROLS=
        ;;
    'CrankNicolson 0.9'|'CrankNicolson 1')
        BOUND_DEFAULT=4e-8
        RSBOUND_DEFAULT=3e-4
        TIMES_DEFAULT=1e-14
        CONTROLS='CN_MESH_PHI_RAW CN_UF_DDTCORR_OMITTED'
        RSCONTROLS='CN_AMI_PAIR_APPLIED CN_UF_DDTCORR_OMITTED'
        ;;
    *)
        echo "FAIL: BRAE_SBD_DDT '$DDT' is none of backward, 'CrankNicolson 0.9', 'CrankNicolson 1'"
        exit 1
        ;;
esac
BOUND=${BRAE_SBD_BOUND:-$BOUND_DEFAULT}
RSBOUND=${BRAE_SBD_RSBOUND:-$RSBOUND_DEFAULT}
TIMES=${BRAE_SBD_TIMES:-$TIMES_DEFAULT}
if [ "$BOUND" = report ]; then
    TIMES=report
    RSBOUND=report
fi
FIELDS='U p phi Uf meshPhi'
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
command -v m4 > /dev/null 2>&1 || { echo "SKIP: no m4 (mixerVesselAMI2D's blockMeshDict is an m4 template)"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
TUT=${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}
ST=$TUT/incompressible/pimpleFoam/laminar/movingCone
MX=$TUT/incompressible/pimpleFoam/laminar/mixerVesselAMI2D/mixerVesselAMI2D
[ -d "$ST/system" ] || { echo "SKIP: no movingCone tutorial at $ST"; exit 77; }
[ -d "$MX/system" ] || { echo "SKIP: no mixerVesselAMI2D tutorial at $MX"; exit 77; }
W=${BRAE_SBD_KEEP:-$(mktemp -d)}
[ -n "${BRAE_SBD_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
rm -rf "${W:?}"/*
mkdir -p "$W"
fail=0
say() { printf '  %-104s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
le() { python3 -c "import sys; sys.exit(0 if float('$1') <= float('$2') else 1)"; }
gt() { python3 -c "import sys; sys.exit(0 if float('$1') > float('$2') else 1)"; }
tlist() { (cd "$1" && ls -d [0-9]* 2> /dev/null | grep -vx 0 | sort -g | paste -sd,); }
echo "  ddtSchemes default $DDT"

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
judge()   # <label> <bound> <reference case> <case> [<fields>]
{
    local w
    w=$(worst "$3" "$4" "$(tlist "$3")" "${5:-$FIELDS}")
    if [ "$2" = report ]; then say "$1 (worst $w)" INFO; return; fi
    le "${w%% *}" "$2" && say "$1 within $2 (worst $w)" PASS || say "$1 within $2 (worst $w)" FAIL
}
red()   # <label> <arm's bound> <reference case> <case>: a control or premise must move its arm past 10 x the bound
{
    local w
    w=$(worst "$3" "$4" "$(tlist "$3")" "U p phi")
    if [ "$2" = report ]; then say "$1 (worst $w)" INFO; return; fi
    gt "${w%% *}" "$(python3 -c "print(10*float('$2'))")" && say "$1 red: worst $w, above 10 x $2" PASS \
        || say "$1 red: worst $w, not above 10 x $2" FAIL
}
hdr() { printf 'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      %s;\n}\n\n' "$1"; }
# <case> <steps or end time> <ddt entry> [uncorrected]: controlDict written every step at full precision, no function objects,
# a fixed deltaT; fvSolution every solve tight; the ddt entry set; with `uncorrected`, the laplacian and snGrad defaults too
stage()
{
    python3 - "$1" "$2" "$3" "${4:-}" <<'EOF'
import re
import sys
c, end, ddt, unc = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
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
if end.startswith('x'):
    end = '%.10g' % (int(end[1:]) * float(re.search(r'(?m)^deltaT\s+([^;]+);', s).group(1)))
for key, v in (('startFrom', 'startTime'), ('startTime', '0'), ('endTime', end), ('writeControl', 'timeStep'),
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
t, k = re.subn(r'(ddtSchemes\s*\{[^}]*?\bdefault\s+)[^;]+;', r'\g<1>' + ddt + ';', t)
assert k == 1
if unc:
    t, k = re.subn(r'(laplacianSchemes\s*\{[^}]*?\bdefault\s+)Gauss linear corrected;', r'\g<1>Gauss linear uncorrected;', t)
    assert k == 1
    t, k = re.subn(r'(snGradSchemes\s*\{[^}]*?\bdefault\s+)corrected;', r'\g<1>uncorrected;', t)
    assert k == 1
open(f, 'w').write(t)
EOF
}
adjustable()   # <case>: adjustTimeStep yes, maxCo 0.2
{
    sed -i -E 's/^(adjustTimeStep[[:space:]]+)[^;]+;/\1yes;/' "$1/system/controlDict"
    if grep -q '^maxCo' "$1/system/controlDict"; then
        sed -i -E 's/^(maxCo[[:space:]]+)[^;]+;/\10.2;/' "$1/system/controlDict"
    else
        printf 'maxCo           0.2;\n' >> "$1/system/controlDict"
    fi
    grep -q '^maxDeltaT' "$1/system/controlDict" || printf 'maxDeltaT       1;\n' >> "$1/system/controlDict"
}

# ---- L: movingCone moved whole -------------------------------------------------------------------------------------------
L=$W/l
cp -r "$ST" "$L"
stage "$L" 3e-05 "$DDT" uncorrected || { echo "FAIL: staging L"; exit 1; }
grep -q '^deltaT *5e-06;' "$L/system/controlDict" || { echo "FAIL: movingCone's deltaT is not 5e-06; the motion's phase per step moved"; exit 1; }
{ hdr dynamicMeshDict; cat <<'EOF'
dynamicFvMesh   dynamicMotionSolverFvMesh;
motionSolverLibs (fvMotionSolvers);
motionSolver    solidBody;
solidBodyCoeffs
{
    cellZone        all;
    solidBodyMotionFunction oscillatingLinearMotion;
    oscillatingLinearMotionCoeffs
    {
        amplitude       (2e-5 0 0);
        omega           60000;
    }
}
EOF
} > "$L/constant/dynamicMeshDict"
{ hdr topoSetDict; printf 'actions\n(\n    { name all; type cellZoneSet; action new; source boxToCell; box (-1 -1 -1) (1 1 1); }\n);\n'; } \
    > "$L/system/topoSetDict"
( cd "$L" && blockMesh > log.blockMesh 2>&1 && topoSet > log.topoSet 2>&1 ) || { echo "FAIL: meshing L"; tail -3 "$L"/log.*; exit 1; }
cp -r "$L" "$W/of_l"
ofrun "$W/of_l"
cp -r "$L" "$W/e"
stage "$W/e" 3e-05 Euler
cp -r "$W/e" "$W/of_e"
ofrun "$W/of_e"
red "P: OpenFOAM's $DDT against OpenFOAM's Euler on L" "$BOUND" "$W/of_l" "$W/of_e"
cp -r "$L" "$W/b_l"
brrun "$W/b_l" || { say "L: brae runs $DDT under a solid body's motion ($(grep -v NOTICE "$W/b_l/log" | tail -1 | cut -c1-120))" FAIL; }
[ "$(tlist "$W/b_l")" = "$(tlist "$W/of_l")" ] || say "L: brae wrote $(tlist "$W/b_l"), OpenFOAM $(tlist "$W/of_l")" FAIL
judge "L: movingCone moved whole, $DDT, brae against OpenFOAM, six steps" "$BOUND" "$W/of_l" "$W/b_l"

# ---- LV: L under adjustTimeStep ------------------------------------------------------------------------------------------
cp -r "$L" "$W/lv"
adjustable "$W/lv"
cp -r "$W/lv" "$W/of_lv"
ofrun "$W/of_lv"
cp -r "$W/lv" "$W/b_lv"
brrun "$W/b_lv" || say "LV: brae runs ($(grep -v NOTICE "$W/b_lv/log" | tail -1 | cut -c1-120))" FAIL
na=$(tlist "$W/of_lv" | tr ',' '\n' | wc -l)
nb=$(tlist "$W/b_lv" | tr ',' '\n' | wc -l)
dtr=$(paste -d' ' <(tlist "$W/of_lv" | tr ',' '\n') <(tlist "$W/b_lv" | tr ',' '\n') \
    | python3 -c "import sys; print('%.3e' % max([abs(float(a) - float(b)) / float(a) for a, b in (l.split() for l in sys.stdin if len(l.split()) == 2)] or [float('inf')]))")
if [ "$TIMES" = report ]; then
    say "LV: writes OpenFOAM $na, brae $nb, times within $dtr" INFO
elif [ "$na" = "$nb" ] && [ "$na" -ge 6 ] && le "$dtr" "$TIMES"; then
    say "LV: the same $na writes as OpenFOAM's under adjustTimeStep, times within $TIMES ($dtr)" PASS
else
    say "LV: writes OpenFOAM $na, brae $nb, times within $TIMES ($dtr)" FAIL
fi
# brae's writes renamed to OpenFOAM's times by index
rm -rf "$W/b_lvp"
mkdir -p "$W/b_lvp"
paste -d' ' <(tlist "$W/of_lv" | tr ',' '\n') <(tlist "$W/b_lv" | tr ',' '\n') | while read -r a b; do
    [ -n "$a" ] && [ -n "$b" ] && cp -r "$W/b_lv/$b" "$W/b_lvp/$a"
done
judge "LV: L under adjustTimeStep (maxCo 0.2), $DDT, brae against OpenFOAM, every write" "$BOUND" "$W/of_lv" "$W/b_lvp"

# ---- RS: mixerVesselAMI2D's rotor ----------------------------------------------------------------------------------------
R=$W/rs
cp -r "$MX" "$R"
( cd "$R" && m4 system/blockMeshDict.m4 > system/blockMeshDict && blockMesh > log.blockMesh 2>&1 && topoSet > log.topoSet 2>&1 \
    && cp -r 0.orig 0 && rm -rf 0.orig ) || { echo "FAIL: meshing mixerVesselAMI2D"; tail -3 "$R"/log.*; exit 1; }
grep -q 'solidBodyMotionFunction *rotatingMotion;' "$R/constant/dynamicMeshDict" \
    || { echo "FAIL: mixerVesselAMI2D's rotor is no longer under rotatingMotion"; exit 1; }
stage "$R" x6 "$DDT" || { echo "FAIL: staging RS"; exit 1; }
cp -r "$R" "$W/b_rs"
cp -r "$R" "$W/of_rs"
ofrun "$W/of_rs"
brrun "$W/b_rs" || say "RS: brae runs ($(grep -v NOTICE "$W/b_rs/log" | tail -1 | cut -c1-120))" FAIL
judge "RS: mixerVesselAMI2D's rotor, $DDT, brae against OpenFOAM, six steps" "$RSBOUND" "$W/of_rs" "$W/b_rs"
cp -r "$R" "$W/rse"
stage "$W/rse" x6 Euler
cp -r "$W/rse" "$W/of_rse"
ofrun "$W/of_rse"
cp -r "$W/rse" "$W/b_rse"
brrun "$W/b_rse" || say "RSE: brae runs ($(grep -v NOTICE "$W/b_rse/log" | tail -1 | cut -c1-120))" FAIL
judge "RSE: the same under Euler, brae against OpenFOAM (reported)" report "$W/of_rse" "$W/b_rse"
if [ -n "$RSCONTROLS" ]; then
    red "RSP: OpenFOAM's $DDT on the rotor against its Euler (the arm sees the scheme)" "$RSBOUND" "$W/of_rs" "$W/of_rse"
fi
for v in $RSCONTROLS; do
    cp -r "$R" "$W/k_rs_$v"
    brrun "$W/k_rs_$v" "BRAE_CONTROL_$v=1" || { say "control $v on RS: brae runs ($(grep -v NOTICE "$W/k_rs_$v/log" | tail -1 | cut -c1-100))" FAIL; continue; }
    red "control $v on RS" "$RSBOUND" "$W/of_rs" "$W/k_rs_$v"
done
if [ -n "$RSCONTROLS" ]; then
    cp -r "$R" "$W/k_rs_refused"
    if brrun "$W/k_rs_refused" BRAE_CONTROL_CN_MOVING_AMI_REFUSED=1
    then
        say "control CN_MOVING_AMI_REFUSED on RS refused by name (it ran)" FAIL
    elif grep -q 'under CrankNicolson on a moving mesh' "$W/k_rs_refused/log" && [ -z "$(tlist "$W/k_rs_refused")" ]
    then
        say "control CN_MOVING_AMI_REFUSED on RS refused by name, nothing written (as before)" PASS
    else
        say "control CN_MOVING_AMI_REFUSED on RS refused by name ($(grep -v NOTICE "$W/k_rs_refused/log" | tail -1 | cut -c1-90))" FAIL
    fi
fi

# ---- controls ------------------------------------------------------------------------------------------------------------
for v in $CONTROLS; do
    cp -r "$L" "$W/k_$v"
    brrun "$W/k_$v" "BRAE_CONTROL_$v=1" || { say "control $v: brae runs ($(grep -v NOTICE "$W/k_$v/log" | tail -1 | cut -c1-100))" FAIL; continue; }
    red "control $v on L" "$BOUND" "$W/of_l" "$W/k_$v"
done

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
