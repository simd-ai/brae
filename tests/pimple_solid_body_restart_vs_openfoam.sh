#!/usr/bin/env bash
# A solid body's restart, on pimpleFoam's device driver, against OpenFOAM v2412.
#
# WHAT IT HOLDS. solidBodyMotionSolver keeps no state of its own across a restart: curPoints() transforms points0 by the
# motion function at the current time (solidBodyMotionSolver.C:62-82), and points0 is constant/polyMesh's points unless a
# points0 file was written (points0MotionSolver::points0IO, which only a topology change writes). A restart reads the mesh's
# points from the start time's polyMesh/points, and meshPhi, V0 and the scheme's old levels beside them, as on a
# laplacian-moved mesh. brae refused a solid body's restart by name under every scheme, as no gate held it.
#
# THE CASES, built here (as tests/pimple_solid_body_ddt_vs_openfoam.sh builds them):
#   L   pimpleFoam/laminar/movingCone, its whole mesh one cellZone under oscillatingLinearMotion, amplitude (2e-5 0 0) and
#       omega 60000, laplacian and snGrad uncorrected, every solve tight, six steps, every step written
#   RS  pimpleFoam/laminar/mixerVesselAMI2D, its rotor under rotatingMotion as shipped inside a cyclicAMI, every solve tight,
#       six steps (not under CrankNicolson, which refuses a moving mesh with a pair by name)
# Each restarts from its third write; OpenFOAM's restart from its own third write is the oracle for steps 4-6.
#
# ARMS, every write after the restart, every entry of U p phi Uf meshPhi on the larger of its own and its field's internal
# scale:
#   PP   premise: the third write's points are moved (not constant/polyMesh's)
#   PO   premise: OpenFOAM from its own third write without polyMesh/points against the same with them, past 10 x BOUND (the
#        restart reads the points)
#   C    brae continuous against OpenFOAM continuous, steps 1-6
#   R    brae from its own third write;  O  brae from OpenFOAM's;  B  OpenFOAM from brae's: each against OpenFOAM's restart
#   RS   the same on the rotor, within RSBOUND (brae's continuous run there is itself 2.3e-5 from OpenFOAM's)
# CONTROLS on R, each a run that completes and must move the arm past 10 x BOUND:
#   BRAE_CONTROL_MOVING_RESTART_POINTS_UNREAD=1     the start's points not read (constant/polyMesh's)
#   BRAE_CONTROL_SOLID_BODY_POINTS0_FROM_START=1    points0 the start's points, not constant/polyMesh's
# MEASURED (Arrhenius 6224066, GH200, develop fee91152 with the refusal bypassed), worst entry of each arm:
#   Euler              C 3.9e-10, R 2.4e-11, O 2.4e-11, B 1.5e-11; RS C 2.3e-5, R 2.3e-5, O 1.6e-5, B 7.9e-6
#   backward           C 1.6e-10, R 6.4e-11, O 2.4e-11, B 4.0e-11; RS C 2.3e-5, R 2.3e-5, O 1.5e-5, B 8.4e-6
#   CrankNicolson 0.9  C 1.3e-9, R 1.3e-9, O 4.1e-10, B 8.7e-10
#   PO 11.7 / 30.8 / 365; POINTS_UNREAD the same. BOUND ten times the scheme's worst, rounded up (Euler 4e-9, backward 2e-9,
#   CrankNicolson 2e-8), RSBOUND ten times RS (3e-4). Develop fee91152 refused every brae restart arm by name.
# BRAE_SBR_DDT is the ddt entry: Euler (default), backward, 'CrankNicolson 0.9'. BRAE_SBR_BOUND=report prints every figure and
# judges none (how the bounds are measured); BRAE_SBR_ALLOW=1 runs brae with BRAE_CONTROL_MOVING_RESTART_ALLOWED=1 (to measure
# a build that refuses); BRAE_SBR_KEEP keeps the work directory.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, m4, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
DDT=${BRAE_SBR_DDT:-Euler}
case "$DDT" in
    Euler)
        BOUND_DEFAULT=4e-9
        RSBOUND_DEFAULT=3e-4
        ;;
    backward)
        BOUND_DEFAULT=2e-9
        RSBOUND_DEFAULT=3e-4
        ;;
    'CrankNicolson 0.9')
        BOUND_DEFAULT=2e-8
        RSBOUND_DEFAULT=-
        ;;
    *)
        echo "FAIL: BRAE_SBR_DDT '$DDT' is none of Euler, backward, 'CrankNicolson 0.9'"
        exit 1
        ;;
esac
BOUND=${BRAE_SBR_BOUND:-$BOUND_DEFAULT}
RSBOUND=${BRAE_SBR_RSBOUND:-$RSBOUND_DEFAULT}
if [ "$BOUND" = report ]; then
    [ "$RSBOUND" = - ] || RSBOUND=report
fi
ALLOW=
[ -n "${BRAE_SBR_ALLOW:-}" ] && ALLOW=BRAE_CONTROL_MOVING_RESTART_ALLOWED=1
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
W=${BRAE_SBR_KEEP:-$(mktemp -d)}
[ -n "${BRAE_SBR_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
rm -rf "${W:?}"/*
mkdir -p "$W"
fail=0
say() { printf '  %-104s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
le() { python3 -c "import sys; sys.exit(0 if float('$1') <= float('$2') else 1)"; }
gt() { python3 -c "import sys; sys.exit(0 if float('$1') > float('$2') else 1)"; }
tlist() { (cd "$1" && ls -d [0-9]* 2> /dev/null | grep -vx 0 | sort -g | paste -sd,); }
echo "  ddtSchemes default $DDT${ALLOW:+ (brae with $ALLOW: a measurement)}"

ofrun() { ( cd "$1" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM in $1"; tail -5 "$1/log"; exit 1; }; }
brrun()   # <case> [VAR=value ...]: 0 when it ran
{
    local d=$1
    shift
    ( cd "$d" && env $ALLOW "$@" timeout 1200 "$BIN" -case . > log 2>&1 )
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
# <staged case> <run> <time> <out>: the staged case (0, constant, system) with <run>'s write at <time>, started from it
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
after()   # <run> <time>: a directory holding the run's writes after <time>, for the comparison
{
    local d=$1.after
    rm -rf "$d"
    mkdir -p "$d"
    for t in $(tlist "$1" | tr ',' ' '); do
        python3 -c "import sys; sys.exit(0 if float('$t') > float('$2') else 1)" && cp -r "$1/$t" "$d/"
    done
    echo "$d"
}
# <label> <bound> <staged case> <brae's continuous run> <OpenFOAM's continuous run>: R, O and B from the third write
restarts()
{
    local lab=$1 bnd=$2 st=$3 bc=$4 oc=$5 t3 oref
    t3=$(tlist "$oc" | cut -d, -f3)
    [ "$t3" = "$(tlist "$bc" | cut -d, -f3)" ] || { say "$lab: brae's third write $(tlist "$bc" | cut -d, -f3), OpenFOAM's $t3" FAIL; return; }
    seed "$st" "$oc" "$t3" "$oc.r"
    ofrun "$oc.r"
    oref=$(after "$oc.r" "$t3")
    seed "$st" "$bc" "$t3" "$bc.r"
    brrun "$bc.r" || say "$lab R: brae restarts from its own write ($(grep -v NOTICE "$bc.r/log" | tail -1 | cut -c1-100))" FAIL
    judge "$lab R: brae from its own write $t3 against OpenFOAM from its own" "$bnd" "$oref" "$(after "$bc.r" "$t3")"
    seed "$st" "$oc" "$t3" "$bc.o"
    brrun "$bc.o" || say "$lab O: brae restarts from OpenFOAM's write ($(grep -v NOTICE "$bc.o/log" | tail -1 | cut -c1-100))" FAIL
    judge "$lab O: brae from OpenFOAM's write $t3 against OpenFOAM from the same" "$bnd" "$oref" "$(after "$bc.o" "$t3")"
    seed "$st" "$bc" "$t3" "$oc.b"
    ofrun "$oc.b"
    judge "$lab B: OpenFOAM from brae's write $t3 against OpenFOAM from its own" "$bnd" "$oref" "$(after "$oc.b" "$t3")"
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
T3=$(tlist "$W/of_l" | cut -d, -f3)
pm=$(python3 - "$L/constant/polyMesh/points" "$W/of_l/$T3/polyMesh/points" <<'EOF'
import re
import sys
def pts(p):
    s = open(p).read()
    s = s[s.index('(', s.index('}')):]
    return [tuple(map(float, m)) for m in re.findall(r'\(([^()\s]+) ([^()\s]+) ([^()\s]+)\)', s)]
a, b = pts(sys.argv[1]), pts(sys.argv[2])
print('%d %.3e' % (len(a) == len(b) and len(a) > 0, max(abs(x - y) for p, q in zip(a, b) for x, y in zip(p, q))))
EOF
)
[ "${pm%% *}" = 1 ] && gt "${pm##* }" 1e-9 && say "PP: OpenFOAM's write $T3 holds moved points (max displacement ${pm##* })" PASS \
    || say "PP: OpenFOAM's write $T3 holds moved points ($pm)" FAIL
seed "$L" "$W/of_l" "$T3" "$W/of_po"
rm -rf "$W/of_po/$T3/polyMesh"
ofrun "$W/of_po"
seed "$L" "$W/of_l" "$T3" "$W/of_pr"
ofrun "$W/of_pr"
red "PO: OpenFOAM from its own write $T3 without polyMesh/points against with them" "$BOUND" "$(after "$W/of_pr" "$T3")" \
    "$(after "$W/of_po" "$T3")"
cp -r "$L" "$W/b_l"
brrun "$W/b_l" || say "C: brae runs $DDT under a solid body's motion ($(grep -v NOTICE "$W/b_l/log" | tail -1 | cut -c1-120))" FAIL
judge "C: movingCone moved whole, $DDT, brae against OpenFOAM, six steps" "$BOUND" "$W/of_l" "$W/b_l"
restarts "L" "$BOUND" "$L" "$W/b_l" "$W/of_l"

# ---- RS: mixerVesselAMI2D's rotor ----------------------------------------------------------------------------------------
if [ "$RSBOUND" != - ]; then
    R=$W/rs
    cp -r "$MX" "$R"
    ( cd "$R" && m4 system/blockMeshDict.m4 > system/blockMeshDict && blockMesh > log.blockMesh 2>&1 && topoSet > log.topoSet 2>&1 \
        && cp -r 0.orig 0 && rm -rf 0.orig ) || { echo "FAIL: meshing mixerVesselAMI2D"; tail -3 "$R"/log.*; exit 1; }
    grep -q 'solidBodyMotionFunction *rotatingMotion;' "$R/constant/dynamicMeshDict" \
        || { echo "FAIL: mixerVesselAMI2D's rotor is no longer under rotatingMotion"; exit 1; }
    stage "$R" x6 "$DDT" || { echo "FAIL: staging RS"; exit 1; }
    cp -r "$R" "$W/of_rs"
    ofrun "$W/of_rs"
    cp -r "$R" "$W/b_rs"
    brrun "$W/b_rs" || say "RS C: brae runs ($(grep -v NOTICE "$W/b_rs/log" | tail -1 | cut -c1-120))" FAIL
    judge "RS C: mixerVesselAMI2D's rotor, $DDT, brae against OpenFOAM, six steps" "$RSBOUND" "$W/of_rs" "$W/b_rs"
    restarts "RS" "$RSBOUND" "$R" "$W/b_rs" "$W/of_rs"
fi

# ---- controls ------------------------------------------------------------------------------------------------------------
for v in MOVING_RESTART_POINTS_UNREAD SOLID_BODY_POINTS0_FROM_START; do
    seed "$L" "$W/b_l" "$T3" "$W/k_$v"
    brrun "$W/k_$v" "BRAE_CONTROL_$v=1" || { say "control $v: brae runs ($(grep -v NOTICE "$W/k_$v/log" | tail -1 | cut -c1-100))" FAIL; continue; }
    red "control $v on R" "$BOUND" "$(after "$W/of_l.r" "$T3")" "$(after "$W/k_$v" "$T3")"
done
grep -q 'CONTROL BRAE_CONTROL_SOLID_BODY_POINTS0_FROM_START' "$W/k_SOLID_BODY_POINTS0_FROM_START/log" \
    && say "control SOLID_BODY_POINTS0_FROM_START announces itself" PASS || say "control SOLID_BODY_POINTS0_FROM_START announces itself" FAIL

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
