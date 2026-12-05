#!/usr/bin/env bash
# pimpleFoam under backward on a wedge mesh against OpenFOAM v2412: fvc::ddtCorr's two old levels, each with its own stored
# patch values, through a continuous run, an adjustable deltaT and restarts in both directions.
#
# WHAT IT HOLDS. backward's correction reads both old levels on the boundary as OpenFOAM stores them:
# dotInterpolate(Sf, coefft0*U.oldTime() - coefft00*U.oldTime().oldTime()) (backwardDdtScheme.C:766-771, fvcDdtPhiCorr).
# U_0_0 is U_0 aged by storeOldTime, its patch values those U_0 held (GeometricField.C:923-950); at a restart it is U_0 as
# read, each patch as its constructor left it (a wedge's evaluated from U_0's cells, wedgeFvPatchField.C). brae stored the
# old level's patch values (advanceTime) but re-blended the old-old level's cells through U's descriptor as it stands, whose
# wedge refValue is rebuilt from the NEW U: the two levels stopped cancelling on the wedge planes. And at a restart brae took
# U_0's patch values as its reader built them, zeros on a wedge, where OpenFOAM's constructor evaluates them.
#
# THE CASE. incompressible/pimpleFoam/laminar/movingCone on a STATIC mesh (staticFvMesh; the cone a fixedValue (1 0 0), so
# the flow is driven), backward, laplacian and snGrad uncorrected, every solve tight (tolerance 1e-12, relTol 0), six steps
# at deltaT 5e-6 written every step at writePrecision 17 and timePrecision 18.
#
# THE MEASURE. Every entry of U p phi (tests/pimple_entry_compare.py), a patch's on the larger of its own scale and its
# field's internal one, as tests/pimple_moving_ddt_refusal.sh judges this case: the flux through a wedge plane is round-off
# in both codes, and on its own scale OpenFOAM's restart differs from its own continuous run by 1.5e-8 there (3.5e-11 on the
# field's). The restart is from step RS (BRAE_BW_RESTART_STEP, default 2): the first write holding U_0 (OpenFOAM writes it
# once U_0 has an old level of its own, GeometricField.C:923-940), and the steps whose levels differ most.
#
# ARMS
#   P  premises: OpenFOAM restarted from step RS equals its continuous run after it, within PREMISE, and wrote U_0 there
#   C  brae continuous against OpenFOAM continuous, steps 1-6
#   A  adjustTimeStep yes (maxCo 0.2): the same number of writes as OpenFOAM, their times within TIMES; brae against
#      OpenFOAM at each write, paired by index
#   R  brae restarted from its own step RS against OpenFOAM continuous, the steps after it
#   O  brae from OpenFOAM's step RS against OpenFOAM continuous, within BOUND_O: it starts from OpenFOAM's own state, so it
#      carries none of brae's continuous difference, and the restart's controls are judged on it
#   B  OpenFOAM from brae's step RS against OpenFOAM continuous
#   C, A, R and B within BOUND.
# CONTROLS, each a run that completes and must go red, past 10 x the bound of the arm it guards:
#   BRAE_CONTROL_DDTCORR_OLDOLD_BOUNDARY_REDERIVED=1   C: the old-old level's patch values re-blended through U's descriptor
#   BRAE_CONTROL_DDTCORR_OLD_BOUNDARY_REDERIVED=1      C: both levels re-blended
#   BRAE_CONTROL_RESTART_OLD2_BOUNDARY_COPY=1          O: at the first restarted step the old-old patch values a copy of the
#                                                      old level's, not U_0's as read
#   BRAE_CONTROL_RESTART_U0_BOUNDARY_UNEVALUATED=1     O: U_0's wedge (and symmetry, zeroGradient) values as brae built them,
#                                                      zeros, not evaluated from U_0's cells as OpenFOAM's constructors do
# CRANKNICOLSON (BRAE_BW_DDT, the ddtSchemes default entry: backward unless set, e.g. "CrankNicolson 0.9"). The same arms, but
# R, O and B are judged against OpenFOAM's restart from the same write, and P reports that restart against the continuous run:
# OpenFOAM's CrankNicolson writes no phi_0 at step 2 (phi's old-old level is made at the second step), so its restart makes
# that level a copy of the old where the continuous run holds step 1's. One control more:
#   BRAE_CONTROL_CN_RESTART_DDT0_BOUNDARY_UNEVALUATED=1  O: ddtCorrDdt0(U)'s wedge values as brae built them, zeros, not
#                                                      evaluated from its cells as OpenFOAM's constructor does
# BRAE_BW_BOUND=report prints every figure and judges none (how the bounds below were measured).
# MEASURED (Arrhenius, one GH200, OpenFOAM v2412 serial, 2026-12-05, job 6197470; RS 2 unless stated), worst entry, p internal
# unless stated:
#   before (develop 8951c7b4, job 6196840, RS 3): C 1.0e+1 at step 3; R 3.2e+0, O 5.8e-1, B 3.3e+0; A 7.1e-3 apart in time.
#     Before PR #166 (c0f60c44): C 1.1e-2, R 4.1e-3, O 3.6e-4, B 1.7e-3
#   after: C 1.6e-9 (step 3), R 1.6e-9 (step 3, brae's own continuous difference carried), O 1.5e-10, B 1.5e-9, A 1.3e-9 with
#     the 20 write times within 4.0e-12; premise P 0 (RS 3: 3.5e-11). So BOUND 2e-8, BOUND_O 2e-9, TIMES 5e-11, PREMISE 4e-10,
#     ten times each, rounded up. Controls: OLDOLD 1.0e+1, OLD 1.1e-2 (C); RESTART_OLD2_BOUNDARY_COPY 8.5e-8 (O; from step 3,
#     where the levels hardly differ, 3.9e-9: hence RS 2), RESTART_U0_BOUNDARY_UNEVALUATED 4.1e-7 (O)
#   CrankNicolson (job 6203747), 0.9 and 1: C 7.6e-10 and 1.1e-9, R 6.0e-10 and 6.3e-10, O 6.1e-10 and 7.2e-10, B 2.6e-10
#     and 2.3e-10, A 4.7e-9 and 1.26e-8 (times within 4.0e-12), within the same bounds; before (job 6203270, the stored patch
#     values not read) C 4.3e-4 and 4.1e-4. Controls: OLDOLD 2.9e+2 and 3.6e+2, OLD 4.3e-4 and 4.1e-4 (C);
#     RESTART_OLD2_BOUNDARY_COPY 7.1e-7 and 9.8e-7, RESTART_U0_BOUNDARY_UNEVALUATED 1.0e-6 and 1.3e-6,
#     CN_RESTART_DDT0_BOUNDARY_UNEVALUATED 4.8e-7 and 6.8e-7 (O)
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_BW_BOUND:-2e-8}
BOUND_O=${BRAE_BW_BOUND_O:-2e-9}
PREMISE=${BRAE_BW_PREMISE:-4e-10}
TIMES=${BRAE_BW_TIMES:-5e-11}
if [ "$BOUND" = report ]; then
    BOUND_O=report
    PREMISE=report
    TIMES=report
fi
RS=${BRAE_BW_RESTART_STEP:-2}
DDT=${BRAE_BW_DDT:-backward}   # the ddtSchemes default entry
case "$DDT" in
    backward) CN=no ;;
    CrankNicolson*) CN=yes ;;
    *) echo "FAIL: BRAE_BW_DDT=$DDT is neither backward nor CrankNicolson"; exit 1 ;;
esac
FIELDS="U p phi"
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
ST="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}/incompressible/pimpleFoam/laminar/movingCone"
[ -d "$ST/system" ] || { echo "SKIP: no movingCone tutorial at $ST"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_BW_KEEP:-$(mktemp -d)}
[ -n "${BRAE_BW_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
le() { python3 -c "import sys; sys.exit(0 if float('$1') <= float('$2') else 1)"; }
gt() { python3 -c "import sys; sys.exit(0 if float('$1') > float('$2') else 1)"; }
ofrun() { ( cd "$1" && pimpleFoam > "log.$2" 2>&1 ) || { echo "FAIL: OpenFOAM in $1 ($2)"; tail -5 "$1/log.$2"; exit 1; }; }
brrun()
{
    local d=$1 tag=$2
    shift 2
    ( cd "$d" && env "$@" timeout 1200 "$BIN" -case . > "log.$tag" 2>&1 ) \
        || { echo "FAIL: brae in $d ($tag)"; grep -v NOTICE "$d/log.$tag" | tail -5; exit 1; }
}
tlist() { (cd "$1" && ls -d [0-9]* 2> /dev/null | grep -vx 0 | sort -g | awk -v a="$2" -v b="$3" '$1 + 0 > a + 0 && $1 + 0 < b + 0' \
          | paste -sd,); }
# "<rel> <time> <field> <entry>", the worst entry of U p phi at <times>, a patch's on the larger of its own and its field's
# internal scale; inf when an entry is on one side only or nothing was compared
worst()   # <reference case> <case> <times>
{
    python3 "$CMP" "$1" "$2" "$3" $FIELDS | python3 -c "
import sys
lines = [l for l in sys.stdin if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
worst = (float('inf'), '-', '-', '-') if len(rows) != len(lines) or not rows else (0.0, '-', '-', '-')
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
judge()   # <label> <bound> <reference case> <case> <times>
{
    local w
    w=$(worst "$3" "$4" "$5")
    if [ "$2" = report ]; then say "$1 (worst $w)" INFO; return; fi
    le "${w%% *}" "$2" && say "$1 within $2 (worst $w)" PASS || say "$1 within $2 (worst $w)" FAIL
}
red()   # <label> <arm's bound> <reference case> <case> <times>: a control must move its arm past 10 x the arm's bound
{
    local w
    w=$(worst "$3" "$4" "$5")
    if [ "$2" = report ]; then say "$1 (worst $w)" INFO; return; fi
    gt "${w%% *}" "$(python3 -c "print(10*float('$2'))")" && say "$1 red: worst $w, above 10 x $2" PASS \
        || say "$1 red: worst $w, not above 10 x $2" FAIL
}
startFrom()   # <source case> <time> <dest>
{
    rm -rf "$3"
    mkdir -p "$3"
    cp -r "$W/base/constant" "$W/base/system" "$1/$2" "$3/"
    sed -i -E 's/^(startFrom[[:space:]]+)[^;]*;/\1latestTime;/' "$3/system/controlDict"
}

# ---- staging -----------------------------------------------------------------------------------------------------------
mkdir -p "$W/base"
cp -r "$ST/0" "$ST/constant" "$ST/system" "$W/base/"
python3 - "$W/base" "$DDT" <<'EOF' || { echo "FAIL: staging"; exit 1; }
import re, sys
d = sys.argv[1]

def sub(path, pat, rep):
    s = open(path).read()
    s2, n = re.subn(pat, rep, s, flags=re.M)
    assert n == 1, (path, pat)
    open(path, 'w').write(s2)

p = d + '/system/controlDict'
c = open(p).read()
i = c.find('\nfunctions')
if i >= 0:
    j = c.index('{', i)
    depth = 0
    k = j
    while True:
        depth += {'{': 1, '}': -1}.get(c[k], 0)
        k += 1
        if depth == 0:
            break
    c = c[:i] + '\n' + c[k:]
for key, v in (('deltaT', '5e-06'), ('endTime', '3e-05'), ('writeControl', 'timeStep'), ('writeInterval', '1'),
               ('writeFormat', 'ascii'), ('writePrecision', '17'), ('timePrecision', '18')):
    c, n = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', c)
    assert n == 1, key
open(p, 'w').write(c)
sub(d + '/system/fvSchemes', r'(laplacianSchemes\s*\{\s*default\s+)Gauss linear corrected;', r'\1Gauss linear uncorrected;')
sub(d + '/system/fvSchemes', r'(snGradSchemes\s*\{\s*default\s+)corrected;', r'\1uncorrected;')
sub(d + '/system/fvSchemes', r'(ddtSchemes\s*\{\s*default\s+)\w+;', r'\g<1>' + sys.argv[2] + ';')
p = d + '/system/fvSolution'
s = open(p).read()
s = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', s)
s = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', s)
open(p, 'w').write(s)
open(d + '/constant/dynamicMeshDict', 'w').write(
    'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      dynamicMeshDict;\n}\n\n'
    'dynamicFvMesh   staticFvMesh;\n')
sub(d + '/0/U', r'type\s+movingWallVelocity;\s*value\s+\$internalField;',
    'type            fixedValue;\n        value           uniform (1 0 0);')
EOF
( cd "$W/base" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }
grep -q -E '^[[:space:]]*type[[:space:]]+wedge;' "$W/base/constant/polyMesh/boundary" || { echo "FAIL: the mesh has no wedge patch"; exit 1; }

# ---- OpenFOAM: continuous, its own restart from step RS, adjustable deltaT -----------------------------------------------
cp -r "$W/base" "$W/of"
ofrun "$W/of" cont
T=$(tlist "$W/of" 0 1)
[ "$(echo "$T" | tr ',' '\n' | wc -l)" = 6 ] || { echo "FAIL: OpenFOAM wrote $T, not six steps"; exit 1; }
TR=$(echo "$T" | cut -d, -f"$RS")
L=$(echo "$T" | cut -d, -f$((RS + 1))-)
startFrom "$W/of" "$TR" "$W/of_r"
ofrun "$W/of_r" rest
# the restarts' reference: OpenFOAM's continuous run under backward (the premise holds them equal), its own restart under
# CrankNicolson
RREF=$([ "$CN" = yes ] && echo "$W/of_r" || echo "$W/of")
RNAME=$([ "$CN" = yes ] && echo "OpenFOAM from its own" || echo "OpenFOAM continuous")
if [ ! -f "$W/of/$TR/U_0" ]; then
    say "P: OpenFOAM wrote U_0 at step $RS ($TR)" FAIL
elif [ "$CN" = yes ]; then
    judge "P: OpenFOAM restarted from step $RS ($TR, U_0 written there) against its continuous run (reported)" report "$W/of" "$W/of_r" "$L"
else
    judge "P: OpenFOAM restarted from step $RS ($TR, U_0 written there) against its continuous run" "$PREMISE" "$W/of" "$W/of_r" "$L"
fi
cp -r "$W/base" "$W/of_a"
for kv in "adjustTimeStep yes" "maxCo 0.2" "maxDeltaT 1" "endTime 5e-05"; do
    k=${kv%% *}; v=${kv#* }
    if grep -q -E "^$k[[:space:]]" "$W/of_a/system/controlDict"
    then sed -i -E "s/^$k[[:space:]][^;]*;/$k $v;/" "$W/of_a/system/controlDict"
    else printf '%-16s%s;\n' "$k" "$v" >> "$W/of_a/system/controlDict"
    fi
done
ofrun "$W/of_a" cont

# ---- brae ---------------------------------------------------------------------------------------------------------------
cp -r "$W/base" "$W/b"
brrun "$W/b" cont
judge "C: brae continuous against OpenFOAM, steps 1-6" "$BOUND" "$W/of" "$W/b" "$T"
startFrom "$W/b" "$TR" "$W/b_r"
brrun "$W/b_r" rest
judge "R: brae from its own step $RS against $RNAME" "$BOUND" "$RREF" "$W/b_r" "$L"
startFrom "$W/of" "$TR" "$W/b_o"
brrun "$W/b_o" rest
judge "O: brae from OpenFOAM's step $RS against $RNAME" "$BOUND_O" "$RREF" "$W/b_o" "$L"
startFrom "$W/b" "$TR" "$W/of_b"
ofrun "$W/of_b" rest
judge "B: OpenFOAM from brae's step $RS against $RNAME" "$BOUND" "$RREF" "$W/of_b" "$L"
# A: adjustable deltaT, each write paired with OpenFOAM's by its index (a deltaT one ulp apart would name it otherwise)
cp -r "$W/base" "$W/b_a"
cp "$W/of_a/system/controlDict" "$W/b_a/system/controlDict"
brrun "$W/b_a" cont
TA=$(tlist "$W/of_a" 0 1)
TB=$(tlist "$W/b_a" 0 1)
dts=$(python3 -c "
a = [float(x) for x in '$TA'.split(',')]; b = [float(x) for x in '$TB'.split(',')]
print(len(a), len(b), '%.3e' % max(abs(x - y)/x for x, y in zip(a, b)) if len(a) == len(b) and a else 'inf')")
mkdir -p "$W/b_ap"
cp -r "$W/b_a/constant" "$W/b_ap/"
paste -d' ' <(echo "$TA" | tr ',' '\n') <(echo "$TB" | tr ',' '\n') | while read -r ta tb; do cp -r "$W/b_a/$tb" "$W/b_ap/$ta"; done
read -r na nb dtr <<< "$dts"
if [ "$TIMES" = report ]; then
    say "A: writes OpenFOAM $na, brae $nb, times within $dtr" INFO
elif [ "$na" = "$nb" ] && [ "$na" -ge 4 ] && le "$dtr" "$TIMES"; then
    say "A: the same $na writes as OpenFOAM's under adjustTimeStep, times within $TIMES ($dtr)" PASS
else
    say "A: writes OpenFOAM $na, brae $nb, times within $TIMES ($dtr)" FAIL
fi
judge "A: adjustTimeStep, brae against OpenFOAM at every write (deltaT varies)" "$BOUND" "$W/of_a" "$W/b_ap" "$TA"

# ---- controls ---------------------------------------------------------------------------------------------------------------
cp -r "$W/base" "$W/c_oo"
brrun "$W/c_oo" cont BRAE_CONTROL_DDTCORR_OLDOLD_BOUNDARY_REDERIVED=1
red "control OLDOLD_BOUNDARY_REDERIVED on C" "$BOUND" "$W/of" "$W/c_oo" "$T"
cp -r "$W/base" "$W/c_o"
brrun "$W/c_o" cont BRAE_CONTROL_DDTCORR_OLD_BOUNDARY_REDERIVED=1
red "control OLD_BOUNDARY_REDERIVED on C" "$BOUND" "$W/of" "$W/c_o" "$T"
startFrom "$W/of" "$TR" "$W/c_rc"
brrun "$W/c_rc" rest BRAE_CONTROL_RESTART_OLD2_BOUNDARY_COPY=1
red "control RESTART_OLD2_BOUNDARY_COPY on O" "$BOUND_O" "$RREF" "$W/c_rc" "$L"
startFrom "$W/of" "$TR" "$W/c_ru"
brrun "$W/c_ru" rest BRAE_CONTROL_RESTART_U0_BOUNDARY_UNEVALUATED=1
red "control RESTART_U0_BOUNDARY_UNEVALUATED on O" "$BOUND_O" "$RREF" "$W/c_ru" "$L"
if [ "$CN" = yes ]; then
    startFrom "$W/of" "$TR" "$W/c_rd"
    brrun "$W/c_rd" rest BRAE_CONTROL_CN_RESTART_DDT0_BOUNDARY_UNEVALUATED=1
    red "control CN_RESTART_DDT0_BOUNDARY_UNEVALUATED on O" "$BOUND_O" "$RREF" "$W/c_rd" "$L"
fi

echo "pimple_backward_wedge_vs_openfoam: $([ $fail = 0 ] && echo PASS || echo FAIL) (work in $W)"
exit $fail
