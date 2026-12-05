#!/usr/bin/env bash
# pimpleFoam under backward on a MOVING mesh against OpenFOAM v2412: the old-old volumes, backward's own mesh flux, the old
# levels a moving restart carries and the moves of later outer correctors, through continuous runs, motion at intervals, an
# adjustable deltaT and restarts in both directions.
#
# WHAT IT HOLDS.
#   - backward's fvmDdt weights the old-old level by the old-old volumes, rDeltaT*(coefft0*psi0*V0 - coefft00*psi00*V00)
#     (backwardDdtScheme.C fvmDdt, mesh().moving()); V0 and V00 are stored once per time index (fvMesh::storeOldVol);
#   - fvc::meshPhi(U), which makes a flux relative and gives movingWallVelocity its normal velocity, is backward's
#     (1 + c)*mesh.phi() - c*mesh.phi().oldTime(), c = dt/(dt + dt0) (backwardDdtScheme.C meshPhi); its old level ages at
#     every time index, a step without a move included (fvMesh::phi() zeroes the flux there);
#   - a later outer corrector's move keeps the step's old points and volumes (polyMesh::movePoints, fvMesh::storeOldVol), and
#     fvc::ddtCorr's mesh.Sf() & Uf.oldTime() is taken on the areas that move leaves (fvcDdtUfCorr);
#   - a restart reads meshPhi, V0 and Uf_0 (fvMesh.C:306-350, readOldTimeIfPresent) and makes V00 from the V0 it read
#     (fvMesh.C:322), and a write carries them; U_0 and Uf_0 from the run's second step, as GeometricField::storeOldTime
#     hands an old level its field's writeOpt, so a restart from the first write takes backward's one-level start.
#
# THE CASE. incompressible/pimpleFoam/laminar/movingCone as shipped (velocityComponentLaplacian, the cone a
# movingWallVelocity), backward, laplacian and snGrad uncorrected, every solve tight (tolerance 1e-12, relTol 0), six steps
# at deltaT 5e-6 written every step at writePrecision 17 and timePrecision 18.
#
# THE MEASURE. Every entry of U p phi Uf meshPhi (tests/pimple_entry_compare.py), a patch's on the larger of its own scale
# and its field's internal one, as tests/pimple_backward_wedge_vs_openfoam.sh judges the same case on a static mesh. The
# restart is from step RS (BRAE_BM_RESTART_STEP, default 2), the first write holding U_0, Uf_0 and V0. A restart is judged
# against OpenFOAM's restart from the same write, not against its continuous run: on this moving case OpenFOAM's own restart
# is not its continuous run (2.7e-7 in p at step 5, Arrhenius 6200477; 0 on the static mesh), and a restart's oracle is what
# OpenFOAM does from those files.
#
# ARMS
#   P   premise: OpenFOAM wrote U_0, Uf_0, V0 and meshPhi at step RS. Reported beside it: OpenFOAM's restart against its own
#       continuous run
#   C   brae continuous against OpenFOAM continuous, steps 1-6, the mesh moving every step
#   I   updateControl timeStep, updateInterval 2: the mesh moves at even indices only, brae against OpenFOAM, steps 1-6
#   IO  the same, brae from OpenFOAM's step 3 (a write after a move, before a step without one) against OpenFOAM's restart
#       from it
#   M   nOuterCorrectors 2 with moveMeshOuterCorrectors: the second corrector moves the mesh again
#   ME  M under Euler: the outer move's old points and volumes are the scheme's business only through V0
#   A   adjustTimeStep yes (maxCo 0.2): the same number of writes as OpenFOAM, their times within TIMES; brae against
#       OpenFOAM at each write, paired by index
#   R   brae restarted from its own step RS against OpenFOAM restarted from its own, the steps after it
#   O   brae from OpenFOAM's step RS against OpenFOAM from the same write
#   B   OpenFOAM from brae's step RS against OpenFOAM from its own
#   P1, R1, O1, B1  the same from step 1, whose write holds meshPhi and V0 but neither U_0 nor Uf_0, in OpenFOAM's and brae's
#   C, I, IO, M, ME, A, R, O, B, R1, O1 and B1 within BOUND, 2e-8: the worst measured is 1.88e-9 (C, p at step 3; every other arm, restarted
#   from step 2 or 3, 1.8e-9 or less; Arrhenius 6200755), times ten, rounded up. The writes' times within TIMES, 4e-11 (3.99e-12
#   measured there, times ten).
# CONTROLS, each a run that completes and must go red, past 10 x the bound of the arm it guards:
#   BRAE_CONTROL_BACKWARD_V00_AS_V0=1                  C: both old levels weighted by V0
#   BRAE_CONTROL_BACKWARD_MESH_PHI_RAW=1               C and I: mesh.phi() itself, Euler's
#   BRAE_CONTROL_OLD_VOLUME_EVERY_MOVE=1               ME: the old volumes stored at every move
#   BRAE_CONTROL_OUTER_MOVE_OLD_POINTS_CURRENT=1       ME: a later move's old points the ones the last corrector left
#   BRAE_CONTROL_OUTER_MOVE_OLD_FLUX_STALE=1           ME: fvc::ddtCorr's Sf & Uf.oldTime() on the first move's areas
#   BRAE_CONTROL_MOVING_RESTART_LEVELS_UNREAD=1        O: meshPhi, V0 and Uf_0 not read
#   BRAE_CONTROL_RESTART_V00_UNSET=1                   R: V00 not made from the V0 read (the first step makes it from its own)
#   BRAE_CONTROL_BACKWARD_NO_OLD_WRITE=1               B: no old levels written (U_0, phi_0, V0, Uf_0)
#   BRAE_CONTROL_OLD_LEVEL_WRITE_FIRST_STEP=1          B1: U_0 written from the first step
# CRANKNICOLSON (BRAE_BM_DDT, the ddtSchemes default entry: backward unless set, e.g. "CrankNicolson 0.9"). The same arms; the
# premises and controls are the scheme's own. OpenFOAM's CrankNicolson writes U_0 from the first step (its fvm::ddt asks for
# U.oldTime().oldTime() first, CrankNicolsonDdtScheme.C:861), Uf_0 from the third (fvcDdtUfCorr's first evaluation is the
# second step's), and its DDt0Fields meshPhiCN_0, ddtCorrDdt0(U) and ddtCorrDdt0(Uf) from their creation; its restarts read
# them. Controls (ME and its three are backward's run only: ME is Euler whatever the scheme):
#   BRAE_CONTROL_CN_DDT0_STATIC_FORM=1                 C: ddt0 updated in the static form, unweighted by V0 and V00
#   BRAE_CONTROL_CN_MESH_PHI_RAW=1                     C and I: mesh.phi() itself, Euler's
#   BRAE_CONTROL_CN_UF_DDTCORR_OMITTED=1               C: fvc::ddtCorr omitted on the moving mesh
#   BRAE_CONTROL_MESH_PHI_OLD_ALWAYS=1                 I: mesh.phi()'s old level aged at every index, made or not
#   BRAE_CONTROL_CN_RESTART_UF_OLD2_COPY=1             IO: Uf's old-old level a copy of the old, not Uf_0 as read
#   BRAE_CONTROL_MOVING_RESTART_LEVELS_UNREAD=1        O, as backward's
#   BRAE_CONTROL_RESTART_V00_UNSET=1                   R, as backward's
#   BRAE_CONTROL_BACKWARD_NO_OLD_WRITE=1               B, as backward's
#   BRAE_CONTROL_CN_OLD_LEVEL_WRITE_SECOND_STEP=1      B1: U_0 written from the second step, as backward's
#   MEASURED (Arrhenius 6203747, 2026-12-05), CrankNicolson 0.9: C 1.3e-9, I 3.4e-10, IO 7.9e-11, M 4.7e-10, R 7.3e-10,
#   O 6.8e-10, B 7.4e-10, R1 2.0e-10, O1 2.0e-10, B1 4.7e-11, A 6.2e-9 (times within 4.0e-12), all within BOUND; before the
#   moving forms 8.8 at step 2 (6148418). Controls 2.9e-4 (CN_MESH_PHI_RAW on C) to 3.9e+1. CrankNicolson 1: the same order
#   but A 2.9e-8, p alone (U, phi, Uf within 1.2e-10), growing over the 24 writes. OpenFOAM against itself on that arm with
#   p by PCG/DIC in place of GAMG, the same tolerance, as brae solves p with another solver: 1.7e-8, p alone, at the same
#   cell; with the cone one ulp faster, 1.3e-9 (Arrhenius 6204511; under 0.9 7.3e-9 and 4.9e-9, brae 6.2e-9). Undamped,
#   CrankNicolson 1 carries each step's solver-tolerance difference in p forward. So BOUND_A 3e-7 under CrankNicolson 1,
#   ten times what it measured; every other arm keeps BOUND.
# BRAE_BM_BOUND=report prints every figure and judges none (how the bounds above were measured).
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_BM_BOUND:-2e-8}
BOUND_A=${BRAE_BM_BOUND_A:-$BOUND}   # the adjustable-deltaT arm's: its own under CrankNicolson 1 (see MEASURED)
TIMES=${BRAE_BM_TIMES:-4e-11}
if [ "$BOUND" = report ]; then
    TIMES=report
    BOUND_A=report
fi
RS=${BRAE_BM_RESTART_STEP:-2}
DDT=${BRAE_BM_DDT:-backward}   # the ddtSchemes default entry
# the restart levels OpenFOAM's writes hold at step RS and at step 1, of LEVELS, in that order
LEVELS="meshPhi V0 U_0 Uf_0 meshPhiCN_0 ddtCorrDdt0(U) ddtCorrDdt0(Uf)"
case "$DDT" in
    backward)
        HOLD_RS="meshPhi V0 U_0 Uf_0"
        HOLD_1="meshPhi V0"
        ;;
    CrankNicolson*)
        HOLD_RS="meshPhi V0 U_0 meshPhiCN_0 ddtCorrDdt0(U) ddtCorrDdt0(Uf)"
        HOLD_1="meshPhi V0 U_0 meshPhiCN_0 ddtCorrDdt0(U) ddtCorrDdt0(Uf)"
        [ "$RS" = 2 ] || { echo "FAIL: CrankNicolson's step-$RS levels are not stated here"; exit 1; }
        ;;
    *)
        echo "FAIL: BRAE_BM_DDT=$DDT is neither backward nor CrankNicolson"
        exit 1
        ;;
esac
FIELDS="U p phi Uf meshPhi"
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
W=${BRAE_BM_KEEP:-$(mktemp -d)}
[ -n "${BRAE_BM_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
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
    # BRAE_BM_ENV: extra environment for every brae run (a refusal's control, to measure what is still refused)
    ( cd "$d" && env ${BRAE_BM_ENV:-} "$@" timeout 1200 "$BIN" -case . > "log.$tag" 2>&1 ) \
        || { echo "FAIL: brae in $d ($tag)"; grep -v NOTICE "$d/log.$tag" | tail -5; exit 1; }
}
tlist() { (cd "$1" && ls -d [0-9]* 2> /dev/null | grep -vx 0 | sort -g | awk -v a="$2" -v b="$3" '$1 + 0 > a + 0 && $1 + 0 < b + 0' \
          | paste -sd,); }
# "<rel> <time> <field> <entry>", the worst entry of U p phi at <times>, a patch's on the larger of its own and its field's
# internal scale; inf when an entry is on one side only or nothing was compared, a field written by neither run skipped
worst()   # <reference case> <case> <times>
{
    python3 "$CMP" "$1" "$2" "$3" $FIELDS | python3 -c "
import sys
# a field neither run wrote at a time agrees (OpenFOAM writes no meshPhi at a step without a move); on one side only, inf
lines = [l for l in sys.stdin if l.strip() and not l.startswith('MAX') and 'missing: reference False other False' not in l]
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
    cp -r "$1/constant" "$1/system" "$1/$2" "$3/"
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
EOF
( cd "$W/base" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }
grep -q -E 'velocityComponentLaplacian' "$W/base/constant/dynamicMeshDict" || { echo "FAIL: the case does not move"; exit 1; }
grep -q -E 'movingWallVelocity' "$W/base/0/U" || { echo "FAIL: the cone is not a movingWallVelocity"; exit 1; }

variant()   # <dest> <python statements on d>: a copy of the base case, edited
{
    rm -rf "$1"
    cp -r "$W/base" "$1"
    python3 - "$1" "$2" <<'EOF' || { echo "FAIL: staging $1"; exit 1; }
import re, sys
d = sys.argv[1]

def put(path, key, value):
    s = open(path).read()
    s2, n = re.subn(r'(?m)^(\s*)%s\s[^;]*;' % key, r'\g<1>%s %s;' % (key, value), s)
    if n == 0:
        s2 = s.rstrip('\n') + '\n%s %s;\n' % (key, value)
    open(path, 'w').write(s2)

def inPimple(key, value):
    p = d + '/system/fvSolution'
    s = open(p).read()
    s2, n = re.subn(r'(?m)^(\s*)%s\s[^;]*;' % key, r'\g<1>%s %s;' % (key, value), s)
    if n == 0:
        s2, n = re.subn(r'(PIMPLE\s*\{)', r'\1\n    %s %s;' % (key, value), s)
        assert n == 1, key
    open(p, 'w').write(s2)

def finalMotion():
    # a later outer corrector solves the motion on its Final entry, cellMotionUxFinal, which the tutorial does not name
    p = d + '/system/fvSolution'
    s = open(p).read()
    s2, n = re.subn(r'(?m)^(\s*)cellMotionUx\s*$', r'\g<1>"cellMotionUx.*"', s)
    assert n == 1, 'cellMotionUx'
    open(p, 'w').write(s2)

exec(sys.argv[2])
EOF
}

# ---- OpenFOAM -------------------------------------------------------------------------------------------------------------
cp -r "$W/base" "$W/of"
ofrun "$W/of" cont
T=$(tlist "$W/of" 0 1)
[ "$(echo "$T" | tr ',' '\n' | wc -l)" = 6 ] || { echo "FAIL: OpenFOAM wrote $T, not six steps"; exit 1; }
TR=$(echo "$T" | cut -d, -f"$RS")
L=$(echo "$T" | cut -d, -f$((RS + 1))-)
startFrom "$W/of" "$TR" "$W/of_r"
ofrun "$W/of_r" rest
levels()   # <case> <time>: the restart levels of LEVELS its write at <time> holds
{
    local f out=""
    for f in $LEVELS; do
        [ -f "$1/$2/$f" ] && out="$out $f"
    done
    echo "${out# }"
}
[ "$(levels "$W/of" "$TR")" = "$HOLD_RS" ] && say "P: OpenFOAM's step-$RS write holds $HOLD_RS of $LEVELS" PASS \
    || say "P: OpenFOAM's step-$RS write holds $HOLD_RS of $LEVELS (it holds: $(levels "$W/of" "$TR"))" FAIL
judge "P: OpenFOAM restarted from step $RS against its own continuous run (reported)" report "$W/of" "$W/of_r" "$L"
T1=$(echo "$T" | cut -d, -f1)
L1=$(echo "$T" | cut -d, -f2-)
startFrom "$W/of" "$T1" "$W/of_r1"
ofrun "$W/of_r1" rest
[ "$(levels "$W/of" "$T1")" = "$HOLD_1" ] && say "P1: OpenFOAM's step-1 write holds $HOLD_1 of $LEVELS" PASS \
    || say "P1: OpenFOAM's step-1 write holds $HOLD_1 of $LEVELS (it holds: $(levels "$W/of" "$T1"))" FAIL
variant "$W/of_i" "open(d + '/constant/dynamicMeshDict', 'a').write('\\nupdateControl   timeStep;\\nupdateInterval  2;\\n')"
ofrun "$W/of_i" cont
TI3=$(echo "$T" | cut -d, -f3)
LI=$(echo "$T" | cut -d, -f4-)
startFrom "$W/of_i" "$TI3" "$W/of_ir"
ofrun "$W/of_ir" rest
variant "$W/of_m" "inPimple('nOuterCorrectors', '2'); inPimple('moveMeshOuterCorrectors', 'yes'); finalMotion()"
ofrun "$W/of_m" cont
if [ "$DDT" = backward ]; then
    variant "$W/of_me" "inPimple('nOuterCorrectors', '2'); inPimple('moveMeshOuterCorrectors', 'yes'); finalMotion(); \
p = d + '/system/fvSchemes'; s = open(p).read(); s, n = re.subn(r'(ddtSchemes\s*\{\s*default\s+)[^;]+;', r'\g<1>Euler;', s); assert n == 1; open(p, 'w').write(s)"
    ofrun "$W/of_me" cont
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
cp -r "$W/of_i" "$W/b_i"
rm -rf "$W/b_i/"[1-9]* "$W/b_i/"0.0* "$W/b_i/log."*
brrun "$W/b_i" cont
judge "I: updateInterval 2, brae against OpenFOAM, steps 1-6" "$BOUND" "$W/of_i" "$W/b_i" "$T"
startFrom "$W/of_i" "$TI3" "$W/b_io"
brrun "$W/b_io" rest
judge "IO: updateInterval 2, brae from OpenFOAM's step 3 against OpenFOAM from the same write" "$BOUND" "$W/of_ir" "$W/b_io" "$LI"
cp -r "$W/of_m" "$W/b_m"
rm -rf "$W/b_m/"[1-9]* "$W/b_m/"0.0* "$W/b_m/log."*
brrun "$W/b_m" cont
judge "M: moveMeshOuterCorrectors, brae against OpenFOAM, steps 1-6" "$BOUND" "$W/of_m" "$W/b_m" "$T"
if [ "$DDT" = backward ]; then
    cp -r "$W/of_me" "$W/b_me"
    rm -rf "$W/b_me/"[1-9]* "$W/b_me/"0.0* "$W/b_me/log."*
    brrun "$W/b_me" cont
    judge "ME: moveMeshOuterCorrectors under Euler, brae against OpenFOAM, steps 1-6" "$BOUND" "$W/of_me" "$W/b_me" "$T"
fi
startFrom "$W/b" "$TR" "$W/b_r"
brrun "$W/b_r" rest
judge "R: brae from its own step $RS against OpenFOAM from its own" "$BOUND" "$W/of_r" "$W/b_r" "$L"
startFrom "$W/of" "$TR" "$W/b_o"
brrun "$W/b_o" rest
judge "O: brae from OpenFOAM's step $RS against OpenFOAM from the same write" "$BOUND" "$W/of_r" "$W/b_o" "$L"
[ "$(levels "$W/b" "$TR")" = "$HOLD_RS" ] && say "B: brae's step-$RS write holds $HOLD_RS of $LEVELS" PASS \
    || say "B: brae's step-$RS write holds $HOLD_RS of $LEVELS (it holds: $(levels "$W/b" "$TR"))" FAIL
startFrom "$W/b" "$TR" "$W/of_b"
ofrun "$W/of_b" rest
judge "B: OpenFOAM from brae's step $RS against OpenFOAM from its own" "$BOUND" "$W/of_r" "$W/of_b" "$L"
[ "$(levels "$W/b" "$T1")" = "$HOLD_1" ] && say "B1: brae's step-1 write holds $HOLD_1 of $LEVELS" PASS \
    || say "B1: brae's step-1 write holds $HOLD_1 of $LEVELS (it holds: $(levels "$W/b" "$T1"))" FAIL
startFrom "$W/b" "$T1" "$W/b_r1"
brrun "$W/b_r1" rest
judge "R1: brae from its own step 1 against OpenFOAM from its own" "$BOUND" "$W/of_r1" "$W/b_r1" "$L1"
startFrom "$W/of" "$T1" "$W/b_o1"
brrun "$W/b_o1" rest
judge "O1: brae from OpenFOAM's step 1 against OpenFOAM from the same write" "$BOUND" "$W/of_r1" "$W/b_o1" "$L1"
startFrom "$W/b" "$T1" "$W/of_b1"
ofrun "$W/of_b1" rest
judge "B1: OpenFOAM from brae's step 1 against OpenFOAM from its own" "$BOUND" "$W/of_r1" "$W/of_b1" "$L1"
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
judge "A: adjustTimeStep, brae against OpenFOAM at every write (deltaT varies)" "$BOUND_A" "$W/of_a" "$W/b_ap" "$TA"

# ---- controls ---------------------------------------------------------------------------------------------------------------
control()   # <dest> <copy of> <how: cont|rest> <control> <label> <reference case> <times> [<start time> for a restart]
{
    if [ "$3" = rest ]; then
        startFrom "$2" "$8" "$1"
    else
        cp -r "$2" "$1"
        rm -rf "$1/"[1-9]* "$1/"0.0* "$1/log."*
    fi
    brrun "$1" "$3" "BRAE_CONTROL_$4=1"
    red "control $4 on $5" "$BOUND" "$6" "$1" "$7"
}
if [ "$DDT" = backward ]; then
    control "$W/c_v00" "$W/base" cont BACKWARD_V00_AS_V0 C "$W/of" "$T"
    control "$W/c_raw" "$W/base" cont BACKWARD_MESH_PHI_RAW C "$W/of" "$T"
    control "$W/c_iraw" "$W/b_i" cont BACKWARD_MESH_PHI_RAW I "$W/of_i" "$T"
    for ctl in OLD_VOLUME_EVERY_MOVE OUTER_MOVE_OLD_POINTS_CURRENT OUTER_MOVE_OLD_FLUX_STALE; do
        control "$W/c_me_$ctl" "$W/b_me" cont "$ctl" ME "$W/of_me" "$T"
    done
else
    control "$W/c_cnst" "$W/base" cont CN_DDT0_STATIC_FORM C "$W/of" "$T"
    control "$W/c_raw" "$W/base" cont CN_MESH_PHI_RAW C "$W/of" "$T"
    control "$W/c_iraw" "$W/b_i" cont CN_MESH_PHI_RAW I "$W/of_i" "$T"
    control "$W/c_ufo" "$W/base" cont CN_UF_DDTCORR_OMITTED C "$W/of" "$T"
    control "$W/c_mpa" "$W/b_i" cont MESH_PHI_OLD_ALWAYS I "$W/of_i" "$T"
    control "$W/c_uf2" "$W/of_i" rest CN_RESTART_UF_OLD2_COPY IO "$W/of_ir" "$LI" "$TI3"
fi
control "$W/c_lu" "$W/of" rest MOVING_RESTART_LEVELS_UNREAD O "$W/of_r" "$L" "$TR"
control "$W/c_v00r" "$W/b" rest RESTART_V00_UNSET R "$W/of_r" "$L" "$TR"
# a write's controls: OpenFOAM restarted from what brae wrote under them
cp -r "$W/base" "$W/c_nw"
brrun "$W/c_nw" cont BRAE_CONTROL_BACKWARD_NO_OLD_WRITE=1
startFrom "$W/c_nw" "$TR" "$W/c_nwof"
ofrun "$W/c_nwof" rest
red "control BACKWARD_NO_OLD_WRITE on B" "$BOUND" "$W/of_r" "$W/c_nwof" "$L"
WRITE1=$([ "$DDT" = backward ] && echo OLD_LEVEL_WRITE_FIRST_STEP || echo CN_OLD_LEVEL_WRITE_SECOND_STEP)
cp -r "$W/base" "$W/c_fw"
brrun "$W/c_fw" cont "BRAE_CONTROL_$WRITE1=1"
startFrom "$W/c_fw" "$T1" "$W/c_fwof"
ofrun "$W/c_fwof" rest
red "control $WRITE1 on B1" "$BOUND" "$W/of_r1" "$W/c_fwof" "$L1"

echo "pimple_backward_moving_vs_openfoam: $([ $fail = 0 ] && echo PASS || echo FAIL) (work in $W)"
exit $fail
