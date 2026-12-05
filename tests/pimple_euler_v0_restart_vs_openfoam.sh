#!/usr/bin/env bash
# pimpleFoam under Euler on a moving mesh, restarted from a write that holds the old cell volumes V0, against OpenFOAM v2412.
#
# WHAT IT HOLDS. fvMesh's constructor reads <time>/V0 when the start holds it and calls V00(), which makes V0 AUTO_WRITE
# (fvMesh.C:306-325, fvMeshGeometry.C:233-256); fvMesh::writeObject then writes V0 at every write (fvMesh.C:1110-1114),
# whatever the ddt scheme. A start without V0 but with meshPhi takes V0 as the current volumes, NO_WRITE (fvMesh.C:333-370).
# Euler's fvm::ddt on a moving mesh reads V0 through Vsc0() (EulerDdtScheme.C:385-392), and a step that does not update the
# mesh does not store V0 (dynamicFvMesh::controlledUpdate, fvMesh::storeOldVol), so the first such step after a restart
# runs on the V0 the restart left. A write that holds V0 under Euler is a continuation of one that did: a backward or
# CrankNicolson run's (both construct V00), or a restart from one.
#
# THE CASE. incompressible/pimpleFoam/laminar/movingCone as shipped (velocityComponentLaplacian, the cone a
# movingWallVelocity), updateControl timeStep with updateInterval 2 (the mesh moves at even time indices, timeControl.C:186-192),
# laplacian and snGrad uncorrected, every solve tight (tolerance 1e-12, relTol 0), deltaT 5e-6, written every step at
# writePrecision 17. THE SEED: OpenFOAM's run of it under backward, whose step-2 write (after a move) holds V0 and meshPhi;
# every run below continues that write under Euler. Step 3 does not move, so its ddt reads the seed's V0; step 4 moves; a
# restart from step 4 takes step 5, which does not move, on that write's V0.
#
# THE MEASURE. Every entry of U p phi Uf meshPhi (tests/pimple_entry_compare.py), a patch's on the larger of its own scale and
# its field's internal one, and V0's values, at every write after the start.
#
# ARMS
#   P   premise: OpenFOAM's step-2 seed holds meshPhi and V0, and its Euler continuation writes V0 (step 4 checked)
#   PC  premise: OpenFOAM restarted from its own step-4 write against its continuous run, past 10 x BOUND. Step 5 does not
#       move the mesh, and movingWallVelocity takes its old points from the last move, which after a restart are the
#       current ones: the wall loses its velocity there (movingWall 1.0, U 0.11 inside). So every restart below is judged
#       against OpenFOAM's own restart from the same write, not against a continuous run
#   PV  premise: OpenFOAM restarted from its own step-4 write with V0 removed (V0 = V) against the same with V0, past
#       10 x BOUND: the case can see a restart's V0
#   C   brae from the seed against OpenFOAM from the seed, steps 3-6; CV the same for V0's values
#   R   brae from its own step 4 against OpenFOAM from its own, steps 5-6
#   O   brae from OpenFOAM's step 4 against OpenFOAM from the same write
#   B   OpenFOAM from brae's step 4 against OpenFOAM from its own; BV brae's step-4 write holds V0
#   E   the mesh moving every step (no updateControl), the same seed and continuation: EC as C (and V0), EB as B. The first
#       move overwrites the restart's V0, so these hold the files and the moving steps only
#   A   adjustTimeStep yes (maxCo 0.2), the seed under it: brae from it against OpenFOAM from it, the same number of writes,
#       their times within TIMES, each paired with OpenFOAM's by its index; AB OpenFOAM from brae's fourth write against
#       OpenFOAM from its own
# CONTROLS, each a run that completes and must go red, past 10 x BOUND:
#   BRAE_CONTROL_MOVING_RESTART_LEVELS_UNREAD=1   C: the seed's meshPhi and V0 not read (step 3 on the current volumes)
#   BRAE_CONTROL_EULER_V0_UNWRITTEN=1             B: V0 written under backward and CrankNicolson only, as before
# BRAE_EV_BOUND=report prints every figure and judges none (how the bounds are measured).
# MEASURED (Arrhenius 6208789, GH200), worst entry of U p phi Uf meshPhi (V0 where named):
#   fix:     C 5.1e-10, CV 9.4e-15, R 2.3e-10, O 2.3e-10, B 4.4e-11, EC 1.6e-10, EB 5.8e-11, A 3.5e-10 (16 writes, times
#            1.1e-11), AB 6.3e-11. BOUND 6e-9 and TIMES 2e-10: ten times the worst, rounded up.
#   before (develop 9ad656fc, no V0 written under Euler): CV, EC and A V0 missing, R 8.4e-3, B 8.4e-3, AB 4.0e-3, BV
#            red; C 5.1e-10 and O 2.3e-10 as now (brae already read the seed's V0).
#   premises PC 1.0 (the wall), PV 8.4e-3; controls LEVELS_UNREAD 1.2e-2, EULER_V0_UNWRITTEN 8.4e-3.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_EV_BOUND:-6e-9}
TIMES=${BRAE_EV_TIMES:-2e-10}
[ "$BOUND" = report ] && TIMES=report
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
W=${BRAE_EV_KEEP:-$(mktemp -d)}
[ -n "${BRAE_EV_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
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
tlist() { (cd "$1" && ls -d [0-9]* 2> /dev/null | grep -vx 0 | sort -g | paste -sd,); }
nth() { echo "$1" | cut -d, -f"$2"; }
# "<rel> <time> <field> <entry>", the worst entry of <fields> at <times>, a patch's on the larger of its own and its field's
# internal scale; inf when an entry is on one side only or nothing was compared, a field written by neither run skipped
worst()   # <reference case> <case> <times> <fields>
{
    python3 "$CMP" "$1" "$2" "$3" $4 | python3 -c "
import sys
# a field neither run wrote at a time agrees (OpenFOAM writes no meshPhi at a step without a move); on one side only, inf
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
    w=$(worst "$3" "$4" "$5" "$FIELDS")
    if [ "$2" = report ]; then say "$1 (worst $w)" INFO; return; fi
    gt "${w%% *}" "$(python3 -c "print(10*float('$2'))")" && say "$1 red: worst $w, above 10 x $2" PASS \
        || say "$1 red: worst $w, not above 10 x $2" FAIL
}
holds()   # <label> <case> <time> <file>
{
    [ -f "$2/$3/$4" ] && say "$1" PASS || say "$1 (it does not)" FAIL
}
startFrom()   # <source case> <time> <dest>
{
    rm -rf "$3"
    mkdir -p "$3"
    cp -r "$1/constant" "$1/system" "$1/$2" "$3/"
    sed -i -E 's/^(startFrom[[:space:]]+)[^;]*;/\1latestTime;/' "$3/system/controlDict"
}
euler()   # <case>: the ddtSchemes default entry Euler
{
    sed -i -E 's/^([[:space:]]*default[[:space:]]+)backward;/\1Euler;/' "$1/system/fvSchemes"
    grep -q -E '^[[:space:]]*default[[:space:]]+Euler;' "$1/system/fvSchemes" || { echo "FAIL: Euler not set in $1"; exit 1; }
}
seed()   # <backward run> <time> <dest>: the backward run's write at <time>, continued under Euler
{
    startFrom "$1" "$2" "$3"
    euler "$3"
}
# <src> <reference> <dest>: src's writes after its start, renamed to the reference's times by their index (deltaT one ulp
# apart would name a write otherwise)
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

# ---- staging -----------------------------------------------------------------------------------------------------------
mkdir -p "$W/base1"
cp -r "$ST/0" "$ST/constant" "$ST/system" "$W/base1/"
python3 - "$W/base1" <<'EOF' || { echo "FAIL: staging"; exit 1; }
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
sub(d + '/system/fvSchemes', r'(ddtSchemes\s*\{\s*default\s+)\w+;', r'\g<1>backward;')
p = d + '/system/fvSolution'
s = open(p).read()
s = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', s)
s = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', s)
open(p, 'w').write(s)
EOF
( cd "$W/base1" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }
grep -q -E 'velocityComponentLaplacian' "$W/base1/constant/dynamicMeshDict" || { echo "FAIL: the case does not move"; exit 1; }
cp -r "$W/base1" "$W/base"
printf '\nupdateControl   timeStep;\nupdateInterval  2;\n' >> "$W/base/constant/dynamicMeshDict"
cp -r "$W/base" "$W/base_a"
for kv in "adjustTimeStep yes" "maxCo 0.2" "maxDeltaT 1" "endTime 5e-05"; do
    k=${kv%% *}; v=${kv#* }
    if grep -q -E "^$k[[:space:]]" "$W/base_a/system/controlDict"
    then sed -i -E "s/^$k[[:space:]][^;]*;/$k $v;/" "$W/base_a/system/controlDict"
    else printf '%-16s%s;\n' "$k" "$v" >> "$W/base_a/system/controlDict"
    fi
done

# ---- OpenFOAM ---------------------------------------------------------------------------------------------------------------
cp -r "$W/base" "$W/of_bw"
ofrun "$W/of_bw" seed
T=$(tlist "$W/of_bw")
[ "$(echo "$T" | tr ',' '\n' | wc -l)" = 6 ] || { echo "FAIL: OpenFOAM wrote $T, not six steps"; exit 1; }
T2=$(nth "$T" 2)
T4=$(nth "$T" 4)
LC=$(echo "$T" | cut -d, -f3-)
L5=$(echo "$T" | cut -d, -f5-)
grep -q -E 'Mesh update triggered' "$W/of_bw/log.seed" || say "P: OpenFOAM's log names no triggered update" INFO
holds "P: OpenFOAM's step-2 seed (backward) holds V0" "$W/of_bw" "$T2" V0
holds "P: OpenFOAM's step-2 seed (backward) holds meshPhi" "$W/of_bw" "$T2" meshPhi
seed "$W/of_bw" "$T2" "$W/of_c"
ofrun "$W/of_c" cont
holds "P: OpenFOAM's Euler continuation writes V0 (step 4)" "$W/of_c" "$T4" V0
startFrom "$W/of_c" "$T4" "$W/of_r"
ofrun "$W/of_r" rest
red "PC: OpenFOAM restarted from its own step 4 against its continuous run" "$BOUND" "$W/of_c" "$W/of_r" "$L5"
startFrom "$W/of_c" "$T4" "$W/of_rnv"
rm -f "$W/of_rnv/$T4/V0" "$W/of_rnv/$T4/V0.gz"
ofrun "$W/of_rnv" rest
red "PV: OpenFOAM from its own step 4 without V0 against the same with it" "$BOUND" "$W/of_r" "$W/of_rnv" "$L5"
# every step
cp -r "$W/base1" "$W/of_bw1"
ofrun "$W/of_bw1" seed
[ "$(tlist "$W/of_bw1")" = "$T" ] || { echo "FAIL: the every-step seed wrote $(tlist "$W/of_bw1"), not $T"; exit 1; }
seed "$W/of_bw1" "$T2" "$W/of_c1"
ofrun "$W/of_c1" cont
startFrom "$W/of_c1" "$T4" "$W/of_r1"
ofrun "$W/of_r1" rest
# adjustable deltaT
cp -r "$W/base_a" "$W/of_bwa"
ofrun "$W/of_bwa" seed
TA=$(tlist "$W/of_bwa")
TA2=$(nth "$TA" 2)
seed "$W/of_bwa" "$TA2" "$W/of_ca"
ofrun "$W/of_ca" cont
TCA=$(tlist "$W/of_ca" | cut -d, -f2-)
TA4=$(nth "$(tlist "$W/of_ca")" 3)   # the continuation's fourth write: its times are its own from step 3 on
startFrom "$W/of_ca" "$TA4" "$W/of_ra"
ofrun "$W/of_ra" rest
LA5=$(tlist "$W/of_ra" | cut -d, -f2-)

# ---- brae ---------------------------------------------------------------------------------------------------------------
seed "$W/of_bw" "$T2" "$W/b_c"
brrun "$W/b_c" cont
judge "C: brae from the seed against OpenFOAM from it, steps 3-6" "$BOUND" "$W/of_c" "$W/b_c" "$LC"
judge "CV: V0, brae from the seed against OpenFOAM from it, steps 3-6" "$BOUND" "$W/of_c" "$W/b_c" "$LC" V0
startFrom "$W/b_c" "$T4" "$W/b_r"
brrun "$W/b_r" rest
judge "R: brae from its own step 4 against OpenFOAM from its own, steps 5-6" "$BOUND" "$W/of_r" "$W/b_r" "$L5"
startFrom "$W/of_c" "$T4" "$W/b_o"
brrun "$W/b_o" rest
judge "O: brae from OpenFOAM's step 4 against OpenFOAM from the same write" "$BOUND" "$W/of_r" "$W/b_o" "$L5"
holds "BV: brae's step-4 write holds V0" "$W/b_c" "$T4" V0
startFrom "$W/b_c" "$T4" "$W/of_b"
ofrun "$W/of_b" rest
judge "B: OpenFOAM from brae's step 4 against OpenFOAM from its own" "$BOUND" "$W/of_r" "$W/of_b" "$L5"
seed "$W/of_bw1" "$T2" "$W/b_c1"
brrun "$W/b_c1" cont
judge "EC: every step, brae from the seed against OpenFOAM from it, steps 3-6" "$BOUND" "$W/of_c1" "$W/b_c1" "$LC" "$FIELDS V0"
startFrom "$W/b_c1" "$T4" "$W/of_b1"
ofrun "$W/of_b1" rest
judge "EB: every step, OpenFOAM from brae's step 4 against OpenFOAM from its own" "$BOUND" "$W/of_r1" "$W/of_b1" "$L5"
seed "$W/of_bwa" "$TA2" "$W/b_ca"
brrun "$W/b_ca" cont
TCB=$(tlist "$W/b_ca" | cut -d, -f2-)
dts=$(python3 -c "
a = [float(x) for x in '$TCA'.split(',')]; b = [float(x) for x in '$TCB'.split(',')]
print(len(a), len(b), '%.3e' % max(abs(x - y)/x for x, y in zip(a, b)) if len(a) == len(b) and a else 'inf')")
read -r na nb dtr <<< "$dts"
if [ "$TIMES" = report ]; then
    say "A: writes OpenFOAM $na, brae $nb, times within $dtr" INFO
elif [ "$na" = "$nb" ] && [ "$na" -ge 4 ] && le "$dtr" "$TIMES"; then
    say "A: the same $na writes as OpenFOAM's under adjustTimeStep, times within $TIMES ($dtr)" PASS
else
    say "A: writes OpenFOAM $na, brae $nb, times within $TIMES ($dtr)" FAIL
fi
paired "$W/b_ca" "$W/of_ca" "$W/b_cap"
judge "A: adjustTimeStep, brae from the seed against OpenFOAM from it, every write" "$BOUND" "$W/of_ca" "$W/b_cap" "$TCA" \
    "$FIELDS V0"
startFrom "$W/b_ca" "$(nth "$(tlist "$W/b_ca")" 3)" "$W/of_ba"
ofrun "$W/of_ba" rest
paired "$W/of_ba" "$W/of_ra" "$W/of_bap"
judge "AB: adjustTimeStep, OpenFOAM from brae's fourth write against OpenFOAM from its own" "$BOUND" "$W/of_ra" "$W/of_bap" "$LA5"

# ---- controls ---------------------------------------------------------------------------------------------------------------
seed "$W/of_bw" "$T2" "$W/c_lu"
brrun "$W/c_lu" cont BRAE_CONTROL_MOVING_RESTART_LEVELS_UNREAD=1
red "control MOVING_RESTART_LEVELS_UNREAD on C" "$BOUND" "$W/of_c" "$W/c_lu" "$LC"
seed "$W/of_bw" "$T2" "$W/c_nw"
brrun "$W/c_nw" cont BRAE_CONTROL_EULER_V0_UNWRITTEN=1
startFrom "$W/c_nw" "$T4" "$W/c_nwof"
ofrun "$W/c_nwof" rest
red "control EULER_V0_UNWRITTEN on B" "$BOUND" "$W/of_r" "$W/c_nwof" "$L5"

echo "pimple_euler_v0_restart_vs_openfoam: $([ $fail = 0 ] && echo PASS || echo FAIL) (work in $W)"
exit $fail
