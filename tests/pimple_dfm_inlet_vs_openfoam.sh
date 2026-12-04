#!/usr/bin/env bash
# The digital-filter inlet (turbulentDigitalFilterInlet, DFM and FSM) on U, against OpenFOAM v2412, instantaneously.
#
# WHAT IT HOLDS. turbulentDigitalFilterInletFvPatchField draws, at each time index, a field of correlated fluctuations from
# a box of Gaussian random numbers filtered by kernels sized from L (IntegralScaleBox.C), maps it from a virtual plane onto
# the patch through a faceAreaWeightAMI with reverseTarget (mapL), scales it by the Lund-Wu-Squires transform of R (mapR)
# and adds the mean with a flow-rate correction (mapMean); FSM replaces the streamwise convolution by a correlation with the
# last step. The box's Random is seeded from time(0) (IntegralScaleBox.C:556). brae seeds the same way, so with time()
# pinned in BOTH codes (tests/time_pin.c, LD_PRELOAD) the two draw the same numbers and the inlet is compared
# instantaneously, entry by entry -- the RNG itself is gated bit for bit by tests/random_vs_openfoam.sh, the statistics by
# tests/test_dfm_statistics.cu. brae refused the type by name, so pimpleFoam/LES/planeChannel's DFM and FSM set-ups could
# not run.
#
# THE FIXTURE: planeChannel's common setup and its DFM/FSM inlet entries as shipped (n (64 70), the tutorial's L, mean and R
# mappedFile from its boundaryData, nearest), its advective outlet, on the coarsened mesh of
# pimple_advective_vs_openfoam.sh (40 x 2*12 x 10 cells), pimpleFoam with a PIMPLE dictionary for the tutorial's PISO one.
# Every solve tight, deltaT the tutorial's.
# THE ARMS, each every entry of p, U and nut on the larger of its own and its field's internal scale, rel <= BOUND:
#   D1  DFM, backward, 4 steps from the start
#   D2  FSM, backward, 4 steps
#   D3  DFM, Euler, a restart from OpenFOAM's own write at step 2, to step 4, against OpenFOAM restarted from it: both
#       draw a new box at the restart (the box is not written), from the same pinned second
#   D4  DFM, backward, 200 steps written every 100: the inlet's own U entry only (the generator does not read the flow, so
#       it holds where the LES cells have parted); control BRAE_CONTROL_DFM_SHIFT_LEFT
# PREMISES: OpenFOAM pinned to one second twice gives one inlet; pinned to another, another; brae pinned twice, one.
# CONTROLS, each must exceed the bound: BRAE_CONTROL_DFM_SEED_OFFSET (the next second) on D1 and D3; _LUND_DIAGONAL (R's
# off-diagonal dropped), _SHIFT_LEFT (the box rotated the wrong way) and _KERNEL_SWAPPED (the other kernel) on D1;
# _FSM_NO_CORRELATE on D2. Not witnessed here: the flow-rate correction, which is 1 to round-off on a planar patch.
# MEASURED (Arrhenius 5997806, develop 0aea8a42 + the advective outlet + this change): D1 3.9e-11, D2 7.8e-12, D3 1.0e-11, so
# BOUND is 4e-10; the controls SEED_OFFSET 7.6 (D1) and 3.1 (D3), LUND_DIAGONAL 5.8e-02, SHIFT_LEFT 3.1, KERNEL_SWAPPED 4.9,
# FSM_NO_CORRELATE 1.4e+01. Where OpenFOAM runs in an apptainer container (Arrhenius) the pin reaches it through
# APPTAINERENV_LD_PRELOAD; without it the first premise read 3.1e-01 (5990520). BRAE_DFM_REPORT=1 reports the numbers
# without judging them.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU, a C compiler or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=4e-10
REPORT=${BRAE_DFM_REPORT:-}
SEED=1764600000
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
command -v gcc > /dev/null 2>&1 || { echo "SKIP: no C compiler for the time() pin"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TROOT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
PCR="$TROOT/incompressible/pimpleFoam/LES/planeChannel/setups.orig"
PC="$PCR/common"
[ -d "$PC/system" ] || { echo "SKIP: no planeChannel tutorial at $PC"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_DFM_KEEP:-$(mktemp -d)}
[ -n "${BRAE_DFM_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
PIN=$W/time_pin.so
gcc -shared -fPIC -O2 -o "$PIN" "$ROOT/tests/time_pin.c" || { echo "FAIL: building the time() pin"; exit 1; }

# the fixture: planeChannel's common case coarsened, run by pimpleFoam, its inlet the <setup>'s (DFM or FSM) as shipped, its
# outlet advective. <case> <setup> <ddt default>
stage()
{
    local c=$1
    mkdir -p "$c"
    cp -r "$PC/constant" "$PC/system" "$c/"
    mkdir -p "$c/0"
    cp "$PC/0.orig/p" "$PC/0.orig/nut" "$PCR/$2/0.orig/U" "$c/0/"
    python3 - "$c" "$3" <<'EOF'
import re, sys
c, ddt = sys.argv[1], sys.argv[2]
b = c + '/system/blockMeshDict'
s = open(b).read()
s, k = re.subn(r'\(600 32 70\)', '(40 12 10)', s)
assert k == 2, 'planeChannel blocks moved'
open(b, 'w').write(s)
d = c + '/system/controlDict'
s = open(d).read()
s, k = re.subn(r'(?m)^application\s+pisoFoam;', 'application     pimpleFoam;', s)
assert k == 1, 'planeChannel is no longer a pisoFoam case'
i = s.index('\nfunctions')
j = s.index('{', i)
dep = 0
for k2 in range(j, len(s)):
    dep += {'{': 1, '}': -1}.get(s[k2], 0)
    if dep == 0:
        break
s = s[:i] + s[k2 + 1:]
s = re.sub(r'(?m)^timeStart\s.*$', '', s)
open(d, 'w').write(s)
f = c + '/system/fvSolution'
s = open(f).read()
i = s.index('PISO')
j = s.index('{', i)
dep = 0
for k2 in range(j, len(s)):
    dep += {'{': 1, '}': -1}.get(s[k2], 0)
    if dep == 0:
        break
s = s[:i] + ('PIMPLE\n{\n    momentumPredictor yes;\n    nOuterCorrectors 1;\n    nCorrectors     3;\n'
             '    nNonOrthogonalCorrectors 0;\n    pRefCell        0;\n    pRefValue       0;\n}') + s[k2 + 1:]
open(f, 'w').write(s)
sc = c + '/system/fvSchemes'
s = open(sc).read()
s, k = re.subn(r'(ddtSchemes\s*\{\s*default\s+)backward;', r'\g<1>' + ddt + ';', s)
assert k == 1, 'planeChannel is no longer backward'
open(sc, 'w').write(s)
u = c + '/0/U'
s = open(u).read()
assert re.search(r'type\s+turbulentDigitalFilterInlet;', s), 'the setup has no digital-filter inlet'
assert re.search(r'type\s+advective;', s), 'the setup has no advective outlet'
EOF
    ( cd "$c" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: meshing the planeChannel fixture"; tail -3 "$c/log.blockMesh"; exit 1; }
}

# controlDict: fixed deltaT, <n> steps written at full precision, no function objects; fvSolution: every solve tight
tighten()   # <case> <steps>
{
    python3 - "$1" "$2" <<'EOF'
import re, sys
c, n = sys.argv[1], int(sys.argv[2])
p = c + '/system/controlDict'
s = open(p).read()
dt = re.search(r'(?m)^deltaT\s+([^;]+);', s).group(1)
if '\nfunctions' in s:
    i = s.index('\nfunctions')
    j = s.index('{', i)
    d = 0
    for k in range(j, len(s)):
        d += {'{': 1, '}': -1}.get(s[k], 0)
        if d == 0:
            break
    s = s[:i] + s[k + 1:]
for key, v in (('startFrom', 'startTime'), ('startTime', '0'), ('endTime', '%.10g' % (n * float(dt))), ('writeControl', 'timeStep'),
               ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17')):
    s, k = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', s)
    if k == 0:
        s += '\n' + key.ljust(15) + ' ' + v + ';\n'
s, k = re.subn(r'(?m)^adjustTimeStep\s[^;]*;', 'adjustTimeStep  no;', s)
if k == 0:
    s += '\nadjustTimeStep  no;\n'
open(p, 'w').write(s)
f = c + '/system/fvSolution'
t = open(f).read()
i = t.index('solvers')
j = t.index('PIMPLE')
blk = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', t[i:j])
blk = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', blk)
blk = re.sub(r'(\bsolver\s+[^;]+;)', r'\g<1>\n        maxIter         5000;', blk)
open(f, 'w').write(t[:i] + blk + t[j:])
EOF
}

# the gate's measure over a comparison file: each patch entry on the larger of its own scale and its field's internal one
worst()
{
    python3 - "$1" <<'EOF'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
# a missing file, an entry written on one side only, sizes that differ: no rel, and never a pass
worst = float('inf') if len(rows) != len(lines) or not rows else 0.0
for r in rows:
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[2] != 'internal':
        sc = max(sc, internal.get((r[0], r[1]), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    worst = max(worst, rel)
print('%.3e' % worst)
EOF
}

times()   # the written times of an OpenFOAM run after <from>, comma-separated
{
    ( cd "$1" && ls -d [0-9]* | grep -E '^[0-9.e+-]+$' | awk -v f="$2" '$1 + 0 > f + 0' | sort -g | paste -sd, )
}

# <oracle> <brae dir> <times>: the worst entry
judge()
{
    python3 "$CMP" "$1" "$2" "$3" p U nut > "$2.cmp"
    worst "$2.cmp"
}

# <arm label> <oracle> <case to copy> <times> [env...]: the arm, measured
arm()
{
    local label=$1 of=$2 src=$3 t=$4
    shift 4
    local d="$src-br$(echo "$*" | md5sum | cut -c1-6)"
    rm -rf "$d"
    cp -r "$src" "$d"
    if ( cd "$d" && env LD_PRELOAD="$PIN" BRAE_TIME_PIN="$SEED" "$@" "$BIN" -case . > log 2>&1 ); then
        judge "$of" "$d" "$t"
    else
        echo "RUN: $(grep -v NOTICE "$d/log" | tail -1)"
    fi
}

check()   # <label> <worst>
{
    case "$2" in RUN:*) say "$1: brae runs (${2#RUN: })" FAIL; return;; esac
    if [ -n "$REPORT" ]; then
        say "$1, rel $2 (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$2') <= float('$BOUND') else 1)" \
            && say "$1 within $BOUND (worst $2)" PASS || say "$1 within $BOUND (worst $2)" FAIL
    fi
}

control()   # <label> <worst>
{
    case "$2" in RUN:*) say "control $1: brae ran (${2#RUN: })" FAIL; return;; esac
    if [ -n "$REPORT" ]; then
        say "control $1: rel $2 (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$2') > float('$BOUND') else 1)" \
            && say "control $1 goes red (rel $2)" PASS || say "control $1 goes red (rel $2)" FAIL
    fi
}

# OpenFOAM with time() pinned. Where OpenFOAM runs in an apptainer (or singularity) container started with --cleanenv, the
# host's LD_PRELOAD does not reach it: the container takes APPTAINERENV_<name> (SINGULARITYENV_<name>) as <name>. Native, the
# two are inert. The premises below hold whichever way it runs
ofpin()   # <second> <command...>
{
    local s=$1
    shift
    env LD_PRELOAD="$PIN" APPTAINERENV_LD_PRELOAD="$PIN" SINGULARITYENV_LD_PRELOAD="$PIN" BRAE_TIME_PIN="$s" \
        APPTAINERENV_BRAE_TIME_PIN="$s" SINGULARITYENV_BRAE_TIME_PIN="$s" "$@"
}
runof()   # <case>
{
    ( cd "$1" && ofpin "$SEED" nice -n 10 pimpleFoam > log 2>&1 ) \
        || { echo "FAIL: OpenFOAM on $1"; tail -5 "$1/log"; exit 1; }
}

# ---- premises: the pin reaches OpenFOAM's seed
P1=$W/P1
stage "$P1" DFM backward
tighten "$P1" 1
cp -r "$P1" "$P1-a"
cp -r "$P1" "$P1-b"
cp -r "$P1" "$P1-c"
runof "$P1-a"
runof "$P1-b"
( cd "$P1-c" && ofpin $((SEED + 1)) nice -n 10 pimpleFoam > log 2>&1 ) \
    || { echo "FAIL: OpenFOAM on $P1-c"; exit 1; }
T1=$(times "$P1-a" 0)
python3 "$CMP" "$P1-a" "$P1-b" "$T1" U > "$W/p1.cmp"
pab=$(worst "$W/p1.cmp")
python3 "$CMP" "$P1-a" "$P1-c" "$T1" U > "$W/p2.cmp"
pac=$(worst "$W/p2.cmp")
python3 -c "import sys; sys.exit(0 if float('$pab') == 0 else 1)" \
    && say "premise: OpenFOAM pinned to one second twice gives one U at $T1 (rel $pab)" PASS \
    || say "premise: OpenFOAM pinned to one second twice gives one U at $T1 (rel $pab)" FAIL
python3 -c "import sys; sys.exit(0 if float('$pac') > 1e-3 else 1)" \
    && say "premise: OpenFOAM pinned to the next second gives another U (rel $pac)" PASS \
    || say "premise: OpenFOAM pinned to the next second gives another U (rel $pac)" FAIL

cp -r "$P1" "$P1-ba"
cp -r "$P1" "$P1-bb"
( cd "$P1-ba" && env LD_PRELOAD="$PIN" BRAE_TIME_PIN="$SEED" "$BIN" -case . > log 2>&1 ) || { echo "FAIL: brae on $P1-ba"; exit 1; }
( cd "$P1-bb" && env LD_PRELOAD="$PIN" BRAE_TIME_PIN="$SEED" "$BIN" -case . > log 2>&1 ) || { echo "FAIL: brae on $P1-bb"; exit 1; }
# the inlet's own entry: drawn on the host, it repeats exactly (the cells carry the solver's run-to-run noise)
python3 "$CMP" "$P1-ba" "$P1-bb" "$T1" U > "$W/p3.cmp"
pbb=$(python3 - "$W/p3.cmp" <<'EOF'
import sys
rows = [l.split() for l in open(sys.argv[1]) if ' rel ' in l and l.split()[2] == 'inlet']
print('%.3e' % max(float(r[r.index('max|a-b|') + 1]) for r in rows) if rows else 'inf')
EOF
)
python3 -c "import sys; sys.exit(0 if float('$pbb') == 0 else 1)" \
    && say "premise: brae pinned to one second twice gives one inlet U at $T1 (max|a-b| $pbb)" PASS \
    || say "premise: brae pinned to one second twice gives one inlet U at $T1 (max|a-b| $pbb)" FAIL

# ---- D1: DFM, backward
C=$W/D1
stage "$C" DFM backward
tighten "$C" 4
cp -r "$C" "$C-of"
runof "$C-of"
T=$(times "$C-of" 0)
check "D1: DFM, backward, every entry of p,U,nut at $T" "$(arm D1 "$C-of" "$C" "$T")"
control "DFM_SEED_OFFSET: D1" "$(arm D1 "$C-of" "$C" "$T" BRAE_CONTROL_DFM_SEED_OFFSET=1)"
control "DFM_LUND_DIAGONAL: D1" "$(arm D1 "$C-of" "$C" "$T" BRAE_CONTROL_DFM_LUND_DIAGONAL=1)"
control "DFM_SHIFT_LEFT: D1" "$(arm D1 "$C-of" "$C" "$T" BRAE_CONTROL_DFM_SHIFT_LEFT=1)"
control "DFM_KERNEL_SWAPPED: D1" "$(arm D1 "$C-of" "$C" "$T" BRAE_CONTROL_DFM_KERNEL_SWAPPED=1)"

# ---- D2: FSM, backward
C2=$W/D2
stage "$C2" FSM backward
tighten "$C2" 4
cp -r "$C2" "$C2-of"
runof "$C2-of"
check "D2: FSM, backward, every entry of p,U,nut at $T" "$(arm D2 "$C2-of" "$C2" "$T")"
control "DFM_FSM_NO_CORRELATE: D2" "$(arm D2 "$C2-of" "$C2" "$T" BRAE_CONTROL_DFM_FSM_NO_CORRELATE=1)"

# ---- D3: DFM, Euler, a restart from OpenFOAM's write at step 2
C3b=$W/D3base
stage "$C3b" DFM Euler
tighten "$C3b" 2
runof "$C3b"
C3=$W/D3
mkdir -p "$C3"
cp -r "$C3b/constant" "$C3b/system" "$C3/"
T2=$(times "$C3b" 0 | cut -d, -f2)
cp -r "$C3b/$T2" "$C3/"
sed -i -E "s/^endTime .*/endTime         $(python3 -c "print('%.10g' % (2*float('$T2')))");/" "$C3/system/controlDict"
sed -i -E "s/^startFrom .*/startFrom       latestTime;/" "$C3/system/controlDict"
grep -q 'turbulentDigitalFilterInlet' "$C3/$T2/U" || { echo "FAIL: OpenFOAM's write at $T2 has no digital-filter inlet -- the premise moved"; exit 1; }
cp -r "$C3" "$C3-of"
runof "$C3-of"
T4=$(times "$C3-of" "$T2")
check "D3: DFM, Euler, restart from OpenFOAM's step-2 write, every entry of p,U,nut at $T4" "$(arm D3 "$C3-of" "$C3" "$T4")"
control "DFM_SEED_OFFSET: D3" "$(arm D3 "$C3-of" "$C3" "$T4" BRAE_CONTROL_DFM_SEED_OFFSET=1)"

# ---- D4: 200 steps, written every 100: the inlet's own entry only. The generator's draw depends on the patch, its
# statistics and deltaT, not on the flow, so it repeats OpenFOAM's to round-off long after the LES cells have parted; this
# is where the box's shift and refill, the eddies' recycling and their reseeding are exercised hundreds of times
CL=$W/D4
stage "$CL" DFM backward
tighten "$CL" 200
sed -i -E "s/^writeInterval .*/writeInterval   100;/" "$CL/system/controlDict"
cp -r "$CL" "$CL-of"
runof "$CL-of"
TL=$(times "$CL-of" 0)
inletworst()   # <comparison file>: the worst inlet U entry, relative to its own scale
{
    python3 - "$1" <<'EOF'
import sys
rows = [l.split() for l in open(sys.argv[1]) if ' rel ' in l and l.split()[1] == 'U' and l.split()[2] == 'inlet']
print('%.3e' % max(float(r[r.index('rel') + 1]) for r in rows) if len(rows) >= 2 else 'inf')
EOF
}
longarm()   # [env...]: the inlet's worst entry over the written times, or RUN: ...
{
    local d="$CL-br$(echo "$*" | md5sum | cut -c1-6)"
    rm -rf "$d"
    cp -r "$CL" "$d"
    ( cd "$d" && env "$@" LD_PRELOAD="$PIN" BRAE_TIME_PIN="$SEED" timeout 1800 "$BIN" -case . > log 2>&1 ) || { echo "RUN: $(grep -v NOTICE "$d/log" | tail -1)"; return; }
    python3 "$CMP" "$CL-of" "$d" "$TL" U > "$d.cmp"
    inletworst "$d.cmp"
}
# MEASURED (Arrhenius 6007147): 8.4e-16, so this arm's bound is 1e-14 -- the inlet is the generator's alone, both codes'
# arithmetic to round-off
LONGBOUND=1e-14
lw=$(longarm)
case "$lw" in
    RUN:*) say "D4: brae runs (${lw#RUN: })" FAIL;;
    *) if [ -n "$REPORT" ]; then say "D4: the inlet's U at $TL (200 steps), rel $lw (report only)" INFO;
       else python3 -c "import sys; sys.exit(0 if float('$lw') <= float('$LONGBOUND') else 1)" \
           && say "D4: the inlet's U at $TL (200 steps) within $LONGBOUND (worst $lw)" PASS \
           || say "D4: the inlet's U at $TL (200 steps) within $LONGBOUND (worst $lw)" FAIL; fi;;
esac
control "DFM_SHIFT_LEFT: D4" "$(longarm BRAE_CONTROL_DFM_SHIFT_LEFT=1)"

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
