#!/usr/bin/env bash
# The divergence-free synthetic-eddy inlet (turbulentDFSEMInlet) on U, against OpenFOAM v2412, instantaneously.
#
# WHAT IT HOLDS. turbulentDFSEMInletFvPatchVectorField seeds eddies in a box on the patch from a Random with its default
# seed (123456, .C:680), each eddy oriented by the eigenvectors of R and shaped by a shuffled list of length-scale ratios
# (eddy.C); at each time index it convects them at the bulk velocity, reseeds those that leave the box, sums their
# fluctuations at the face centres, adds the mean and corrects the flow rate (updateCoeffs). The seed is fixed, so the two
# codes draw the same eddies and the inlet is compared instantaneously, entry by entry. brae refused the type by name, so
# pimpleFoam/LES/planeChannel's DFSEM set-up and surfaceMountedCube could not run.
#
# THE FIXTURE: planeChannel's common setup and its DFSEM inlet entry as shipped (delta 1, d 1, nCellPerEddy 1, scale 1; U, R
# and L mappedFile from its boundaryData, nearest), its advective outlet, on the coarsened mesh of
# pimple_advective_vs_openfoam.sh (40 x 2*12 x 10 cells), pimpleFoam with a PIMPLE dictionary for the tutorial's PISO one.
# Every solve tight, deltaT the tutorial's.
# THE ARMS, each every entry of p, U and nut on the larger of its own and its field's internal scale, rel <= BOUND:
#   S1  backward, 4 steps from the start
#   S2  Euler, a restart from OpenFOAM's own write at step 2, to step 4, against OpenFOAM restarted from it: both seed the
#       eddies afresh at the restart (they are not written), from the same default seed
#   S3  backward, 200 steps written every 100: the inlet's own U entry only (the eddies do not read the flow, so it holds where
#       the LES cells have parted; the eddies are recycled hundreds of times); control BRAE_CONTROL_DFSEM_NO_RECYCLE
# PREMISES: OpenFOAM twice gives one inlet; brae twice, one.
# CONTROLS, each must exceed the bound: BRAE_CONTROL_DFSEM_EPSILON_LAST_FIRST (the three sign draws of an eddy taken z
# first, where OpenFOAM as built takes them x first), _NO_SHUFFLE (Gamma2 not shuffled), _NO_FCORR (no flow-rate
# correction), _NO_RECYCLE (an eddy leaving the box not reseeded) on S1. Each run is limited to 15 minutes: a run that does
# not end is reported as one.
# MEASURED (Arrhenius 6006371, develop 0aea8a42 + the advective outlet + the digital filter + this change): S1 5.0e-11, S2
# 3.8e-11, so BOUND is 5e-10; the controls EPSILON_LAST_FIRST 5.2e-01, NO_FCORR 2.9e+01, NO_RECYCLE 9.4e-01. On the coarse
# fixture the patch seeds 5 eddies, in both codes. BRAE_DFSEM_REPORT=1 reports the numbers without judging them.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=5e-10
REPORT=${BRAE_DFSEM_REPORT:-}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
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
W=${BRAE_DFSEM_KEEP:-$(mktemp -d)}
[ -n "${BRAE_DFSEM_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

# the fixture: planeChannel's common case coarsened, run by pimpleFoam, its inlet the <setup>'s (DFSEM) as shipped, its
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
assert re.search(r'type\s+turbulentDFSEMInlet;', s), 'the setup has no DFSEM inlet'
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
    ( cd "$d" && env "$@" timeout 900 "$BIN" -case . > log 2>&1 )
    local rc=$?
    if [ $rc = 0 ]; then
        judge "$of" "$d" "$t"
    elif [ $rc = 124 ]; then
        echo "RUN: did not end in 15 minutes"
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

runof()   # <case>
{
    ( cd "$1" && nice -n 10 pimpleFoam > log 2>&1 ) \
        || { echo "FAIL: OpenFOAM on $1"; tail -5 "$1/log"; exit 1; }
}

# ---- premises: the fixed seed repeats in each code
P1=$W/P1
stage "$P1" DFSEM backward
tighten "$P1" 1
cp -r "$P1" "$P1-a"
cp -r "$P1" "$P1-b"
runof "$P1-a"
runof "$P1-b"
T1=$(times "$P1-a" 0)
python3 "$CMP" "$P1-a" "$P1-b" "$T1" U > "$W/p1.cmp"
pab=$(worst "$W/p1.cmp")
python3 -c "import sys; sys.exit(0 if float('$pab') == 0 else 1)" \
    && say "premise: OpenFOAM twice gives one U at $T1 (rel $pab)" PASS \
    || say "premise: OpenFOAM twice gives one U at $T1 (rel $pab)" FAIL
cp -r "$P1" "$P1-ba"
cp -r "$P1" "$P1-bb"
( cd "$P1-ba" && "$BIN" -case . > log 2>&1 ) || { echo "FAIL: brae on $P1-ba: $(tail -1 "$P1-ba/log")"; exit 1; }
( cd "$P1-bb" && "$BIN" -case . > log 2>&1 ) || { echo "FAIL: brae on $P1-bb"; exit 1; }
python3 "$CMP" "$P1-ba" "$P1-bb" "$T1" U > "$W/p3.cmp"
pbb=$(python3 - "$W/p3.cmp" <<'EOF'
import sys
rows = [l.split() for l in open(sys.argv[1]) if ' rel ' in l and l.split()[2] == 'inlet']
print('%.3e' % max(float(r[r.index('max|a-b|') + 1]) for r in rows) if rows else 'inf')
EOF
)
python3 -c "import sys; sys.exit(0 if float('$pbb') == 0 else 1)" \
    && say "premise: brae twice gives one inlet U at $T1 (max|a-b| $pbb)" PASS \
    || say "premise: brae twice gives one inlet U at $T1 (max|a-b| $pbb)" FAIL

# ---- S1: backward
C=$W/S1
stage "$C" DFSEM backward
tighten "$C" 4
cp -r "$C" "$C-of"
runof "$C-of"
T=$(times "$C-of" 0)
check "S1: DFSEM, backward, every entry of p,U,nut at $T" "$(arm S1 "$C-of" "$C" "$T")"
control "DFSEM_EPSILON_LAST_FIRST: S1" "$(arm S1 "$C-of" "$C" "$T" BRAE_CONTROL_DFSEM_EPSILON_LAST_FIRST=1)"
control "DFSEM_NO_SHUFFLE: S1" "$(arm S1 "$C-of" "$C" "$T" BRAE_CONTROL_DFSEM_NO_SHUFFLE=1)"
control "DFSEM_NO_FCORR: S1" "$(arm S1 "$C-of" "$C" "$T" BRAE_CONTROL_DFSEM_NO_FCORR=1)"
control "DFSEM_NO_RECYCLE: S1" "$(arm S1 "$C-of" "$C" "$T" BRAE_CONTROL_DFSEM_NO_RECYCLE=1)"

# ---- S2: Euler, a restart from OpenFOAM's write at step 2
C3b=$W/S2base
stage "$C3b" DFSEM Euler
tighten "$C3b" 2
runof "$C3b"
C3=$W/S2
mkdir -p "$C3"
cp -r "$C3b/constant" "$C3b/system" "$C3/"
T2=$(times "$C3b" 0 | cut -d, -f2)
cp -r "$C3b/$T2" "$C3/"
sed -i -E "s/^endTime .*/endTime         $(python3 -c "print('%.10g' % (2*float('$T2')))");/" "$C3/system/controlDict"
sed -i -E "s/^startFrom .*/startFrom       latestTime;/" "$C3/system/controlDict"
grep -q 'turbulentDFSEMInlet' "$C3/$T2/U" || { echo "FAIL: OpenFOAM's write at $T2 has no DFSEM inlet -- the premise moved"; exit 1; }
cp -r "$C3" "$C3-of"
runof "$C3-of"
T4=$(times "$C3-of" "$T2")
check "S2: DFSEM, Euler, restart from OpenFOAM's step-2 write, every entry of p,U,nut at $T4" "$(arm S2 "$C3-of" "$C3" "$T4")"

# ---- S3: 200 steps, written every 100: the inlet's own entry only. The generator's draw depends on the patch, its
# statistics and deltaT, not on the flow, so it repeats OpenFOAM's to round-off long after the LES cells have parted; this
# is where the box's shift and refill, the eddies' recycling and their reseeding are exercised hundreds of times
CL=$W/S3
stage "$CL" DFSEM backward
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
    ( cd "$d" && env "$@" timeout 1800 "$BIN" -case . > log 2>&1 ) || { echo "RUN: $(grep -v NOTICE "$d/log" | tail -1)"; return; }
    python3 "$CMP" "$CL-of" "$d" "$TL" U > "$d.cmp"
    inletworst "$d.cmp"
}
# MEASURED (Arrhenius 6007147): 1.5e-16, so this arm's bound is 1e-14 -- the inlet is the generator's alone, both codes'
# arithmetic to round-off
LONGBOUND=1e-14
lw=$(longarm)
case "$lw" in
    RUN:*) say "S3: brae runs (${lw#RUN: })" FAIL;;
    *) if [ -n "$REPORT" ]; then say "S3: the inlet's U at $TL (200 steps), rel $lw (report only)" INFO;
       else python3 -c "import sys; sys.exit(0 if float('$lw') <= float('$LONGBOUND') else 1)" \
           && say "S3: the inlet's U at $TL (200 steps) within $LONGBOUND (worst $lw)" PASS \
           || say "S3: the inlet's U at $TL (200 steps) within $LONGBOUND (worst $lw)" FAIL; fi;;
esac
control "DFSEM_NO_RECYCLE: S3" "$(longarm BRAE_CONTROL_DFSEM_NO_RECYCLE=1)"

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
