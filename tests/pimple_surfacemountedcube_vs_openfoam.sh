#!/usr/bin/env bash
# pimpleFoam/LES/surfaceMountedCube against OpenFOAM v2412: the DFSEM inlet on a real LES case, instantaneously.
#
# WHAT IT HOLDS. The tutorial's full case -- a cube on a channel floor, SpalartAllmarasIDDES with IDDESDelta, DEShybrid on
# U, its inflow a turbulentDFSEMInlet whose U, R and L come from a boundaryFoam precursor channel, nuTilda mapped from the
# same -- run by both codes from the same precursor data. DFSEM's Random has a fixed seed, so every entry is compared.
#
# THE FIXTURE, and what it changes from the tutorial, each said here:
#   - the precursor (initChannel, boundaryFoam) is run by OpenFOAM once and its sampled inlet copied in as the tutorial's
#     Allrun copies it: an input, not something either code is judged on;
#   - the full case's blocks coarsened four times in each direction (nx 40 40 80 -> 10 10 20, ny 30 -> 8, nz 40 -> 10:
#     about 20,000 cells for 1.2 M);
#   - its PIMPLE dictionary misspells `nCOrrectors 1;`, which OpenFOAM ignores (it runs its default, 1 corrector) and brae
#     refuses as an entry it does not read: the staged case says `nCorrectors 1;`, what OpenFOAM runs;
#   - three steps at the tutorial's deltaT, every solve tight, the function objects removed.
# THE ARM: every entry of p, U, nut and nuTilda at each step, on the larger of its own and its field's internal scale. The
# case's gradSchemes say `default leastSquares`, so every gradient the step takes -- grad(p), grad(U) through SA-IDDES,
# DEShybrid's linearUpwind grad(U) and its sigma, grad(nuTilda) -- is the least-squares fit (leastSquaresGrad.C).
# THE OPEN GAP, and why the arm is judged against a second one. With gradSchemes `default Gauss linear` in BOTH codes (arm
# G1, one switch) the case is still 2.1e-04 (nut, step 1) from OpenFOAM: a gap of the SA-IDDES / DEShybrid / IDDESDelta path
# on this case, present without leastSquares and not localised yet (Arrhenius 6020033). A bound at round-off cannot hold
# while it is open, and a bound at 1e-4 would hide it. So M1 is held to G1: the least-squares fit may add nothing beyond the
# Gauss path's own distance, M1 <= RATIO x G1. MEASURED (6020033): M1 1.19e-04, G1 2.11e-04, a ratio of 0.56.
# CONTROLS, each must exceed RATIO x G1: BRAE_CONTROL_DFSEM_EPSILON_LAST_FIRST (3.4e-01), BRAE_CONTROL_DFSEM_NO_FCORR
# (4.8e-03), and BRAE_CONTROL_LSQ_AS_GAUSS (3.6e-01: every leastSquares gradient taken as Gauss, the driver before the fit).
# BRAE_SMC_REPORT=1 reports the numbers without judging them.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
RATIO=1.5
REPORT=${BRAE_SMC_REPORT:-}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TROOT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
SMC="$TROOT/incompressible/pimpleFoam/LES/surfaceMountedCube"
[ -d "$SMC/fullCase/system" ] || { echo "SKIP: no surfaceMountedCube tutorial at $SMC"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_SMC_KEEP:-$(mktemp -d)}
[ -n "${BRAE_SMC_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

# ---- the precursor, by OpenFOAM, once
PC=$W/initChannel
cp -r "$SMC/initChannel" "$PC"
( cd "$PC" && cp -r 0.orig 0 && blockMesh > log.blockMesh 2>&1 && nice -n 10 boundaryFoam > log.boundaryFoam 2>&1 ) \
    || { echo "FAIL: OpenFOAM's precursor channel"; tail -5 "$PC/log.boundaryFoam"; exit 1; }
SD="$PC/postProcessing/surfaces/inlet"
ST=$(ls "$SD" | grep -E '^[0-9.e+-]+$' | sort -g | tail -1)
[ -n "$ST" ] && [ -f "$SD/$ST/turbulenceProperties:R" ] || { echo "FAIL: the precursor sampled no inlet data -- the premise moved"; exit 1; }

# the full case, coarsened, with the precursor's inlet data
stage()
{
    local c=$1
    mkdir -p "$c"
    cp -r "$SMC/fullCase/constant" "$SMC/fullCase/system" "$c/"
    cp -r "$SMC/fullCase/0.orig" "$c/0"
    mkdir -p "$c/constant/boundaryData/inlet/0"
    cp "$SD/points" "$c/constant/boundaryData/inlet/"
    cp "$SD/$ST/turbulenceProperties:R" "$c/constant/boundaryData/inlet/0/R"
    cp "$SD/$ST/turbulenceProperties:L" "$c/constant/boundaryData/inlet/0/L"
    cp "$SD/$ST/turbulenceProperties:nuTilda" "$c/constant/boundaryData/inlet/0/nuTilda"
    cp "$SD/$ST/U" "$c/constant/boundaryData/inlet/0/U"
    python3 - "$c" <<'EOF'
import re, sys
c = sys.argv[1]
b = c + '/system/blockMeshDict'
s = open(b).read()
for key, old, new in (('nx1', '40', '10'), ('nx2', '40', '10'), ('nx3', '80', '20'), ('ny1', '30', '8'), ('nz2', '40', '10')):
    s, k = re.subn(r'(?m)^(%s\s+)%s;' % (key, old), r'\g<1>%s;' % new, s)
    assert k == 1, key + ' moved'
open(b, 'w').write(s)
f = c + '/system/fvSolution'
s = open(f).read()
s, k = re.subn(r'(?m)^(\s*)nCOrrectors(\s+)1;', r'\1nCorrectors\g<2>1;', s)
assert k == 1, 'the tutorial no longer misspells nCorrectors'
open(f, 'w').write(s)
u = open(c + '/0/U').read()
assert re.search(r'type\s+turbulentDFSEMInlet;', u), 'surfaceMountedCube has no DFSEM inlet'
EOF
    ( cd "$c" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: meshing the coarsened full case"; tail -3 "$c/log.blockMesh"; exit 1; }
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

check()   # <label> <worst> <G1's worst>
{
    case "$2" in RUN:*) say "$1: brae runs (${2#RUN: })" FAIL; return;; esac
    case "$3" in RUN:*) say "G1: brae runs (${3#RUN: })" FAIL; return;; esac
    if [ -n "$REPORT" ]; then
        say "$1, rel $2 (G1 $3; report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$2') <= float('$RATIO') * float('$3') else 1)" \
            && say "$1 within ${RATIO}x G1 (rel $2, G1 $3)" PASS || say "$1 within ${RATIO}x G1 (rel $2, G1 $3)" FAIL
    fi
}

control()   # <label> <worst> <G1's worst>
{
    case "$2" in RUN:*) say "control $1: brae ran (${2#RUN: })" FAIL; return;; esac
    if [ -n "$REPORT" ]; then
        say "control $1: rel $2 (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$2') > float('$RATIO') * float('$3') else 1)" \
            && say "control $1 goes red (rel $2 > ${RATIO}x G1 $3)" PASS || say "control $1 goes red (rel $2, G1 $3)" FAIL
    fi
}

runof()   # <case>
{
    ( cd "$1" && nice -n 10 pimpleFoam > log 2>&1 ) \
        || { echo "FAIL: OpenFOAM on $1"; tail -5 "$1/log"; exit 1; }
}

# ---- M1: three steps
C=$W/M1
stage "$C"
tighten "$C" 3
cp -r "$C" "$C-of"
runof "$C-of"
T=$(times "$C-of" 0)
echo "  cells: $(grep -m1 'nCells' "$C/log.blockMesh" | tr -s ' ')"
judge4()   # <oracle> <brae dir> <times>
{
    python3 "$CMP" "$1" "$2" "$3" p U nut nuTilda > "$2.cmp"
    worst "$2.cmp"
}
arm4()   # [env...]
{
    local d="$C-br$(echo "$*" | md5sum | cut -c1-6)"
    rm -rf "$d"
    cp -r "$C" "$d"
    ( cd "$d" && env "$@" timeout 1800 "$BIN" -case . > log 2>&1 )
    local rc=$?
    if [ $rc = 0 ]; then
        judge4 "$C-of" "$d" "$T"
    elif [ $rc = 124 ]; then
        echo "RUN: did not end in 30 minutes"
    else
        echo "RUN: $(grep -v NOTICE "$d/log" | tail -1)"
    fi
}
# ---- G1: the same staging on gradSchemes `default Gauss linear`, both codes: the Gauss path's own distance
G=$W/G1
cp -r "$C" "$G"
python3 - "$G/system/fvSchemes" <<'EOF'
import re, sys
p = sys.argv[1]
s = open(p).read()
s2, n = re.subn(r'gradSchemes\s*\{[^}]*\}', 'gradSchemes\n{\n    default         Gauss linear;\n}', s)
assert n == 1 and 'leastSquares' in s
open(p, 'w').write(s2)
EOF
cp -r "$G" "$G-of"
runof "$G-of"
rm -rf "$G-br"
cp -r "$G" "$G-br"
if ( cd "$G-br" && timeout 1800 "$BIN" -case . > log 2>&1 ); then
    g1=$(judge4 "$G-of" "$G-br" "$T")
else
    g1="RUN: $(grep -v NOTICE "$G-br/log" | tail -1)"
fi
say "G1: the Gauss path's own distance from OpenFOAM, rel $g1 (the open gap)" INFO
check "M1: surfaceMountedCube, every entry of p,U,nut,nuTilda at $T" "$(arm4)" "$g1"
control "DFSEM_EPSILON_LAST_FIRST: M1" "$(arm4 BRAE_CONTROL_DFSEM_EPSILON_LAST_FIRST=1)" "$g1"
control "DFSEM_NO_FCORR: M1" "$(arm4 BRAE_CONTROL_DFSEM_NO_FCORR=1)" "$g1"
control "LSQ_AS_GAUSS: M1" "$(arm4 BRAE_CONTROL_LSQ_AS_GAUSS=1)" "$g1"

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
