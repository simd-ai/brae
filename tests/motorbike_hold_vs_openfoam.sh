#!/usr/bin/env bash
# The coarse motorBike tutorial (353,730 cells from its own snappyHexMesh, kOmegaSST, the case's own loose solves) against
# SERIAL OpenFOAM, as a HOLD: brae restarted from OpenFOAM's own state at iteration 500 must stay within OpenFOAM's own
# solver multiplicity over the next 100 iterations. Registered as tutorial_motorbike.
#
# WHY A HOLD. The coarse motorBike is not steady at the tutorial's 500 iterations: OpenFOAM's own 500 differs from its 400
# by U 6.3e-02, p 6.5e-02, k 1.6e-01 (L2, relative) at a p residual of 1.2e-03, and the 100 iterations after it move U by
# 6.2e-02 again. A cold start compared at a fixed iteration reads the phase of that motion, and the case's own choice of
# pressure solver alone moves it as far: OpenFOAM with p by PCG+DIC instead of GAMG (the same tolerance 1e-7, relTol
# 0.01, the same start) reads U 9.1e-02, p 1.2e-01, k 1.7e-01 at 500. brae's cold start reads U 9.7e-02, p 1.3e-01,
# k 1.8e-01 there (1.05x to 1.12x of that), and its control cannot be told apart at that level -- so the cold start is
# REPORTED here (fields, and Cd and Cl over the last 100 iterations), not bounded. The earlier gate compared it against
# a parallel, potentialFoam-started OpenFOAM and was labelled known-red; it ran nowhere.
#
# THE BOUND, per field (U, p, k, omega, nut; L2 relative to OpenFOAM's field): 1.5x OpenFOAM's own multiplicity over the
# hold, measured in this run as the distance between OpenFOAM's GAMG hold and the same hold with p by PCG+DIC. MEASURED
# on a GH200 (2026-12-18, OpenFOAM v2412, brae with OpenFOAM's sweep order as every test runs it): the multiplicity is
# U 3.1e-03, p 1.8e-03, k 4.6e-03, omega 5.3e-03, nut 5.7e-04; brae's hold against OpenFOAM's GAMG hold reads U 2.4e-03,
# p 1.5e-03, k 4.2e-03, omega 4.0e-03, nut 4.6e-04, 0.76x to 0.92x of it. The 1.5x is brae's own round-off response on
# top of that: brae's hold from a start with ONE Ux moved by one ulp departs by 0.17x to 0.4x of the multiplicity
# (U 1.2e-03, k 7.9e-04), so 0.92x alone would leave a compiler's rounding no room. Cd and Cl over the hold: brae
# 0.419098 and 0.068138, OpenFOAM 0.419100 and 0.068140 (GAMG), 0.419156 and 0.068128 (PCG). The user's decision of
# 2026-12-18.
#
# NOT GATED HERE: brae's DEFAULT colour-order sweeps on U and the turbulence fields (the colour rule; this test runs
# OpenFOAM's order, BRAE_SIMPLE_CASE_SOLVER=1). On this hold the colour order reads 1.34x to 2.56x of OpenFOAM's
# multiplicity (U 4.2e-03, nut 1.5e-03): the rule's argument is the steady fixed point, which the sweep order does not
# move, and an unconverged state is not one.
#
# PREMISES, asserted: OpenFOAM's two holds differ in every field (a zero multiplicity would be a zero bound), and the
# hold moves the flow by more than ten times that multiplicity (a comparison of the starting state would pass any code).
# MEASURED: it moves 13x (omega, 7.0e-02) to 36x (k, 1.7e-01) the multiplicity.
# CONTROL, asserted red on EVERY field: BRAE_CONTROL_LAP_CORR_DEFAULT_GRAD=1, the old gradient in the non-orthogonal
# momentum correction (motorbike_tight's control). MEASURED: 4.9x (omega) to 10.0x (nut) the multiplicity, Cl -2.2 %.
#
# The mesh is an input, made once by the tutorial's own Allrun (its decomposed snappyHexMesh, reconstructed) to
# endTime 1, as tests/motorbike_tight_vs_openfoam.sh makes it; only constant/ and 0.orig are taken from it. Every
# OpenFOAM run compared is serial. The mesh and the three OpenFOAM runs go through tests/of_oracle_cache.sh, keyed on
# every staged byte and on the mesh's own bytes (each case links constant/, which the key's walk does not follow):
# measured on a GH200, the mesh is 51 s, OpenFOAM's 500 iterations 304 s and its holds 62 to 78 s, against 19 s for
# brae's hold.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BRAE="${BRAE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
[ -x "$BRAE" ] || { echo "SKIP: no brae at $BRAE"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: real OpenFOAM not available"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT
fail=0
say() { printf '  %-90s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

source "$ROOT/tests/of_oracle_cache.sh"
# which OpenFOAM runs the oracle: the cache key's own probe names interFoam
OFID=$( ( set +u; source "$OFBASHRC" > /dev/null 2>&1; stat -L -c '%s %Y %n' "$(command -v simpleFoam)" ) 2> /dev/null )
[ -n "$OFID" ] || { echo "SKIP: no simpleFoam in OpenFOAM's environment"; exit 77; }
( set +u; source "$OFBASHRC" > /dev/null 2>&1
  cp -r "$FOAM_TUTORIALS/incompressible/simpleFoam/motorBike" "$W/mesh" ) < /dev/null || { echo "FAIL: no tutorial"; exit 1; }
sed -i -E 's/^endTime .*/endTime 1;/; s/^writeInterval .*/writeInterval 1;/' "$W/mesh/system/controlDict"
# the tutorial's own meshing; what the gate does not read (the processor directories, time 1) is not kept
meshMotorBike()
{
    ( set +u; source "$OFBASHRC" > /dev/null 2>&1
      cd "$W/mesh" && timeout 2400 ./Allrun > allrun.log 2>&1 ) < /dev/null
    [ -f "$W/mesh/constant/polyMesh/owner" ] && [ -f "$W/mesh/log.reconstructParMesh" ] || return 1
    rm -rf "$W/mesh"/processor* "$W/mesh/1"
}
oracleMesh "$W/mesh" motorbike-hold meshMotorBike "$OFID" \
    || { echo "FAIL: the mesh was not made"; tail -n 3 "$W/mesh/allrun.log"; exit 1; }
MESHSUM=$(cd "$W/mesh/constant" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -c1-40)

# stage <dir> <shipped|pcg>: the case as shipped from 0.orig (no potentialFoam), 500 iterations written at 500 only,
# ascii at 17 digits, the tutorial's own forceCoeffs; `pcg` puts p on PCG+DIC under the GAMG entry's stopping rule
stage()
{
    local c=$1 var=$2
    mkdir "$c"
    cp -r "$W/mesh/system" "$c/"
    ln -s "$W/mesh/constant" "$c/constant"
    cp -r "$W/mesh/0.orig" "$c/0"
    python3 - "$c" "$var" <<'PYEOF' || { echo "FAIL: staging $c"; exit 1; }
import re, sys
c, var = sys.argv[1], sys.argv[2]
p = c + '/system/controlDict'
s = open(p).read()
s, n = re.subn(r'functions\s*\{.*?\n\}', 'functions\n{\n    #include "forceCoeffs"\n}', s, flags=re.S)
assert n == 1, 'functions'
for k, v in (('endTime', '500'), ('writeInterval', '500'), ('writeFormat', 'ascii'), ('writePrecision', '17')):
    s, n = re.subn(r'(?m)^%s\s+[^;]*;' % k, '%s %s;' % (k, v), s)
    assert n == 1, k
open(p, 'w').write(s)
if var == 'pcg':
    p = c + '/system/fvSolution'
    s = open(p).read()
    m = re.search(r'\n    p\n    \{([^}]*)\}', s)
    assert m and 'GAMG' in m.group(1), 'the p entry is not the tutorial GAMG one'
    tol = re.search(r'tolerance\s+([^;]+);', m.group(1)).group(1)
    rel = re.search(r'relTol\s+([^;]+);', m.group(1)).group(1)
    s = s[:m.start()] + ('\n    p\n    {\n        solver          PCG;\n        preconditioner  DIC;\n'
                         '        tolerance       %s;\n        relTol          %s;\n    }' % (tol, rel)) + s[m.end():]
    open(p, 'w').write(s)
PYEOF
}
# hold <dir> <staged case whose system/ it takes>: OpenFOAM's GAMG state at 500, run to 600
hold()
{
    local c=$1 from=$2
    mkdir "$c"
    cp -r "$from/system" "$c/"
    ln -s "$W/mesh/constant" "$c/constant"
    cp -r "$W/ofG/500" "$c/"
    sed -i -E 's/^startFrom .*/startFrom latestTime;/; s/^endTime .*/endTime 600;/; s/^writeInterval .*/writeInterval 100;/' \
        "$c/system/controlDict"
}
# ofrun <case> <end time>: serial simpleFoam, or its verified copy from the oracle cache. A restored case's constant/
# link names the directory it was stored from, so it is made again.
ofrun()
{
    local c=$1 end=$2 key
    key=$(oracleKey "$c" motorbike-hold "$MESHSUM" "$OFID")
    if oracleRestore "$c" "$key" "$end/U"
    then
        rm -f "$c/constant"
        ln -s "$W/mesh/constant" "$c/constant"
        echo "  OpenFOAM's run reused from the oracle cache   [$(basename "$c")]"
        return 0
    fi
    ( set +u; source "$OFBASHRC" > /dev/null 2>&1; cd "$c" && timeout 3000 simpleFoam > run.log 2>&1 < /dev/null ) \
        || { echo "FAIL: OpenFOAM did not finish in $(basename "$c")"; tail -n 3 "$c/run.log"; return 1; }
    [ -f "$c/$end/U" ] || { echo "FAIL: OpenFOAM wrote no $end/U in $(basename "$c")"; return 1; }
    oracleStore "$c" "$key"
}
# brae with no BRAE_* variable of the caller's but BRAE_SIMPLE_CASE_SOLVER=1 (OpenFOAM's sweep order, as every test
# runs it) and the ones named; the AMG-PCG pressure solve is brae's default. The dictionaries #includeEtc, so brae
# needs OpenFOAM's environment.
br()
{
    local c=$1
    shift
    ( set +u; source "$OFBASHRC" > /dev/null 2>&1; set -u
      for v in $(compgen -e | grep '^BRAE_'); do unset "$v"; done
      cd "$c" && env BRAE_SIMPLE_CASE_SOLVER=1 "$@" "$BRAE" . > run.log 2>&1 < /dev/null )
    local rc=$?
    [ "$rc" = 0 ] && return 0
    echo "FAIL: brae exit $rc in $(basename "$c"): $(grep -a -m1 -E 'brae ERROR|error' "$c/run.log" | cut -c1-160)"
    return 1
}

stage "$W/ofG" shipped
ofrun "$W/ofG" 500 || exit 1
stage "$W/ofP" pcg
hold "$W/ofGh" "$W/ofG"
hold "$W/ofPh" "$W/ofP"
hold "$W/brH" "$W/ofG"
hold "$W/brHc" "$W/ofG"
stage "$W/br" shipped
ofrun "$W/ofGh" 600 &
P1=$!
ofrun "$W/ofPh" 600 &
P2=$!
br "$W/brH" || fail=1
br "$W/brHc" BRAE_CONTROL_LAP_CORR_DEFAULT_GRAD=1 || fail=1
br "$W/br" || fail=1
wait $P1 || fail=1
wait $P2 || fail=1
[ "$fail" = 0 ] || { echo "== FAILED =="; exit 1; }

python3 - "$W" <<'PYEOF' || fail=1
import glob, os, re, sys
import numpy as np
W = sys.argv[1]
FIELDS = ('U', 'p', 'k', 'omega', 'nut')
FACTOR = 1.5
def rd(fn):
    s = open(fn, errors='replace').read()
    m = re.search(r'internalField\s+nonuniform\s+List<(scalar|vector)>\s*\n?(\d+)\s*\n?\(', s)
    n, nc = int(m.group(2)), 3 if m.group(1) == 'vector' else 1
    b = s[m.end():]
    b = b[:b.index('\n)')]
    return np.array(b.replace('(', ' ').replace(')', ' ').split(), dtype=float).reshape(n, nc)
def rel(a, b, f):
    x, y = rd('%s/%s/%s' % (W, b, f)), rd('%s/%s/%s' % (W, a, f))
    return float(np.linalg.norm(y - x) / np.linalg.norm(x))
def coeffs(case):
    files = sorted(glob.glob('%s/%s/postProcessing/forceCoeffs1/*/coefficient.dat' % (W, case)))
    rows, cols = [], None
    for fn in files:
        for line in open(fn):
            if line.startswith('#'):
                if 'Time' in line:
                    cols = line[1:].split()
                continue
            if line.strip():
                rows.append([float(x) for x in line.split()])
    if not rows or not cols:
        return None
    a = np.array(rows)
    return a[-100:, cols.index('Cd')].mean(), a[-100:, cols.index('Cl')].mean()
ok = True
def say(what, good):
    global ok
    print('  %-90s %s' % (what, 'ok' if good else 'FAIL'))
    ok &= good
mult = {f: rel('ofPh/600', 'ofGh/600', f) for f in FIELDS}
moved = {f: rel('ofGh/600', 'ofG/500', f) for f in FIELDS}
hold = {f: rel('brH/600', 'ofGh/600', f) for f in FIELDS}
ctl = {f: rel('brHc/600', 'ofGh/600', f) for f in FIELDS}
fmt = lambda d: ' '.join('%s %.3e' % (f, d[f]) for f in FIELDS)
print('     OpenFOAM own multiplicity (PCG hold vs GAMG hold): ' + fmt(mult))
print('     the hold moved OpenFOAM by (600 vs 500):             ' + fmt(moved))
say('PREMISE: OpenFOAM\'s two pressure solvers differ in every field over the hold', all(mult[f] > 0 for f in FIELDS))
say('PREMISE: the hold moves the flow by more than 10x that multiplicity',
    all(moved[f] > 10 * mult[f] for f in FIELDS))
for f in FIELDS:
    say('%-5s brae hold %.3e = %.2fx OpenFOAM\'s multiplicity (bound %.1fx)' % (f, hold[f], hold[f] / mult[f], FACTOR),
        hold[f] <= FACTOR * mult[f])
for f in FIELDS:
    say('%-5s CONTROL %.3e = %.2fx OpenFOAM\'s multiplicity (must exceed %.1fx)' % (f, ctl[f], ctl[f] / mult[f], FACTOR),
        ctl[f] > FACTOR * mult[f])
for case in ('ofGh', 'ofPh', 'brH', 'brHc'):
    c = coeffs(case)
    print('     Cd, Cl over the hold\'s 100 iterations, %-5s %s' % (case, 'none' if c is None else '%.6f %.6f' % c))
cold = {f: rel('br/500', 'ofG/500', f) for f in FIELDS}
print('hist cold start at 500, brae vs OpenFOAM GAMG (reported, not bounded): ' + fmt(cold))
for case in ('ofG', 'br'):
    c = coeffs(case)
    print('hist Cd, Cl over iterations 401-500, %-3s %s' % (case, 'none' if c is None else '%.6f %.6f' % c))
sys.exit(0 if ok else 1)
PYEOF
[ "$fail" = 0 ] && echo "== PASSED ==" || echo "== FAILED =="
exit "$fail"
