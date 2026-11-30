#!/usr/bin/env bash
# fixedFluxPressure on pimpleFoam's device driver, against OpenFOAM v2412.
#
# WHAT IT HOLDS. pEqn.H calls constrainPressure(p, U, phiHbyA, rAtU(), MRF) after adjustPhi and the SIMPLEC flux, and each
# fixedFluxPressure face takes the gradient (phiHbyA_b - (Sf_b & U_b))/(magSf_b * rAtU_b) (constrainPressure.C:60-77). The
# driver refused the patch, because it never ran constrainPressure. Where U fixes the value the two fluxes are the same number
# (constrainHbyA puts U_b in HbyA_b and ddtCorr is zero there), so on a no-slip wall the gradient is zero, the same as
# zeroGradient. A slip or symmetry U gives zero as well (slip is not assignable; symmetry's HbyA carries the projection). Only a
# U condition that lets HbyA through -- zeroGradient, an inletOutlet's outflow -- makes it move: there HbyA_b = rAU_P*H_P and
# U_b = U_P.
#
# THE ARMS. pimpleFoam/RAS/pitzDaily (kEpsilon), fixed deltaT 1e-5 for 3 steps, every solve tight:
#   F1  p fixedFluxPressure on the outlet, where U is zeroGradient; p fixedValue 0 at the inlet takes the reference
#   F2  p fixedFluxPressure on both walls (noSlip U): the gradient is zero, as zeroGradient
# and pimpleFoam/RAS/rotatingFanInRoom (kOmegaSST), meshed as its Allrun.pre does (serially), the fan's solidBody rotation and
# AMI as shipped, fixedFluxPressure on every wall, fixed deltaT 2e-4 for 3 steps, every solve tight, its `relVelocity` function
# object removed from both codes (it writes a field neither code compares):
#   R1  the tutorial
#
# CHECKS, each entry of p, U, k, epsilon (R1: omega) and nut at each step on its own scale (nut's patch entries on nut's internal one):
# rel <= BOUND. CONTROL, which must exceed it: BRAE_CONTROL_FIXED_FLUX_PRESSURE_FROZEN=1 on F1 (the file's gradient, never
# updated). MEASURED: see the first run's log; the bound is set from it.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_FFP_BOUND:-1e-8}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TROOT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
PITZ="$TROOT/incompressible/pimpleFoam/RAS/pitzDaily"
FAN="$TROOT/incompressible/pimpleFoam/RAS/rotatingFanInRoom"
[ -d "$PITZ/system" ] || { echo "SKIP: no pimpleFoam/RAS/pitzDaily tutorial at $PITZ"; exit 77; }
[ -d "$FAN/system" ] || { echo "SKIP: no pimpleFoam/RAS/rotatingFanInRoom tutorial at $FAN"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_FFP_KEEP:-$(mktemp -d)}
[ -n "${BRAE_FFP_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-96s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
CB=$BOUND
[ "$CB" = report ] && CB=1e-8
over() { python3 -c "import sys; sys.exit(0 if '$1' and float('$1') > float('$CB') else 1)"; }

# controlDict: fixed deltaT, three steps written at full precision, no function objects; fvSolution: every solve tight
tighten()   # <case> <deltaT>
{
    python3 - "$1" "$2" <<'EOF'
import re, sys
c, dt = sys.argv[1:3]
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
end = '%.10g' % (3 * float(dt))
for key, v in (('startFrom', 'startTime'), ('startTime', '0'), ('endTime', end), ('deltaT', dt), ('writeControl', 'timeStep'),
               ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17'), ('adjustTimeStep', 'no')):
    s, n = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', s)
    assert n == 1, key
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
# one patch's block in a field file, replaced by <body>
setpatch()   # <file> <patch> <body>
{
    python3 - "$1" "$2" "$3" <<'EOF'
import re, sys
p, name, body = sys.argv[1:4]
s = open(p).read()
m = re.search(r'\n(\s*)%s\s*\{[^}]*\}' % re.escape(name), s)
assert m, name
ind = m.group(1)
s = s[:m.start()] + '\n' + ind + name + '\n' + ind + '{\n' + ind + '    ' + body + '\n' + ind + '}' + s[m.end():]
open(p, 'w').write(s)
EOF
}

# ---- pitzDaily
mkdir -p "$W/pitz"
cp -r "$PITZ/0" "$PITZ/constant" "$PITZ/system" "$W/pitz/"
grep -q 'type            zeroGradient;' "$W/pitz/0/U" && grep -A2 '^    outlet' "$W/pitz/0/p" | grep -q fixedValue \
    || { echo "FAIL: pitzDaily's outlet moved -- the gate's premise moved"; exit 1; }
( cd "$W/pitz" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; tail -5 "$W/pitz/log.blockMesh"; exit 1; }
tighten "$W/pitz" 1e-5
for a in F1 F2; do cp -r "$W/pitz" "$W/$a"; done
setpatch "$W/F1/0/p" inlet 'type            fixedValue;
        value           uniform 0;'
setpatch "$W/F1/0/p" outlet 'type            fixedFluxPressure;
        value           uniform 0;'
for w in upperWall lowerWall; do
    setpatch "$W/F2/0/p" "$w" 'type            fixedFluxPressure;
        value           uniform 0;'
done
[ "$(grep -c fixedFluxPressure "$W/F1/0/p")" = 1 ] && [ "$(grep -c fixedFluxPressure "$W/F2/0/p")" = 2 ] \
    || { echo "FAIL: staging (fixedFluxPressure patches)"; exit 1; }

# ---- rotatingFanInRoom, meshed serially as Allrun.pre does
R=$W/fanmesh
mkdir -p "$R"
cp -r "$FAN/0.orig" "$FAN/constant" "$FAN/system" "$R/"
mkdir -p "$R/constant/triSurface"
cp -r "$TROOT/resources/geometry/rotatingFanInRoom/." "$R/constant/triSurface/"
( cd "$R" && surfaceFeatureExtract > log.sfe 2>&1 && blockMesh > log.blockMesh 2>&1 && snappyHexMesh -overwrite > log.snappy 2>&1 \
    && rm -rf 0 && renumberMesh -overwrite > log.renumber 2>&1 && createPatch -overwrite > log.createPatch 2>&1 \
    && cp -r 0.orig 0 ) || { echo "FAIL: meshing rotatingFanInRoom"; tail -3 "$R"/log.* ; exit 1; }
tighten "$R" 2e-4
grep -q fixedFluxPressure "$R/0/p" || { echo "FAIL: rotatingFanInRoom's p has no fixedFluxPressure -- the premise moved"; exit 1; }
cp -r "$R" "$W/R1"

ofrun() { ( cd "$1" && nice -n 10 pimpleFoam > log 2>&1 ); }
brrun() { local d=$1; shift; ( cd "$d" && env "$@" "$BIN" -case . > log 2>&1 ); }
fields() { case $1 in R*) echo "p U k omega nut";; *) echo "p U k epsilon nut";; esac; }
times() { ( cd "$1" && ls -d [0-9]* | grep -v '^0$' | sort -g | head -3 | paste -sd, ); }

# the gate's measure over a comparison file: nut's patch entries on the larger of their own scale and nut's internal one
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
    if r[1] == 'nut' and r[2] != 'internal':
        sc = max(sc, internal.get((r[0], 'nut'), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    worst = max(worst, rel)
print('%.3e' % worst)
EOF
}

for a in F1 F2 R1; do
    cp -r "$W/$a" "$W/$a-of"
    cp -r "$W/$a" "$W/$a-br"
    ofrun "$W/$a-of" || { echo "FAIL: OpenFOAM $a"; tail -5 "$W/$a-of/log"; exit 1; }
    brrun "$W/$a-br" || { say "$a: brae runs" FAIL; grep -v NOTICE "$W/$a-br/log" | tail -3 | sed 's/^/      /'; continue; }
    T=$(times "$W/$a-of")
    # shellcheck disable=SC2046
    python3 "$CMP" "$W/$a-of" "$W/$a-br" "$T" $(fields $a) > "$W/$a.cmp"
    sed 's/^/      /' "$W/$a.cmp"
    m=$(worst "$W/$a.cmp")
    if [ "$BOUND" = report ]; then
        say "$a: worst entry over steps $T, rel $m (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$m') <= float('$BOUND') else 1)" \
            && say "$a: every entry of $(fields $a | tr ' ' ',') at $T within $BOUND (worst $m)" PASS \
            || say "$a: every entry of $(fields $a | tr ' ' ',') at $T within $BOUND (worst $m)" FAIL
    fi
done

controlWorst()   # <name> <arm>: the arm's worst entry by the gate's measure
{
    local name=$1 arm=$2
    rm -rf "$W/$arm-$name"
    cp -r "$W/$arm" "$W/$arm-$name"
    brrun "$W/$arm-$name" "BRAE_CONTROL_$name=1" || { say "control $name: brae ran" FAIL; return; }
    # shellcheck disable=SC2046
    python3 "$CMP" "$W/$arm-of" "$W/$arm-$name" "$(times "$W/$arm-of")" $(fields $arm) > "$W/$arm-$name.cmp"
    local r
    r=$(worst "$W/$arm-$name.cmp")
    over "$r" && say "control $name: $arm's worst entry goes red (rel $r)" PASS \
              || say "control $name: $arm's worst entry goes red (rel ${r:-none})" FAIL
}
controlWorst FIXED_FLUX_PRESSURE_FROZEN F1

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
