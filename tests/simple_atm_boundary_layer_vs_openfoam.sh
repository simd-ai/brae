#!/usr/bin/env bash
# The atmospheric boundary-layer conditions on simpleFoam's default driver, iteration by iteration against OpenFOAM v2412.
#
# WHAT IT HOLDS. atmBoundaryLayerInletVelocity, -K and -Epsilon are inletOutlet conditions in OpenFOAM (each class derives
# from inletOutletFvPatchField): the log-law profile is the refValue, the constructor seeds valueFraction 1 and the patch
# value from the profile, and updateCoeffs switches each face on the flux sign. They were built as plain fixedValue, which
# also made them non-assignable, so constrainHbyA put U_b into HbyA on the inlet where OpenFOAM keeps rAU*H. atmNutkWallFunction
# makes the terrain's nut from k and the roughness z0. The only stock use is incompressible/simpleFoam/turbineSiting.
#
# THE ARMS, three SIMPLE iterations written at full precision, every linear solve tight (tolerance 1e-12, relTol 0,
# maxIter 5000), so what is left is the boundary arithmetic and not two solvers' stopping points:
#   A1  turbineSiting (validation/turbineSiting: the tutorial's 120246-cell snappyHexMesh mesh, 0.orig, its actuationDisk
#       fvOptions), as the tutorial sets it up but for the solves, residualControl and the writes
#   A2  simpleFoam/pitzDaily with U, k and epsilon on the OUTLET as atmBoundaryLayerInlet* (flowDir +x, out of the
#       domain): every face is outflow, so OpenFOAM makes them zeroGradient there, and a fixedValue profile would not be
# CHECKS, each entry (the internal field and every patch's written value) of p U k epsilon nut at iterations 1-3 on its own
# scale (tests/pimple_entry_compare.py; nut's patch entries on nut's internal scale): rel <= BOUND.
# CONTROLS, each must go red:
#   BRAE_CONTROL_ATM_INLET_FIXED_VALUE=1 on A2        the fixedValue build, as before (the outlet's U)
#   BRAE_CONTROL_ATM_INLET_FIXED_VALUE=1 on A1        the same on the tutorial (HbyA on the inlet)
#   FIXTURE: A1 with terrain nut as nutkWallFunction  the terrain's roughness dropped; nut on the terrain must go red
#   BRAE_CONTROL_EPS_WALL_COEFFS_MODEL=1 on A1        the terrain's epsilonWallFunction at the model's kappa 0.41, not its
#                                                     own `kappa 0.4` (epsilon on the terrain)
# and A1's log must not announce the terrain epsilon's kappa as unhonoured (it is honoured per patch).
# MEASURED (Arrhenius, one GH200, 2026-12-07). Job 6290043, before epsilon's own coefficients were honoured: A2 6.8e-10;
# A1 3.6e-02, epsilon 2.439e-02 in every terrain cell from iteration 1 = 1 - 0.40/0.41, every inlet entry exact. Job 6291525,
# with them: A1 5.3e-10, A2 6.8e-10; the controls ATM_INLET_FIXED_VALUE 1.3e+00 (A2) and 5.5e-01 (A1), terrain nutk 4.5e-03,
# EPS_WALL_COEFFS_MODEL 3.6e-02.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU, the binary or the fixture.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
SITE="$ROOT/validation/turbineSiting"
BOUND=${BRAE_ATM_BOUND:-1e-6}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
[ -d "$SITE/constant/polyMesh" ] && [ -d "$SITE/0.orig" ] || { echo "SKIP: no turbineSiting fixture at $SITE"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
# OpenFOAM's sweep order: this gate holds OpenFOAM's own trajectory (ctest sets it for every test; a direct run must too)
export BRAE_SIMPLE_CASE_SOLVER=1
TROOT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
PITZ="$TROOT/incompressible/simpleFoam/pitzDaily"
[ -d "$PITZ/system" ] || { echo "SKIP: no simpleFoam/pitzDaily tutorial at $PITZ"; exit 77; }
command -v simpleFoam > /dev/null 2>&1 || { echo "SKIP: simpleFoam not on PATH"; exit 77; }
W=${BRAE_ATM_KEEP:-$(mktemp -d)}
[ -n "${BRAE_ATM_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

# controlDict: three iterations written at full precision from 0, no function objects; fvSolution: every solve tight, no
# residualControl
tighten()   # <case>
{
    python3 - "$1" <<'EOF'
import re, sys
c = sys.argv[1]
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
for key, v in (('startFrom', 'startTime'), ('startTime', '0'), ('endTime', '3'), ('deltaT', '1'), ('writeControl', 'timeStep'),
               ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17')):
    s, n = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', s)
    assert n == 1, key
open(p, 'w').write(s)
f = c + '/system/fvSolution'
t = open(f).read()
i = t.index('solvers')
j = t.index('SIMPLE')
blk = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', t[i:j])
blk = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', blk)
blk = re.sub(r'(\bsolver\s+[^;]+;)', r'\g<1>\n        maxIter         5000;', blk)
rest = re.sub(r'residualControl\s*\{[^}]*\}', '', t[j:], flags=re.S)
open(f, 'w').write(t[:i] + blk + rest)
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

# ---- A1: turbineSiting
mkdir -p "$W/A1"
cp -r "$SITE/constant" "$SITE/system" "$W/A1/"
cp -r "$SITE/0.orig" "$W/A1/0"
grep -q atmBoundaryLayerInletVelocity "$W/A1/0/U" && grep -q atmBoundaryLayerInletK "$W/A1/0/k" \
    && grep -q atmBoundaryLayerInletEpsilon "$W/A1/0/epsilon" && grep -q atmNutkWallFunction "$W/A1/0/nut" \
    || { echo "FAIL: turbineSiting's 0.orig lost an atmospheric condition -- the gate's premise moved"; exit 1; }
tighten "$W/A1"
# the fixture control: the terrain's nut without its roughness
cp -r "$W/A1" "$W/A1-smooth"
setpatch "$W/A1-smooth/0/nut" terrain 'type            nutkWallFunction;
        value           uniform 0;'
grep -q atmNutkWallFunction "$W/A1-smooth/0/nut" && { echo "FAIL: staging (A1-smooth still atmNutk)"; exit 1; }

# ---- A2: pitzDaily, the outlet's U, k and epsilon as atmospheric inlets the flow leaves by
mkdir -p "$W/A2"
cp -r "$PITZ/0" "$PITZ/constant" "$PITZ/system" "$W/A2/"
( cd "$W/A2" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; tail -5 "$W/A2/log.blockMesh"; exit 1; }
tighten "$W/A2"
ABL='flowDir         (1 0 0);
        zDir            (0 1 0);
        Uref            10;
        Zref            0.02;
        z0              uniform 0.001;
        d               uniform 0;'
setpatch "$W/A2/0/U" outlet "type            atmBoundaryLayerInletVelocity;
        $ABL"
setpatch "$W/A2/0/k" outlet "type            atmBoundaryLayerInletK;
        $ABL"
setpatch "$W/A2/0/epsilon" outlet "type            atmBoundaryLayerInletEpsilon;
        $ABL"
for f in U k epsilon; do
    grep -q atmBoundaryLayerInlet "$W/A2/0/$f" || { echo "FAIL: staging (A2 $f)"; exit 1; }
done

ofrun() { ( cd "$1" && nice -n 10 simpleFoam > log 2>&1 ); }
brrun() { local d=$1; shift; ( cd "$d" && env "$@" "$BIN" -case . > log 2>&1 ); }
FIELDS="p U k epsilon nut"
TIMES=1,2,3

# the gate's measure over a comparison file: nut's patch entries on the larger of their own scale and nut's internal one
worst()   # <cmp file> [entry filter: field:entry]
{
    python3 - "$1" "${2:-}" <<'EOF'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
only = sys.argv[2]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
# a missing file, an entry written on one side only, sizes that differ: no rel, and never a pass
worst = float('inf') if len(rows) != len(lines) or not rows else 0.0
for r in rows:
    if only and '%s:%s' % (r[1], r[2]) != only:
        continue
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[1] == 'nut' and r[2] != 'internal':
        sc = max(sc, internal.get((r[0], 'nut'), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    worst = max(worst, rel)
print('%.3e' % worst)
EOF
}

for a in A1 A2; do
    cp -r "$W/$a" "$W/$a-of"
    cp -r "$W/$a" "$W/$a-br"
    ofrun "$W/$a-of" || { echo "FAIL: OpenFOAM $a"; tail -5 "$W/$a-of/log"; exit 1; }
    [ -d "$W/$a-of/3" ] || { echo "FAIL: OpenFOAM $a wrote no iteration 3"; tail -5 "$W/$a-of/log"; exit 1; }
    brrun "$W/$a-br" || { say "$a: brae runs" FAIL; grep -v NOTICE "$W/$a-br/log" | tail -3 | sed 's/^/      /'; continue; }
    # shellcheck disable=SC2086
    python3 "$CMP" "$W/$a-of" "$W/$a-br" "$TIMES" $FIELDS > "$W/$a.cmp"
    sed 's/^/      /' "$W/$a.cmp"
    m=$(worst "$W/$a.cmp")
    if [ "$BOUND" = report ]; then
        say "$a: worst entry over iterations $TIMES, rel $m (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$m') <= float('$BOUND') else 1)" \
            && say "$a: every entry of ${FIELDS// /,} at $TIMES within $BOUND (worst $m)" PASS \
            || say "$a: every entry of ${FIELDS// /,} at $TIMES within $BOUND (worst $m)" FAIL
    fi
done

CB=$BOUND
[ "$CB" = report ] && CB=1e-6
# a control's run, judged on one entry (field:entry) or on every entry
controlRun()   # <label> <arm> <brae case dir> <field:entry or ''> [env...]
{
    local label=$1 arm=$2 dir=$3 only=$4
    shift 4
    brrun "$dir" "$@" || { say "control $label: brae ran" FAIL; return; }
    # shellcheck disable=SC2086
    python3 "$CMP" "$W/$arm-of" "$dir" "$TIMES" $FIELDS > "$dir.cmp"
    local r
    r=$(worst "$dir.cmp" "$only")
    python3 -c "import sys; sys.exit(0 if '$r' and float('$r') > float('$CB') else 1)" \
        && say "control $label goes red${only:+ on $only} (rel $r)" PASS \
        || say "control $label goes red${only:+ on $only} (rel ${r:-none})" FAIL
}
cp -r "$W/A2" "$W/A2-fixed"
controlRun "ATM_INLET_FIXED_VALUE on A2" A2 "$W/A2-fixed" "U:outlet" BRAE_CONTROL_ATM_INLET_FIXED_VALUE=1
cp -r "$W/A1" "$W/A1-fixed"
controlRun "ATM_INLET_FIXED_VALUE on A1" A1 "$W/A1-fixed" "" BRAE_CONTROL_ATM_INLET_FIXED_VALUE=1
controlRun "terrain nut as nutkWallFunction on A1" A1 "$W/A1-smooth" "nut:terrain"
cp -r "$W/A1" "$W/A1-epsmodel"
controlRun "EPS_WALL_COEFFS_MODEL on A1" A1 "$W/A1-epsmodel" "epsilon:terrain" BRAE_CONTROL_EPS_WALL_COEFFS_MODEL=1
if [ -f "$W/A1-br/log" ]; then
    grep -q "terrain/kappa.*not honoured per patch" "$W/A1-br/log" \
        && say "A1: the terrain epsilon's kappa is not announced as unhonoured" FAIL \
        || say "A1: the terrain epsilon's kappa is not announced as unhonoured" PASS
fi

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
