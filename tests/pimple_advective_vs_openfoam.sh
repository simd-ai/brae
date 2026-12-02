#!/usr/bin/env bash
# The advective outflow condition on U, against OpenFOAM v2412.
#
# WHAT IT HOLDS. advectiveFvPatchField::updateCoeffs (advectiveFvPatchField.C:171-319) rebuilds the mixed refValue and
# valueFraction at every assembly and at every evaluate that finds the patch not updated(), from U's OLD-TIME patch values,
# w = max(phi_b/|Sf|, 0), alpha = w*deltaT*deltaCoeffs and the ddt scheme U's bare name looks up (:180-183):
#     Euler, CrankNicolson: refValue = U_0,                     valueFraction = 1/(1 + alpha)
#     backward:             refValue = (2*U_0 - 0.5*U_00)/1.5,  valueFraction = 1.5/(1.5 + alpha)
# with, for lInf > 0, the relaxation towards fieldInf (k = w*deltaT/lInf). brae refused the type by name, so
# pimpleFoam/LES/planeChannel's outlet (and the turbulentInflow verification cases') could not run.
#
# THE FIXTURE: planeChannel's own common setup (Smagorinsky with vanDriest, backward, the tutorial's schemes, cyclic sides,
# noSlip walls, p fixed at the outlet) on a coarsened block mesh, 40 x 2*12 x 10 = 9,600 cells for 2*600 x 32 x 70, run by
# pimpleFoam with a PIMPLE dictionary standing for the tutorial's PISO one (1 outer corrector, its 3 correctors, a momentum
# predictor): the tutorial names pisoFoam, which brae does not have. Its turbulent inlet is replaced by a fixedValue at
# the bulk velocity, the internal field's: the inlets are gated on their own. From the uniform start the walls decelerate
# the flow, so the outlet's old values trail its cells from the first step. Every solve tight, deltaT the tutorial's.
# THE ARMS, each every entry of p, U and nut on the larger of its own and its field's internal scale, rel <= BOUND:
#   A1  backward, 4 steps from the start
#   A2  Euler, 4 steps
#   A3  backward with `lInf 0.2; fieldInf (20 0 0);`, 4 steps
#   A4  a restart from OpenFOAM's own write of A1 at step 2 (U_0 and phi_0 in it), to step 4, against OpenFOAM restarted
#       from the same write: the old-old patch values are U_0's as read, and the old ones the advective value OpenFOAM wrote
#   A5  `default Euler; U backward;`: the momentum term looks up ddt(U) and takes Euler, the patch looks up U and takes
#       backward's form
#   A6  advective on p (a scalar field) is refused by name
# CONTROLS, each must exceed the bound on its arm: BRAE_CONTROL_ADVECTIVE_ZEROGRADIENT (the update off: valueFraction 0)
# on A1 and A2; _EULER_FORM (backward's case in Euler's form) and _ASSEMBLY_ONLY (no update at the correctors) on A1;
# _LINF_IGNORED on A3; _RESTART_OLD2_COPY (the old-old values a copy of the old) and _OLD_REDERIVED (the old values
# re-derived from the construction coefficients, not stored) on A4; _DDT_DEFAULT (the patch takes the default entry) on A5.
# MEASURED (Arrhenius 5989822, develop 0aea8a42 + this change): A1 1.1e-10, A2 2.0e-11, A3 5.6e-11, A4 3.8e-11, A5 8.9e-12,
# so BOUND is 1e-9; the controls ZEROGRADIENT 7.2e-01 (A1) and 5.1e-01 (A2), EULER_FORM 1.8e-02, ASSEMBLY_ONLY 9.3e-03,
# LINF_IGNORED 1.0, RESTART_OLD2_COPY 1.7e-02, OLD_REDERIVED 1.7, DDT_DEFAULT 9.6e-03. Develop refuses `advective` by name
# (5989248). BRAE_ADV_REPORT=1 reports the numbers without judging them.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=1e-9
REPORT=${BRAE_ADV_REPORT:-}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TROOT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
PC="$TROOT/incompressible/pimpleFoam/LES/planeChannel/setups.orig/common"
[ -d "$PC/system" ] || { echo "SKIP: no planeChannel tutorial at $PC"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_ADV_KEEP:-$(mktemp -d)}
[ -n "${BRAE_ADV_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

# the fixture: planeChannel's common case, coarsened, run by pimpleFoam, its inlet a fixedValue and its outlet advective.
# <case> <ddt default> [<extra outlet entries>] [<extra ddtSchemes entries>] [<the sides' type, cyclic by default>]
stage()
{
    local c=$1
    mkdir -p "$c"
    cp -r "$PC/constant" "$PC/system" "$c/"
    rm -rf "$c/constant/boundaryData"
    mkdir -p "$c/0"
    cp "$PC/0.orig/p" "$PC/0.orig/nut" "$c/0/"
    python3 - "$c" "$2" "${3:-}" "${4:-}" "${5:-cyclic}" <<'EOF'
import re, sys
c, ddt, extra, ddtExtra, sides = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
b = c + '/system/blockMeshDict'
s = open(b).read()
s, k = re.subn(r'\(600 32 70\)', '(40 12 10)', s)
assert k == 2, 'planeChannel blocks moved'
if sides != 'cyclic':
    s, k = re.subn(r'type\s+cyclic;\s*neighbourPatch\s+\w+;', 'type            %s;' % sides, s)
    assert k == 2, 'planeChannel sides moved'
    for f in ('/0/p', '/0/nut'):
        t = open(c + f).read()
        t, k = re.subn(r'(\"\(left\|right\)\"\s*\{\s*type\s+)cyclic;', r'\g<1>' + sides + ';', t)
        assert k == 1, f
        open(c + f, 'w').write(t)
open(b, 'w').write(s)
d = c + '/system/controlDict'
s = open(d).read()
s, k = re.subn(r'(?m)^application\s+pisoFoam;', 'application     pimpleFoam;', s)
assert k == 1, 'planeChannel is no longer a pisoFoam case'
# its function objects read timeStart; both go (tighten would drop the functions anyway, after blockMesh has read them)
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
s, k = re.subn(r'(ddtSchemes\s*\{\s*default\s+)backward;', r'\g<1>' + ddt + ';' + ddtExtra, s)
assert k == 1, 'planeChannel is no longer backward'
open(sc, 'w').write(s)
u = '''FoamFile
{
    version     2.0;
    format      ascii;
    class       volVectorField;
    object      U;
}
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (17.55 0 0);
boundaryField
{
    inlet
    {
        type            fixedValue;
        value           $internalField;
    }
    outlet
    {
        type            advective;
%s        value           $internalField;
    }
    "(bottom|top)"
    {
        type            noSlip;
    }
    "(left|right)"
    {
        type            %s;
    }
}
''' % (extra, sides)
open(c + '/0/U', 'w').write(u)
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
    if ( cd "$d" && env "$@" "$BIN" -case . > log 2>&1 ); then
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

runof()   # <case>
{
    ( cd "$1" && nice -n 10 pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM on $1"; tail -5 "$1/log"; exit 1; }
}

# ---- A1: backward
C=$W/A1
stage "$C" backward
tighten "$C" 4
cp -r "$C" "$C-of"
runof "$C-of"
T=$(times "$C-of" 0)
check "A1: backward, every entry of p,U,nut at $T" "$(arm A1 "$C-of" "$C" "$T")"
control "ADVECTIVE_ZEROGRADIENT: A1" "$(arm A1 "$C-of" "$C" "$T" BRAE_CONTROL_ADVECTIVE_ZEROGRADIENT=1)"
control "ADVECTIVE_EULER_FORM: A1" "$(arm A1 "$C-of" "$C" "$T" BRAE_CONTROL_ADVECTIVE_EULER_FORM=1)"
control "ADVECTIVE_ASSEMBLY_ONLY: A1" "$(arm A1 "$C-of" "$C" "$T" BRAE_CONTROL_ADVECTIVE_ASSEMBLY_ONLY=1)"

# ---- A2: Euler
C2=$W/A2
stage "$C2" Euler
tighten "$C2" 4
cp -r "$C2" "$C2-of"
runof "$C2-of"
check "A2: Euler, every entry of p,U,nut at $T" "$(arm A2 "$C2-of" "$C2" "$T")"
control "ADVECTIVE_ZEROGRADIENT: A2" "$(arm A2 "$C2-of" "$C2" "$T" BRAE_CONTROL_ADVECTIVE_ZEROGRADIENT=1)"

# ---- A3: lInf and fieldInf
C3=$W/A3
stage "$C3" backward '        lInf            0.2;
        fieldInf        (20 0 0);
'
tighten "$C3" 4
cp -r "$C3" "$C3-of"
runof "$C3-of"
check "A3: backward, lInf 0.2, every entry of p,U,nut at $T" "$(arm A3 "$C3-of" "$C3" "$T")"
control "ADVECTIVE_LINF_IGNORED: A3" "$(arm A3 "$C3-of" "$C3" "$T" BRAE_CONTROL_ADVECTIVE_LINF_IGNORED=1)"

# ---- A4: a restart from OpenFOAM's write at step 2, against OpenFOAM restarted from it. Its sides are symmetryPlanes, not
# the cyclic pair: brae refuses backward's ddtCorr across a cyclic pair on a restart's first step, which has no second old
# level on the pair -- a refusal of its own (pimple_cyclic_backward_ddtcorr_vs_openfoam.sh), not this condition's
C4b=$W/A4base
stage "$C4b" backward '' '' symmetryPlane
tighten "$C4b" 2
runof "$C4b"
C4=$W/A4
mkdir -p "$C4"
cp -r "$C4b/constant" "$C4b/system" "$C4/"
T2=$(times "$C4b" 0 | cut -d, -f2)
cp -r "$C4b/$T2" "$C4/"
sed -i -E "s/^endTime .*/endTime         $(python3 -c "print('%.10g' % (4*float('$T2')/2))");/" "$C4/system/controlDict"
[ -f "$C4/$T2/U_0" ] && [ -f "$C4/$T2/uniform/time" ] || { echo "FAIL: OpenFOAM's write at $T2 holds no U_0 -- the premise moved"; exit 1; }
grep -q 'nonuniform' <(sed -n '/outlet/,/}/p' "$C4/$T2/U") || { echo "FAIL: OpenFOAM's outlet value at $T2 is uniform -- the restart cannot witness it"; exit 1; }
sed -i -E "s/^startFrom .*/startFrom       latestTime;/" "$C4/system/controlDict"
cp -r "$C4" "$C4-of"
runof "$C4-of"
T4=$(times "$C4-of" "$T2")
check "A4: restart from OpenFOAM's step-2 write, every entry of p,U,nut at $T4" "$(arm A4 "$C4-of" "$C4" "$T4")"
control "ADVECTIVE_RESTART_OLD2_COPY: A4" "$(arm A4 "$C4-of" "$C4" "$T4" BRAE_CONTROL_ADVECTIVE_RESTART_OLD2_COPY=1)"
control "ADVECTIVE_OLD_REDERIVED: A4" "$(arm A4 "$C4-of" "$C4" "$T4" BRAE_CONTROL_ADVECTIVE_OLD_REDERIVED=1)"

# ---- A5: the patch's scheme is the one U's own name looks up
C5=$W/A5
stage "$C5" Euler '' '
    U               backward;'
tighten "$C5" 4
cp -r "$C5" "$C5-of"
runof "$C5-of"
check "A5: default Euler + U backward, every entry of p,U,nut at $T" "$(arm A5 "$C5-of" "$C5" "$T")"
control "ADVECTIVE_DDT_DEFAULT: A5" "$(arm A5 "$C5-of" "$C5" "$T" BRAE_CONTROL_ADVECTIVE_DDT_DEFAULT=1)"

# ---- A6: advective on p is refused by name
C6=$W/A6
stage "$C6" backward
tighten "$C6" 1
python3 - "$C6/0/p" <<'EOF'
import re, sys
p = sys.argv[1]
s = open(p).read()
s, k = re.subn(r'(outlet\s*\{\s*type\s+)fixedValue;', r'\g<1>advective;', s)
assert k == 1
open(p, 'w').write(s)
EOF
if ( cd "$C6" && "$BIN" -case . > log 2>&1 ); then
    say "A6: advective on p is refused by name (brae ran)" FAIL
elif grep -q "advective" "$C6/log"; then
    say "A6: advective on p is refused by name" PASS
else
    say "A6: advective on p is refused by name ($(tail -1 "$C6/log"))" FAIL
fi

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
