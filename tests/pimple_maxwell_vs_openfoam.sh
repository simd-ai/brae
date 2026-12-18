#!/usr/bin/env bash
# MAXWELL'S STRESS AGAINST REAL OPENFOAM: pimpleFoam's two Maxwell tutorials, two steps each, every solve but
# sigma's in ARM G tightened in both codes (p by PCG + DIC, U and sigma by symGaussSeidel, to 1e-14 with relTol 0),
# U, p and sigma compared at both writes, each field relative to its own scale in OpenFOAM's run, the row harness's
# convention (per field, not per component): the largest |U|, the largest sigma component, and for p, kinematic, the
# larger of its largest value and the largest |U|^2. Not per component: in planarPoiseuille p, U_y and sigma_yy are
# round-off in OpenFOAM (4e-15, 2e-18, 1e-19), and a per-component scale divided one round-off by another (p "3.97" for
# a difference of 2.6e-14). Four defects the stock tutorials end to end found (the user's decision of 2026-12-18), each
# with its own control:
#   ARM S  planarPoiseuille, Maxwell setup (40 cells beside a symmetryPlane centreline). sigma's value on a symmetry plane
#          is the TENSOR averaged with its mirror image, (iF + transform(I - 2nn, iF))/2 (basicSymmetryFvPatchField.C:
#          99-116; symmetryPlaneFvPatchField.C:134-151): sigma_xy is zero on the centreline. brae took each component's
#          cell value, as for a scalar: U 2.75e-5 off OpenFOAM's at step 2 in the three cells beside the centreline, and
#          3e-12 with the centreline a plain patch in both codes.
#          Control BRAE_CONTROL_SIGMA_SYMMETRY_PER_COMPONENT=1 (per component, as before) must leave the bound.
#   ARM L  planarContraction as shipped. div(phi,sigma) is `Gauss vanAlbada`, whose limiter OpenFOAM builds from
#          limitFuncs::magSqr, tr(sigma) for a symmTensor (LimitFuncs.C:54-62); brae built it from magSqr(sigma): sigma_xx
#          and sigma_yy 5% off at the re-entrant corner at step 2, 2e-5 with `Gauss upwind` on sigma in both codes.
#          Control BRAE_CONTROL_SIGMA_LIMITER_MAGSQR=1 (magSqr, as before) must leave the bound.
#          sigma stops where its own entry says (sigma, sigmaFinal on the final iteration; fvMatrix.C:1536-1542). brae
#          solved it on the turbulence slot's tolerance and relTol, never read in a laminar case: 3e-5 off OpenFOAM's
#          sigma at step 2 with the limiter fixed. Control BRAE_CONTROL_SIGMA_STOP_FROM_TURBULENCE=1 must leave the bound.
#   ARM G  planarContraction with sigma's entries as the case ships them (smoothSolver symGaussSeidel, tolerance 1e-6,
#          relTol 0.1; sigmaFinal relTol 0), p and U tight. brae solved sigma with its scalar-transport BiCGStab whatever
#          the entry named; it now runs the entry's smoother in OpenFOAM's cell order, each component on its own as
#          fvMatrix<symmTensor>::solveSegregated does. ARM L cannot see this: solved to 1e-14 both solvers reach the same
#          sigma. Stock planarContraction end to end: U 3.2e-6 off OpenFOAM at 0.01 with BiCGStab, 5.5e-8 with the
#          smoother, where OpenFOAM's own one-ulp spread is 6.2e-8.
#          Control BRAE_CONTROL_SIGMA_BICGSTAB=1 (BiCGStab, as before) must leave the bound.
# Step 1 cannot see the symmetry or limiter defect: sigma starts at zero.
# MEASURED (GH200, 2026-12-18): S 6.3e-12, L 3.5e-12 and G 1.3e-11 with the fixes; the controls 4.6e-5 (symmetry per
# component), 2.8e-2 (magSqr limiter), 3.5e-5 (stop rule from the turbulence slot) and 3.0e-4 (BiCGStab on sigma); the
# release before the fixes S 4.6e-5, L 2.8e-2.
# Labels: slow. Honours OFBASHRC and BRAE_BIN; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}
BOUND=1e-8
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TROOT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
PP="$TROOT/incompressible/pimpleFoam/laminar/planarPoiseuille/setups.orig"
PC="$TROOT/incompressible/pimpleFoam/laminar/planarContraction"
[ -d "$PP/Maxwell" ] && [ -d "$PC/system" ] || { echo "SKIP: no Maxwell tutorials under $TROOT"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_MAXWELL_KEEP:-$(mktemp -d)}
[ -n "${BRAE_MAXWELL_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say()
{
    printf '  %-100s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1 || true
}

# two steps written at full precision, every solve tight; the functions (probes) removed
tighten()   # tighten <case> [shipped-sigma]
{
    python3 - "$1" "${2:-}" <<'EOF'
import re
import sys
c = sys.argv[1]
keep_sigma = sys.argv[2] == 'shipped-sigma'
p = c + '/system/controlDict'
s = open(p).read()
dt = float(re.search(r'(?m)^deltaT\s+([^;]+);', s).group(1))
for key, val in (('endTime', repr(2*dt)), ('writeControl', 'timeStep'), ('writeInterval', '1'),
                 ('writePrecision', '17'), ('writeFormat', 'ascii')):
    s, n = re.subn(r'(?m)^%s\s[^;]*;' % key, '%-16s%s;' % (key, val), s)
    if n == 0:
        s += '\n%-16s%s;\n' % (key, val)
m = re.search(r'(?m)^functions\b', s)
if m:
    s = s[:m.start()]
open(p, 'w').write(s)
p = c + '/system/fvSolution'
s = open(p).read()
m = re.search(r'(?m)^solvers\s*\{', s)
k = m.end()
d = 1
while d:
    d += {'{': 1, '}': -1}.get(s[k], 0)
    k += 1
tight = '''solvers
{
    p { solver PCG; preconditioner DIC; tolerance 1e-14; relTol 0; maxIter 5000; }
    pFinal { solver PCG; preconditioner DIC; tolerance 1e-14; relTol 0; maxIter 5000; }
    U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-14; relTol 0; maxIter 1000; }
    UFinal { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-14; relTol 0; maxIter 1000; }
    sigma { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-14; relTol 0; maxIter 1000; }
    sigmaFinal { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-14; relTol 0; maxIter 1000; }
}'''
if keep_sigma:
    # arm G: sigma's entries as planarContraction ships them ("(U|sigma)", "(U|sigma)Final" { $U; relTol 0; }), written
    # out because the block above replaces the regex; refused if the tutorial no longer says this
    shipped = re.sub(r'\s+', ' ', s[m.start():k])
    want = '"(U|sigma)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-6; relTol 0.1; }'
    if want not in shipped:
        sys.exit('arm G: the shipped sigma entry is no longer ' + want)
    tight = tight.replace(
        'sigma { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-14; relTol 0; maxIter 1000; }',
        'sigma { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-6; relTol 0.1; }')
    tight = tight.replace(
        'sigmaFinal { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-14; relTol 0; maxIter 1000; }',
        'sigmaFinal { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-6; relTol 0; }')
s = s[:m.start()] + tight + s[k:]
open(p, 'w').write(s)
EOF
}

stage_poiseuille()
{
    local c=$1
    mkdir -p "$c"
    cp -aRL "$PP/common/." "$c/"
    cp -aRL "$PP/Maxwell/constant/." "$c/constant/" 2> /dev/null || true
    cp -aRL "$PP/Maxwell/system/." "$c/system/" 2> /dev/null || true
    [ -d "$PP/Maxwell/0.orig" ] && cp -aRL "$PP/Maxwell/0.orig/." "$c/0.orig/"
    cp -r "$c/0.orig" "$c/0"
    ( cd "$c" && blockMesh > log.blockMesh 2>&1 && renumberMesh -overwrite -constant > log.renumberMesh 2>&1 ) \
        || { echo "FAIL: meshing planarPoiseuille"; tail -3 "$c/log.blockMesh"; exit 1; }
    tighten "$c"
}

stage_contraction()   # stage_contraction <case> [shipped-sigma]
{
    local c=$1
    mkdir -p "$c"
    cp -aRL "$PC/." "$c/"
    ( cd "$c" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: meshing planarContraction"; tail -3 "$c/log.blockMesh"; exit 1; }
    tighten "$c" "${2:-}" || { echo "FAIL: staging planarContraction"; exit 1; }
}

# compare <of case> <brae case>: "<worst rel> <field@time>" over U, p and sigma at both writes
compare()
{
    python3 - "$1" "$2" <<'EOF'
import os
import re
import sys
a, b = sys.argv[1], sys.argv[2]
def times(c):
    return sorted([d for d in os.listdir(c) if re.fullmatch(r'[0-9.eE+-]+', d) and float(d) > 0], key=float)
def internal(path):
    s = open(path).read()
    m = re.search(r'internalField\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(', s)
    if not m:
        m = re.search(r'internalField\s+uniform\s+(\([^)]*\)|[-+0-9.eE]+)', s)
        return 'uniform', [float(x) for x in re.findall(r'[-+]?[0-9.]+(?:[eE][-+]?\d+)?', m.group(1))]
    n = int(m.group(2))
    body = s[m.end():]
    vals = [float(x) for x in re.findall(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?', body.split('\n)\n')[0])]
    return n, vals
worst = (0.0, 'none')
scale = {}
ta = times(a)
tb = times(b)
if ta != tb or len(ta) != 2:
    print('inf writes-%s-vs-%s' % (','.join(ta), ','.join(tb)))
    sys.exit(0)
for t in ta:
    for f in ('U', 'p', 'sigma'):
        na, va = internal(os.path.join(a, t, f))
        nb, vb = internal(os.path.join(b, t, f))
        nc = {'U': 3, 'p': 1, 'sigma': 6}[f]
        if na == 'uniform':
            va = va * (len(vb) // nc if nb != 'uniform' else 1)
        if nb == 'uniform':
            vb = vb * (len(va) // nc)
        if len(va) != len(vb):
            print('inf %s@%s-size' % (f, t))
            sys.exit(0)
        if f == 'U':
            scale[t] = max(sum(va[i + k] ** 2 for k in range(3)) ** 0.5 for i in range(0, len(va), 3))
            s = scale[t]
        elif f == 'p':
            s = max(max(abs(x) for x in va), scale[t] ** 2)
        else:
            s = max(abs(x) for x in va)
        if s == 0.0:
            print('inf %s@%s-zero-in-OpenFOAM' % (f, t))
            sys.exit(0)
        for k in range(nc):
            d = max(abs(x - y) for x, y in zip(va[k::nc], vb[k::nc])) / s
            if d > worst[0]:
                worst = (d, '%s%d@%s' % (f, k, t))
print('%.3e %s' % worst)
EOF
}

run_pair()   # run_pair <staged> <tag> [NAME=VALUE...]: OpenFOAM once per staged case, brae per tag
{
    local c=$1 tag=$2
    shift 2
    if [ ! -d "$c-of" ]
    then
        cp -r "$c" "$c-of"
        ( cd "$c-of" && pimpleFoam > log.pimpleFoam 2>&1 ) || { echo "FAIL: OpenFOAM on $c"; tail -5 "$c-of/log.pimpleFoam"; exit 1; }
    fi
    rm -rf "$c-$tag"
    cp -r "$c" "$c-$tag"
    ( cd "$c-$tag" && env "$@" "$BIN" -case . > log.brae 2>&1 ) || { echo "RUN"; return; }
    compare "$c-of" "$c-$tag"
}

check()   # check <label> <"rel where">
{
    set -- "$1" $2
    [ "$2" = RUN ] && { say "$1: brae runs" FAIL; return; }
    awk -v d="$2" -v b="$BOUND" 'BEGIN { exit !(d <= b) }' \
        && say "$1: within $BOUND of OpenFOAM (worst $2 at $3)" PASS \
        || say "$1: $2 at $3, outside $BOUND" FAIL
}

control()   # control <label> <"rel where">: must leave the bound
{
    set -- "$1" $2
    [ "$2" = RUN ] && { say "control $1: brae runs" FAIL; return; }
    awk -v d="$2" -v b="$BOUND" 'BEGIN { exit !(d > b) }' \
        && say "control $1 goes red ($2 at $3)" PASS \
        || say "control $1 goes red (it stayed within $BOUND: $2)" FAIL
}

S=$W/S
stage_poiseuille "$S"
check "S planarPoiseuille Maxwell, two steps" "$(run_pair "$S" fixed)"
control "SIGMA_SYMMETRY_PER_COMPONENT: S" "$(run_pair "$S" ctl BRAE_CONTROL_SIGMA_SYMMETRY_PER_COMPONENT=1)"
L=$W/L
stage_contraction "$L"
check "L planarContraction, two steps" "$(run_pair "$L" fixed)"
control "SIGMA_LIMITER_MAGSQR: L" "$(run_pair "$L" ctl BRAE_CONTROL_SIGMA_LIMITER_MAGSQR=1)"
control "SIGMA_STOP_FROM_TURBULENCE: L" "$(run_pair "$L" ctlstop BRAE_CONTROL_SIGMA_STOP_FROM_TURBULENCE=1)"
G=$W/G
stage_contraction "$G" shipped-sigma
check "G planarContraction, sigma's shipped smoothSolver entry, two steps" "$(run_pair "$G" fixed)"
control "SIGMA_BICGSTAB: G" "$(run_pair "$G" ctl BRAE_CONTROL_SIGMA_BICGSTAB=1)"

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
