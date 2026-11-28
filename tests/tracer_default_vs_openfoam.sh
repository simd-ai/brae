#!/usr/bin/env bash
# scalarTransport on the default device path (gpuPimpleFoam, gpuSimpleFoam), against OpenFOAM v2412.
#
# WHAT IT HOLDS. OpenFOAM's scalarTransport on a volumetric flux (scalarTransport.C:335-357) solves fvm::ddt(s) +
# fvm::div(phi, s) - fvm::laplacian(D, s), relaxed by relaxationFactors/equations/<field> (:253-254; none when the case
# names none) and solved under solvers/<field> (:353), nCorr + 1 times (`i <= nCorr_`, default nCorr_(0)), stopping once
# a solve's initial residual is below the object's `tolerance` (default 1). limitedLinear's limiter (LimitedScheme.C:54)
# and the corrected laplacian (correctedSnGrad.C:52-55) take grad(s) under its own gradSchemes entry. The field is
# NO_WRITE (:66-67): the object's write() writes it into the time it ran at, patch values and all (:379-389). The
# default path
#   (a) wrote it beside the solved fields, before the object had run: every intermediate time held the previous
#       step's solve, and the first time after a restart held none;
#   (b) wrote the start file's patch values (an inletOutlet outlet's `value uniform 0` at every time);
#   (c) solved once, whatever nCorr said;
#   (d) relaxed by the object's `relaxCoeff` key (default 1), where OpenFOAM reads relaxationFactors;
#   (e) solved under the object's `tol` key (default 1e-6), k's relTol and kUnreadEntryMaxIter on BiCGStab, where
#       OpenFOAM reads solvers/<field>;
#   (f) took Gauss linear for grad(s);
#   (g) never switched an inletOutlet face on the flux: an outflow outlet held inletValue (0) in the solve and the file.
#
# THE CASE. incompressible/simpleFoam/pitzDaily's mesh (blockMesh) with a tracer s: D 1e-3, `Gauss limitedLinear 1`,
# grad(s) leastSquares, inlet fixedValue 1, outlet inletOutlet (start file `value uniform 0`), internal 0.5.
#   P arms, pimpleFoam laminar (nu 1e-5): OpenFOAM runs DEV steps of deltaT 2e-05 from rest; both codes restart from
#     its written state for three steps, writing every step. p PCG DIC and U symGaussSeidel at 1e-14, relTol 0.
#       T1  the object as above, s symGaussSeidel 1e-14, relTol 0
#       T2  T1 with `nCorr 1; tolerance 1e-30;` and relaxationFactors/equations/s 0.7: two relaxed solves a step
#       T3  T1 with s capped, smoothSolver GaussSeidel, nSweeps 2, maxIter 4, tolerance 1e-30
#       T4  T1 with s PBiCGStab DILU 1e-14 (the DILU path)
#       B1  T1 under backward, from OpenFOAM's backward run
#   S1, simpleFoam as shipped (kEpsilon, ".*" 0.9 relaxes s too), every solve pinned to 1e-14 relTol 0: OpenFOAM to
#     iteration 20, then 21-23 in both codes.
# Every entry of every field (pimple_entry_compare.py: the internal field and each patch's written value, each on its
# own scale) within BOUND (P) or SBOUND (S1).
# PREMISES (OpenFOAM against itself): T2, T3 and grad(s) Gauss linear each move s off T1.
# CONTROLS, each red on s:
#   BRAE_CONTROL_TRACER_WRITE_BEFORE_SOLVE=1 (a) on T1 and S1, from the second written time (the first is the missing one);
#   BRAE_CONTROL_TRACER_BOUNDARY_ECHO=1 (b) on S1 (T1's outlet sits at 0.5 over its three steps: 9.2e-12); BRAE_CONTROL_TRACER_NCORR_AS_SOLVES=1 (c) on T2;
#   BRAE_CONTROL_TRACER_RELAX_COEFF_KEY=1 (d) on T2 and S1; BRAE_CONTROL_TRACER_SOLVE_TOL_KEY=1 (e) on T1 and T3;
#   BRAE_CONTROL_TRACER_GRAD_GAUSS=1 (f) on T1; BRAE_CONTROL_TRACER_INLETOUTLET_STALE=1 (g) on T1 and S1.
# CRANKNICOLSON. The tracer's ddt0 is not carried, so gpuPimpleFoam refuses CrankNicolson with a scalarTransport:
#   R1  the refusal, by name, at start-up;
#   C1  its witness: T1 under CrankNicolson 0.9 with the refusal lifted (BRAE_CONTROL_TRACER_CN_UNREFUSED=1) goes red on
#       s while U and p hold.
# MEASURED (Arrhenius, one GH200, OpenFOAM v2412 serial, 2026-11-28, jobs 5881584, 5882178, 5882917), worst entry:
#   develop 4119f9b0: no s at the first written time on any arm; from the second, T1 2.8e-02 and S1 1.5 (s internal)
#   this change: T1-T4 and B1 1.0e-12 (s outlet), S1 3.7e-09 (s outlet); U and p 3.6e-13. So BOUND 1e-10, the bound
#   tests/rho_tracer_ddt_vs_openfoam.sh holds the same restart protocol to, and SBOUND 1e-8, the steady gates' bound
#   (tests/simple_turbulence_ddt_vs_openfoam.sh).
#   premises: T2 2.1e-03, T3 3.0e-06, grad(s) Gauss linear 5.4e-04.
#   controls: write 6.2e-03 (T1) and 4.1e-02 (S1), echo 2.1e-05 (S1), nCorr 4.1e-03, relaxCoeff 2.1e-03 (T2) and 6.9e-02
#   (S1), tol 1.3e-05 (T1) and 1.5e-05 (T3), gradient 5.4e-04, inletOutlet 1.0 (T1) and 1.0 (S1).
#   C1, CrankNicolson with the refusal lifted: U and p 3.6e-13, s 3.9e-03.
# BOUND=report prints every number instead of judging the arms.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM or the binaries.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PBIN="${BRAE_PIMPLE_BIN:-$ROOT/build/brae_pimpleFoam}"
SBIN="${BRAE_SIMPLE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
DT=2e-05
DEV=500
BOUND=${BRAE_TD_BOUND:-1e-10}
SBOUND=${BRAE_TD_SBOUND:-$([ "$BOUND" = report ] && echo report || echo 1e-8)}
PREMISE=1e-6
[ -x "$PBIN" ] || { echo "SKIP: no brae_pimpleFoam at $PBIN"; exit 77; }
[ -x "$SBIN" ] || { echo "SKIP: no brae at $SBIN"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: real OpenFOAM not available"; exit 77; }
set --
set +u
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
# brae in OpenFOAM's sweep order on U and the turbulence fields: ctest sets this for every test (tests/CMakeLists.txt); a
# direct run must too (the tracer keeps OpenFOAM's order whatever it says)
export BRAE_SIMPLE_CASE_SOLVER=1
TUTS="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
SRC="$TUTS/incompressible/simpleFoam/pitzDaily"
[ -d "$SRC" ] || { echo "SKIP: tutorial $SRC not found"; exit 77; }
W=${BRAE_TD_KEEP:-$(mktemp -d)}
[ -n "${BRAE_TD_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
echo "tracer_default_vs_openfoam: the default path's scalarTransport on pitzDaily, pimpleFoam and simpleFoam"

rm -rf "$W/mesh"
cp -r "$SRC" "$W/mesh" || exit 1
rm -rf "$W/mesh"/[1-9]* "$W/mesh"/postProcessing "$W/mesh"/log.*
( cd "$W/mesh" && blockMesh > log.blockMesh 2>&1 ) || { echo "SKIP: blockMesh did not run here"; exit 77; }

# stage <dest> <app: pimple | simple> <arm> <endTime> <writeInterval>
stage()
{
    rm -rf "$1"
    cp -r "$W/mesh" "$1"
    rm -f "$1"/log.*
    APP="$2" ARM="$3" N="$4" WI="$5" DT="$DT" python3 - "$1" << 'PY'
import os
import re
import sys
d = sys.argv[1]
app, arm, n, wi = os.environ['APP'], os.environ['ARM'], os.environ['N'], os.environ['WI']
pimple = app == 'pimple'

def put(rel, text):
    open(os.path.join(d, rel), 'w').write(text)

head = 'FoamFile\n{\n    version 2.0;\n    format ascii;\n    class %s;\n    object %s;\n}\n'
put('0/s', head % ('volScalarField', 's') + '''dimensions [0 0 0 0 0 0 0];
internalField uniform 0.5;
boundaryField
{
    inlet { type fixedValue; value uniform 1; }
    outlet { type inletOutlet; inletValue uniform 0; value uniform 0; }
    upperWall { type zeroGradient; }
    lowerWall { type zeroGradient; }
    frontAndBack { type empty; }
}
''')
if pimple:
    for f in ('k', 'epsilon', 'nut', 'nuTilda', 'omega'):
        p = os.path.join(d, '0', f)
        if os.path.exists(p):
            os.remove(p)
    put('constant/turbulenceProperties', head % ('dictionary', 'turbulenceProperties') + 'simulationType laminar;\n')

# the object
fo = ['type scalarTransport;', 'libs (solverFunctionObjects);', 'writeControl writeTime;', 'field s;', 'D 1e-3;']
if arm == 'T2':
    fo += ['nCorr 1;', 'tolerance 1e-30;']
p = os.path.join(d, 'system/controlDict')
s = open(p).read()
s = re.sub(r'functions\s*\{.*?\n\}', '', s, flags=re.S)
s = re.sub(r'\n#include[^\n]*', '\n', s)
ctl = dict(application='pimpleFoam' if pimple else 'simpleFoam', startFrom='latestTime', stopAt='endTime', endTime=n,
           deltaT=os.environ['DT'] if pimple else '1', writeControl='timeStep', writeInterval=wi, purgeWrite='0',
           writeFormat='ascii', writePrecision='17', writeCompression='off', timeFormat='general', timePrecision='8',
           runTimeModifiable='false')
for k, v in ctl.items():
    if re.search(r'^%s\s+' % k, s, re.M):
        s = re.sub(r'^%s\s+.*' % k, '%-15s %s;' % (k, v), s, flags=re.M)
    else:
        s += '\n%-15s %s;\n' % (k, v)
s += '\nfunctions\n{\n    s1\n    {\n' + ''.join('        %s\n' % x for x in fo) + '    }\n}\n'
put('system/controlDict', s)

# schemes
p = os.path.join(d, 'system/fvSchemes')
f = open(p).read()
ddt = {'B1': 'backward', 'C1': 'CrankNicolson 0.9', 'R1': 'CrankNicolson 0.9'}.get(arm, 'Euler') if pimple else 'steadyState'
f = re.sub(r'(ddtSchemes\s*\{\s*default\s+)[^;]+;', r'\g<1>%s;' % ddt, f)
if pimple:
    f = re.sub(r'div\(phi,U\)\s+[^;]+;', 'div(phi,U)      Gauss linearUpwind grad(U);', f)
f, k = re.subn(r'(divSchemes\s*\{)', r'\g<1>\n    div(phi,s)      %sGauss limitedLinear 1;' % ('' if pimple else 'bounded '), f)
assert k == 1, 'divSchemes'
gs = 'Gauss linear' if arm == 'T1gauss' else 'leastSquares'
f, k = re.subn(r'(gradSchemes\s*\{)', r'\g<1>\n    grad(s)         %s;' % gs, f)
assert k == 1, 'gradSchemes'
put('system/fvSchemes', f)

# solvers
sEntry = {
    'T3': 'solver smoothSolver; smoother GaussSeidel; nSweeps 2; tolerance 1e-30; relTol 0; maxIter 4;',
    'T4': 'solver PBiCGStab; preconditioner DILU; tolerance 1e-14; relTol 0; maxIter 1000;',
}.get(arm, 'solver smoothSolver; smoother symGaussSeidel; tolerance 1e-14; relTol 0; maxIter 100000;')
p = os.path.join(d, 'system/fvSolution')
if pimple:
    v = head % ('dictionary', 'fvSolution') + '''solvers
{
    "(p|pFinal)" { solver PCG; preconditioner DIC; tolerance 1e-14; relTol 0; }
    "(U|UFinal)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-14; relTol 0; maxIter 100000; }
    s { %s }
}
PIMPLE
{
    nOuterCorrectors 1;
    nCorrectors 2;
    nNonOrthogonalCorrectors 0;
}
''' % sEntry
    if arm == 'T2':
        v += 'relaxationFactors\n{\n    equations\n    {\n        s 0.7;\n    }\n}\n'
    put('system/fvSolution', v)
else:
    v = open(p).read()
    v = re.sub(r'\btolerance\s+[0-9.eE+-]+\s*;', 'tolerance 1e-14;', v)
    v = re.sub(r'\brelTol\s+[0-9.eE+-]+\s*;', 'relTol 0;', v)
    v = re.sub(r'residualControl\s*\{[^}]*\}', '', v)
    v, k = re.subn(r'(solvers\s*\{)', r'\g<1>\n    s { %s }' % sEntry, v)
    assert k == 1, 'solvers'
    put('system/fvSolution', v)
PY
}

le() { python3 -c "import sys; sys.exit(0 if float('$1') <= float('$2') else 1)"; }
gt() { python3 -c "import sys; sys.exit(0 if float('$1') > float('$2') else 1)"; }
# worst <reference case> <other case> <times> <fields...>: "<rel> <time> <field> <entry>"
worst() { python3 "$CMP" "$@" | awk '/^MAX/{print $2, $3, $4, $5}'; }
# the times a case wrote after <start>, comma separated, as the reference names them
after() { ( cd "$1" && ls -d [0-9]* 2>/dev/null | python3 -c "import sys; print(','.join(sorted((t for t in sys.stdin.read().split() if float(t) > float('$2')), key=float)))" ); }

# OpenFOAM develops the state; every arm restarts from what it wrote
ofdev() # ofdev <dest> <app> <arm> <endTime> <steps> <solver>: one write, at the end
{
    stage "$1" "$2" "$3" "$4" "$5"
    ( cd "$1" && "$6" > log 2>&1 )
    [ -f "$1/$4/s" ] || { echo "SKIP: OpenFOAM ($6, $3) did not write s at $4 here"; tail -3 "$1/log"; exit 77; }
    grep -q nonuniform "$1/$4/s" || { echo "FAIL: the restart state's s is uniform -- the protocol cannot discriminate"; exit 1; }
}
PEND=$(python3 -c "print('%g' % ($DEV * $DT))")
PLAST=$(python3 -c "print('%g' % (($DEV + 3) * $DT))")
ofdev "$W/dev-E" pimple T1 "$PEND" "$DEV" pimpleFoam
ofdev "$W/dev-B" pimple B1 "$PEND" "$DEV" pimpleFoam
ofdev "$W/dev-C" pimple C1 "$PEND" "$DEV" pimpleFoam
ofdev "$W/dev-S" simple S1 20 20 simpleFoam
# restart <dest> <app> <arm> <dev case> <devEnd> <last>
restart() { stage "$1" "$2" "$3" "$6" 1; rm -rf "$1/0"; cp -r "$4/$5" "$1/$5"; }
devof() { case "$1" in B1) echo "$W/dev-B" ;; C1|R1) echo "$W/dev-C" ;; *) echo "$W/dev-E" ;; esac; }
for a in T1 T2 T3 T4 T1gauss B1 C1; do
    restart "$W/of-$a" pimple "$a" "$(devof $a)" "$PEND" "$PLAST"
    ( cd "$W/of-$a" && pimpleFoam > log 2>&1 )
    [ -f "$W/of-$a/$PLAST/s" ] || { echo "FAIL: OpenFOAM $a did not reach $PLAST"; tail -5 "$W/of-$a/log"; exit 1; }
done
restart "$W/of-S1" simple S1 "$W/dev-S" 20 23
( cd "$W/of-S1" && simpleFoam > log 2>&1 )
[ -f "$W/of-S1/23/s" ] || { echo "FAIL: OpenFOAM S1 did not reach 23"; tail -5 "$W/of-S1/log"; exit 1; }
PT=$(after "$W/of-T1" "$PEND")
PT2=${PT#*,}   # from the second written time
ST="21,22,23"
ST2="22,23"
echo "  pimpleFoam restarts from $PEND, compared at $PT; simpleFoam from 20, at $ST"

# brrun <case> <binary> [VAR=value ...]: 0 when brae wrote its last time
brrun()
{
    local d=$1 bin=$2 last
    shift 2
    ( cd "$d" && env "$@" "$bin" -case . > log 2>&1 )
    last=$([ "$bin" = "$SBIN" ] && echo 23 || echo "$PLAST")
    [ -f "$d/$last/U" ] && return 0
    echo "     brae in $d did not reach $last"
    grep -v '^brae NOTICE' "$d/log" | tail -3
    return 1
}
judge() # judge <label> <bound> <w>
{
    if [ "$2" = report ]; then
        say "$1: worst entry $3" INFO
    else
        le "${3%% *}" "$2" && say "$1: every entry within $2 (worst $3)" PASS || say "$1: every entry within $2 (worst $3)" FAIL
    fi
}

# ARMS
for a in T1 T2 T3 T4 B1; do
    restart "$W/br-$a" pimple "$a" "$(devof $a)" "$PEND" "$PLAST"
    brrun "$W/br-$a" "$PBIN" || { say "$a: brae did not run" FAIL; continue; }
    judge "$a (U p s at $PT)" "$BOUND" "$(worst "$W/of-$a" "$W/br-$a" "$PT" U p s)"
done
restart "$W/br-S1" simple S1 "$W/dev-S" 20 23
if brrun "$W/br-S1" "$SBIN"; then
    judge "S1 (U p k epsilon nut s at $ST)" "$SBOUND" "$(worst "$W/of-S1" "$W/br-S1" "$ST" U p k epsilon nut s)"
else
    say "S1: brae did not run" FAIL
fi

# PREMISES
for a in T2 T3 T1gauss; do
    w=$(worst "$W/of-T1" "$W/of-$a" "$PT" s)
    gt "${w%% *}" "$PREMISE" && say "premise: OpenFOAM's s under $a differs from T1 ($w)" PASS \
                             || say "premise: OpenFOAM's s under $a differs from T1 ($w)" FAIL
done

# CONTROLS: each on s, a control that did not run or wrote no s to judge being a FAIL
CB=$BOUND
[ "$CB" = report ] && CB=1e-9
for c in T1:WRITE_BEFORE_SOLVE:2 S1:BOUNDARY_ECHO:1 T2:NCORR_AS_SOLVES:1 T2:RELAX_COEFF_KEY:1 T1:SOLVE_TOL_KEY:1 \
         T3:SOLVE_TOL_KEY:1 T1:GRAD_GAUSS:1 T1:INLETOUTLET_STALE:1 S1:WRITE_BEFORE_SOLVE:2 S1:RELAX_COEFF_KEY:1 \
         S1:INLETOUTLET_STALE:1; do
    a=${c%%:*}
    v=${c#*:}
    from=${v#*:}
    v=BRAE_CONTROL_TRACER_${v%%:*}
    d=$W/ctl-$a-${v#BRAE_CONTROL_TRACER_}
    if [ "$a" = S1 ]; then
        restart "$d" simple S1 "$W/dev-S" 20 23
        bin=$SBIN
        times=$([ "$from" = 2 ] && echo "$ST2" || echo "$ST")
    else
        restart "$d" pimple "$a" "$W/dev-E" "$PEND" "$PLAST"
        bin=$PBIN
        times=$([ "$from" = 2 ] && echo "$PT2" || echo "$PT")
    fi
    brrun "$d" "$bin" "$v=1" || { say "control $v=1: $a did not run" FAIL; continue; }
    w=$(worst "$W/of-$a" "$d" "$times" s)
    case "$w" in
        inf*) say "control $v=1: $a wrote no s to judge ($w)" FAIL; continue ;;
    esac
    gt "${w%% *}" "$CB" && say "control $v=1: $a goes red at $times ($w)" PASS \
                        || say "control $v=1: $a goes red at $times ($w)" FAIL
done

# CRANKNICOLSON: the refusal, and its witness
restart "$W/br-R1" pimple R1 "$W/dev-C" "$PEND" "$PLAST"
( cd "$W/br-R1" && "$PBIN" -case . > log 2>&1 )
rc=$?
if [ $rc -ne 0 ] && grep -q "CrankNicolson with a scalarTransport" "$W/br-R1/log" && [ ! -d "$W/br-R1/$PLAST" ]; then
    say "refusal: CrankNicolson with a scalarTransport on pimpleFoam stops at start-up, naming it" PASS
else
    say "refusal: CrankNicolson with a scalarTransport on pimpleFoam stops at start-up, naming it (rc $rc)" FAIL
fi
restart "$W/br-C1" pimple C1 "$W/dev-C" "$PEND" "$PLAST"
if brrun "$W/br-C1" "$PBIN" BRAE_CONTROL_TRACER_CN_UNREFUSED=1; then
    wf=$(worst "$W/of-C1" "$W/br-C1" "$PT" U p)
    ws=$(worst "$W/of-C1" "$W/br-C1" "$PT" s)
    if [ "$BOUND" = report ]; then
        say "witness C1 (CrankNicolson, refusal lifted): U p $wf; s $ws" INFO
    else
        le "${wf%% *}" "$BOUND" && gt "${ws%% *}" "$CB" \
            && say "witness: CrankNicolson's U and p hold ($wf) and its tracer goes red ($ws)" PASS \
            || say "witness: CrankNicolson's U and p hold ($wf) and its tracer goes red ($ws)" FAIL
    fi
else
    say "witness C1: brae did not run" FAIL
fi

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
