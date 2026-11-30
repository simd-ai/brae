#!/usr/bin/env bash
# scalarTransport on the rhoSimpleFoam OF-mirror arms under `ddtSchemes default Euler`, against OpenFOAM v2412.
#
# WHAT IT HOLDS. OpenFOAM's scalarTransport on a mass flux solves fvm::ddt(rho, s) + fvm::div(phi, s) -
# fvm::laplacian(D, s) (scalarTransport.C:315-332), nCorr + 1 times (`i <= nCorr_`, default nCorr_(0)), stopping once a
# solve's initial residual is below the object's `tolerance` (default 1). Under Euler the ddt is rDeltaT*rho*V on the
# diagonal and rDeltaT*rho.oldTime()*s.oldTime()*V on the source (EulerDdtScheme.C:437-470), its scheme looked up as
# `ddt(rho,tracer0)`. The field is NO_WRITE (:66-67): the object's write() writes it into the time it ran at, right after
# that execute (:379-389). The mirror arms
#   (a) wrote it beside the solved fields, before the object had run: every intermediate time held the previous
#       iteration's solve, and the first time after a restart held none;
#   (b) dropped the ddt;
#   (c) read nCorr as the number of solves (default 1): an explicit `nCorr 1` solved once where OpenFOAM solves twice;
#   (d) took Gauss linear for grad(tracer0), which limitedLinear's limiter (LimitedScheme.C:54) and the corrected
#       laplacian (correctedSnGrad.C:52-55) take under the case's entry: gasMixing's `default leastSquares`;
#   (e) never switched tracer0's inletOutlet on the flux, which OpenFOAM's updateCoeffs does at every assembly
#       (valueFraction = neg(phi), inletOutletFvPatchField.C:114-127, from fvMatrix.C:396): the host arm never told the
#       patch, so it kept the value it was read with; the CUDA arm held inletValue on an outflow face;
#   (f) on the CUDA arm, solved under the entry's tolerance and relTol alone: maxIter at kUnreadEntryMaxIter, no
#       minIter, one sweep between residual checks where smoothSolver takes nSweeps (smoothSolver.C:78), symGaussSeidel
#       whatever the smoother, and Jacobi whatever a Krylov entry's preconditioner.
#
# THE CASE. compressible/rhoSimpleFoam/gasMixing/injectorPipe, the one rhoSimpleFoam tutorial that ships Euler and a
# tracer (tracer0, D 0.001, `Gauss limitedLinear 1`), meshed by its own Allrun.pre. Its scalarTransport object is
# kept as the tutorial writes it (system/scalarTransport, inlined); its abort and sampling objects are dropped. Every
# linear solver is tightened to 1e-14 relTol 0, and BOTH codes restart from OpenFOAM's own iteration DEV, the protocol
# of tests/rho_gasmixing_vs_openfoam.sh (whose header says why: limitedLinear's 0/0 branch from rest, and
# rho.oldTime()'s first-use rule).
#
# ARMS, host and CUDA, iterations DEV+1..LAST, every field (U p T k epsilon nut tracer0) by relative L2 within BOUND:
#   T1  the tutorial's tracer
#   T2  the same with `nCorr 1; tolerance 1e-30;`: OpenFOAM solves the tracer twice an iteration
#   T4  T1 with tracer0's own solver entry, symGaussSeidel, relTol 0, no `tolerance`: lduMatrix::solver's default 1e-6
#       (lduMatrix.C:45) stops it, where the mirror read 1e-8. The CUDA arm runs the entry's smoother in OpenFOAM's order
#       and is held; the host arm runs PBiCGStab on it (its notice says so) and is reported
# THE DEVELOPED STATE. (e) cannot show from iteration 5: tracer0 is ~1e-27 at the outlet by 8. And a restart from a
# uniform tracer cannot judge it: limitedLinear's weights on a near-uniform field are decided by round-off. So OpenFOAM
# runs the tutorial's own solver entries to DEV2, by when tracer0 has crossed the pipe and leaves through the outlet
# (asserted as a premise), and OpenFOAM and both codes restart from there to LAST2, every solve tightened but the
# tracer0 entry T6-T8 stage. Held: every field as above, and tracer0 entry by entry (pimple_entry_compare.py: the
# internal field and each patch's written value, each on its own scale), at DEV2+1..LAST2, within DBOUND:
#   T5  T1's staging, both arms
#   T6  tracer0's entry as the tutorial ships it (symGaussSeidel, nSweeps 2, tolerance 1e-6, relTol 0.1, minIter 1)
#   T7  GaussSeidel, nSweeps 2, maxIter 4, relTol 0: the smoother and the cap
#   T8  PBiCGStab with DILU, relTol 0.1: the preconditioner
#   T6-T8 hold the CUDA arm; the host arm runs PBiCGStab on their entries under its notice and is reported.
# PREMISES (OpenFOAM against itself): `ddt(tracer0) steadyState` moves tracer0 off T1's; T2's tracer0 is off T1's;
# T6's, T7's and T8's tracer0 are each off T5's. At DEV2 tracer0 is above 1e-2 on the outlet and leaves through it.
# CONTROLS, each on tracer0, both arms, a control that writes no tracer0 to judge being a FAIL:
#   BRAE_CONTROL_TRACER_WRITE_BEFORE_SOLVE=1 (a, as before) red on T1 at DEV+2..LAST, where both codes write the field;
#   BRAE_CONTROL_TRACER_DDT_IGNORED=1 (b, as before) red on T1;
#   BRAE_CONTROL_TRACER_NCORR_AS_SOLVES=1 (c, as before) red on T2;
#   BRAE_CONTROL_TRACER_GRAD_GAUSS=1 (d, as before) red on T1;
#   BRAE_CONTROL_TRACER_TOL_DEFAULT_OLD=1 (the 1e-8 default, as before) red on T4, the CUDA arm;
#   BRAE_CONTROL_TRACER_INLETOUTLET_STALE=1 (e, as before) red on T5, both arms, entry by entry;
#   BRAE_CONTROL_TRACER_MIRROR_SOLVE_OLD=1 (f, as before) red on T6, T7 and T8, the CUDA arm, entry by entry.
# MEASURED (Arrhenius, one GH200, OpenFOAM v2412 serial, 2026-11-28, jobs 5877691, 5877983), worst field at 6-8:
#   develop ca5451a5: no tracer0 at 6; tracer0 at 7 and 8, T1 1.3e-01 and 1.2e-03, T2 3.3e-01 and 2.8e-01, both arms
#   this change: T1 1.8e-11 host, 1.5e-11 CUDA (U at 8; tracer0 2.1e-12, 1.9e-12); T2 the same fields, tracer0 7.8e-12,
#   2.6e-12. So BOUND 1e-10, the bound tests/rho_gasmixing_vs_openfoam.sh holds the same protocol to.
#   controls: write 1.3e-01 (at 7), ddt 2.4e-06, nCorr 2.8e-01, gradient 1.2e-03; premises 2.4e-06 (the ddt) and 3.3e-01.
#   T4 (job 5883716): develop's CUDA arm 2.5e-05 (tracer0 at 7, its 1e-8 default), this change 1.5e-11 (U at 8); the host arm,
#   PBiCGStab on the entry, 2.8e-05, reported. Premise (the default tolerance against 1e-14) 2.5e-05; control 2.5e-05.
#   THE DEVELOPED ARMS (jobs 5887509, 5887672), at 151-153; tracer0's worst entry, then the worst field:
#     develop a0e5067c: T5 host 1.7e-01 (outlet), field 5.7e-05; T5 CUDA 1.0 (outlet, inletValue held), field 2.9e-02.
#       T6/T7/T8 CUDA 1.0 each (outlet), fields 2.9e-02, 3.1e-02, 2.7e-02
#     this change: T5 host 2.2e-09 (outlet at 152, its own scale 0.06), field 1.9e-10 (U); T5 CUDA 3.9e-10 (internal),
#       field 9.1e-11; T6 2.7e-10, T7 5.8e-10, T8 5.3e-10 CUDA (internal), fields 7.2e-11 (U). Host arm, reported:
#       T6 7.4e-02, T7 7.1e-02 (PBiCGStab for a smoothSolver entry), T8 6.5e-10
#     the flow itself is the floor here: U's worst entry at 153 is 1.2e-08 host, 4.2e-09 CUDA (rel L2 1.9e-10 and 7.2e-11,
#       against 1.8e-11 and 1.5e-11 at iteration 8), and tracer0 rides on it. So DBOUND 1e-8, 4.5 times the worst tracer0
#       entry and below U's own
#     premises: outlet tracer0 5.5e-02 at 150, all 461 faces outflow; T6 1.0e-02, T7 1.1e-02, T8 1.1e-02 off T5
#     controls: inletOutlet stale 1.7e-01 host, 1.0 CUDA; MIRROR_SOLVE_OLD T6 7.5e-02, T7 7.1e-02, T8 6.3e-02
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BRAE="${BRAE_BIN:-$ROOT/build/brae_rhoSimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
DEV=5
LAST=8
DEV2=150
LAST2=153
BOUND=${BRAE_TT_BOUND:-1e-10}
DBOUND=${BRAE_TT_DBOUND:-1e-8}   # the developed arms' (T5-T8): see MEASURED
PREMISE=1e-6
[ -x "$BRAE" ] || { echo "SKIP: no brae binary at $BRAE"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: real OpenFOAM not available"; exit 77; }
set --
set +u
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v rhoSimpleFoam > /dev/null 2>&1 || { echo "SKIP: rhoSimpleFoam not on PATH"; exit 77; }
TUTS="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
SRC="$TUTS/compressible/rhoSimpleFoam/gasMixing/injectorPipe"
[ -d "$SRC" ] || { echo "SKIP: tutorial $SRC not found"; exit 77; }
W=${BRAE_TT_KEEP:-$(mktemp -d)}
[ -n "${BRAE_TT_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-96s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
le() { python3 -c "import sys; sys.exit(0 if float('$1') <= float('$2') else 1)"; }
gt() { python3 -c "import sys; sys.exit(0 if float('$1') > float('$2') else 1)"; }
echo "rho_tracer_ddt_vs_openfoam: gasMixing/injectorPipe's tracer under Euler, restarted from OpenFOAM's iteration $DEV"

# the tutorial's own meshing; snappyHexMesh runs in parallel and is reconstructed to serial
rm -rf "$W/mesh"
cp -r "$SRC" "$W/mesh" || exit 1
( cd "$W/mesh" && ./Allrun.pre > log.pre 2>&1 ) || { echo "SKIP: the tutorial's own meshing did not run here"; exit 77; }
if [ -d "$W/mesh/processor0/constant/polyMesh" ]; then
    ( cd "$W/mesh" && reconstructParMesh -constant > log.rpm 2>&1 && rm -rf processor* )
fi
[ -f "$W/mesh/constant/polyMesh/owner" ] || { echo "SKIP: no mesh produced"; exit 77; }

# stage <dest> <endTime> <arm>
stage()
{
    rm -rf "$1"
    cp -r "$W/mesh" "$1"
    rm -rf "$1"/0 "$1"/[1-9]* "$1"/processor* "$1"/log.* "$1"/postProcessing "$1"/dynamicCode
    cp -r "$1/0.orig" "$1/0"
    N="$2" ARM="$3" python3 - "$1" << 'PY'
import os
import re
import sys
d = sys.argv[1]
arm = os.environ['ARM']
p = os.path.join(d, 'system/controlDict')
s = open(p).read()
for k, v in (('startFrom', 'latestTime'), ('endTime', os.environ['N']),
             ('writeInterval', os.environ['N'] if arm == 'long' else '1'), ('writeFormat', 'ascii'),
             ('writePrecision', '15'), ('writeCompression', 'off')):
    if re.search(r'^%s\s+' % k, s, re.M):
        s = re.sub(r'^%s\s+.*' % k, '%-15s %s;' % (k, v), s, flags=re.M)
    else:
        s += '\n%-15s %s;\n' % (k, v)
# the tutorial's own scalarTransport object, inlined; abort and sampling dropped
t = open(os.path.join(d, 'system/scalarTransport')).read()
m = re.search(r'\ntracer0\s*\{.*?\n\}', t, re.S)
assert m, 'system/scalarTransport has no tracer0 block'
obj = m.group(0).strip()
if arm == 'T2':
    obj = obj[:-1].rstrip() + '\n    nCorr           1;\n    tolerance       1e-30;\n}'
obj = '\n'.join('    ' + line for line in obj.split('\n'))
s, n = re.subn(r'functions\s*\{.*?\n\}', 'functions\n{\n' + obj + '\n}', s, flags=re.S)
assert n == 1, 'functions'
open(p, 'w').write(s)
p = os.path.join(d, 'system/fvSolution')
s = open(p).read()
if arm != 'long':   # `long` keeps the tutorial's own entries: it only develops the state the arms restart from
    s = re.sub(r'\btolerance\s+[0-9.eE+-]+\s*;', 'tolerance 1e-14;', s)
    s = re.sub(r'\brelTol\s+[0-9.eE+-]+\s*;', 'relTol 0;', s)
s = re.sub(r'residualControl\s*\{[^}]*\}', '', s)
# tracer0's own entry, ahead of the tightened "(U|k|epsilon|tracer0)" (an exact key wins over a pattern): T4 the
# default tolerance; T6 the tutorial's own entry as it ships; T7 a capped GaussSeidel; T8 a DILU Krylov stopped by relTol
own = {'T4': 'solver smoothSolver; smoother symGaussSeidel; relTol 0; maxIter 10000;',
       'T6': 'solver smoothSolver; smoother symGaussSeidel; nSweeps 2; tolerance 1e-06; relTol 0.1; minIter 1;',
       'T7': 'solver smoothSolver; smoother GaussSeidel; nSweeps 2; tolerance 1e-14; relTol 0; maxIter 4;',
       'T8': 'solver PBiCGStab; preconditioner DILU; tolerance 1e-14; relTol 0.1;'}.get(arm)
if own:
    s, n = re.subn(r'(solvers\s*\{)', r'\g<1>\n    tracer0 { ' + own + ' }', s, count=1)
    assert n == 1, 'solvers'
open(p, 'w').write(s)
if arm == 'T1steady':
    p = os.path.join(d, 'system/fvSchemes')
    f = open(p).read()
    f, n = re.subn(r'(ddtSchemes\s*\{\s*default\s+Euler;)', r'\g<1>\n    ddt(rho,tracer0) steadyState;', f)
    assert n == 1, 'ddtSchemes'
    open(p, 'w').write(f)
PY
}

# OpenFOAM develops the field to DEV; both codes restart from its written state
stage "$W/dev" "$DEV" T1
( cd "$W/dev" && rhoSimpleFoam > log 2>&1 )
[ -f "$W/dev/$DEV/tracer0" ] || { echo "SKIP: OpenFOAM did not write tracer0 at $DEV here"; tail -3 "$W/dev/log"; exit 77; }
grep -q nonuniform "$W/dev/$DEV/tracer0" && grep -q nonuniform "$W/dev/$DEV/k" \
    || { echo "FAIL: the restart state is uniform -- this protocol cannot discriminate"; exit 1; }
restart() { stage "$1" "$LAST" "$2"; rm -rf "$1/0"; cp -r "$W/dev/$DEV" "$1/$DEV"; }
ofrun() { ( cd "$1" && rhoSimpleFoam > log 2>&1 ); [ -f "$1/${RUNLAST:-$LAST}/tracer0" ] || { echo "FAIL: OpenFOAM in $1"; tail -5 "$1/log"; exit 1; }; }
for a in T1 T2 T4 T1steady; do
    restart "$W/of-$a" "$a"
    ofrun "$W/of-$a"
done

# THE DEVELOPED STATE (T5-T8): OpenFOAM runs the tutorial's own solver entries to DEV2, by when tracer0 has crossed the
# pipe and leaves through the outlet; OpenFOAM and both codes restart from there to LAST2
stage "$W/dev2" "$DEV2" long
( cd "$W/dev2" && rhoSimpleFoam > log 2>&1 )
[ -f "$W/dev2/$DEV2/tracer0" ] || { echo "FAIL: OpenFOAM did not write tracer0 at $DEV2"; tail -3 "$W/dev2/log"; exit 1; }
# its premise, as numbers: tracer0 on the outlet patch, and how many of its faces carry the flux out
read -r omax nout nfaces <<< "$(python3 - "$W/dev2/$DEV2" << 'OUTLET'
import re
import sys
d = sys.argv[1]
def patch(f, name):
    s = open('%s/%s' % (d, f)).read()
    s = s[s.find('boundaryField'):]
    m = re.search(r'\n\s*%s\s*\{(.*?)\n\s*\}' % name, s, re.S)
    v = re.search(r'value\s+nonuniform\s+List<scalar>\s*\d+\s*\((.*?)\)\s*;', m.group(1), re.S)
    return [float(x) for x in v.group(1).split()]
s = patch('tracer0', 'outlet')
ph = patch('phi', 'outlet')
print('%.3e %d %d' % (max(s), sum(1 for x in ph if x > 0), len(ph)))
OUTLET
)"
gt "${omax:-0}" 1e-2 && [ "${nout:-0}" -gt 0 ] \
    && say "premise: at $DEV2 tracer0 reaches the outlet (max $omax) and leaves through $nout of its $nfaces faces" PASS \
    || say "premise: at $DEV2 tracer0 reaches the outlet (max ${omax:-none}) and leaves through ${nout:-0} of its ${nfaces:-0} faces" FAIL
restart2() { stage "$1" "$LAST2" "$2"; rm -rf "$1/0"; cp -r "$W/dev2/$DEV2" "$1/$DEV2"; }
for a in T5 T6 T7 T8; do
    restart2 "$W/of-$a" "$a"
    RUNLAST=$LAST2 ofrun "$W/of-$a"
done

# worst <brae case> <OpenFOAM case> [fields]: the worst field by relative L2 over FIRST..LAST (FIRST defaults to DEV+1),
# "<rel> <field> <it>"; "inf <field> <it> (missing)" when either code did not write it
worst()
{
    FIRST="${FIRST:-$((DEV + 1))}" LAST="$LAST" FIELDS="${3:-U p T k epsilon nut tracer0}" python3 - "$1" "$2" << 'PY'
import math
import os
import re
import sys
b, o = sys.argv[1:3]
first, last = int(os.environ['FIRST']), int(os.environ['LAST'])
def rd(path):
    s = open(path).read()
    m = re.search(r'internalField\s+nonuniform[^(]*\((.*?)\)\s*;\s*\n\s*boundaryField', s, re.S)
    if m:
        return [float(x) for x in m.group(1).replace('(', ' ').replace(')', ' ').split()], 'n'
    m = re.search(r'internalField\s+uniform\s+\(?([^;)]+)\)?;', s)
    return ([float(x) for x in m.group(1).split()], 'u') if m else (None, None)
best = (-1.0, 'none', 0)
for it in range(first, last + 1):
    for f in os.environ['FIELDS'].split():
        pb, po = '%s/%d/%s' % (b, it, f), '%s/%d/%s' % (o, it, f)
        if not (os.path.exists(pb) and os.path.exists(po)):
            print('inf %s %d (missing)' % (f, it))
            sys.exit(0)
        a, ka = rd(pb)
        c, kc = rd(po)
        if kc == 'u':
            c = c * (len(a) // len(c))
        if ka == 'u':
            a = a * (len(c) // len(a))
        den = math.sqrt(sum(y * y for y in c))
        if len(a) != len(c) or den == 0.0:
            print('inf %s %d (length or zero oracle)' % (f, it))
            sys.exit(0)
        e = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, c))) / den
        if e > best[0]:
            best = (e, f, it)
print('%.3e %s %d' % best)
PY
}
brrun()   # brrun <case> <arm: 1 | cuda> [VAR=value ...]
{
    local d=$1 mode=$2
    shift 2
    ( cd "$d" && env BRAE_RHOSIMPLEFOAM_MIRROR="$mode" "$@" "$BRAE" -case . > log 2>&1 )
    [ -f "$d/${RUNLAST:-$LAST}/tracer0" ] && return 0
    echo "     brae ($mode) in $d did not reach ${RUNLAST:-$LAST}"
    grep -v '^brae NOTICE' "$d/log" | tail -3
    return 1
}

for a in T1 T2 T4; do
    for mode in 1 cuda; do
        lab=$([ $mode = 1 ] && echo host || echo CUDA)
        restart "$W/br-$a-$lab" "$a"
        brrun "$W/br-$a-$lab" "$mode"
        w=$(worst "$W/br-$a-$lab" "$W/of-$a")
        wt=$(worst "$W/br-$a-$lab" "$W/of-$a" tracer0)
        if [ "$BOUND" = report ] || [ "$a$lab" = T4host ]; then
            say "$a $lab: worst field $w; tracer0 $wt" INFO
        else
            le "${w%% *}" "$BOUND" && say "$a $lab: every field at $((DEV + 1))-$LAST within $BOUND (worst $w)" PASS \
                                   || say "$a $lab: every field at $((DEV + 1))-$LAST within $BOUND (worst $w)" FAIL
        fi
    done
done

# the developed arms: every field by the measure above, and tracer0 entry by entry (the internal field and each patch's
# written value, each on its own scale: pimple_entry_compare.py), at DEV2+1..LAST2. T5 on both arms; T6-T8 on the CUDA
# arm, the host arm running PBiCGStab on their entries under its notice and reported
TL2=$((DEV2 + 1)),$((DEV2 + 2)),$LAST2
entry() { python3 "$CMP" "$2" "$1" "$TL2" tracer0 | awk '/^MAX/{print $2, $3, $4, $5}'; }
for a in T5 T6 T7 T8; do
    for mode in 1 cuda; do
        lab=$([ $mode = 1 ] && echo host || echo CUDA)
        restart2 "$W/br-$a-$lab" "$a"
        RUNLAST=$LAST2 brrun "$W/br-$a-$lab" "$mode" || { say "$a $lab: brae did not run" FAIL; continue; }
        w=$(FIRST=$((DEV2 + 1)) LAST=$LAST2 worst "$W/br-$a-$lab" "$W/of-$a")
        e=$(entry "$W/br-$a-$lab" "$W/of-$a")
        if [ "$BOUND" = report ] || { [ $mode = 1 ] && [ $a != T5 ]; }; then
            say "$a $lab: worst field $w; tracer0's worst entry $e" INFO
        else
            le "${w%% *}" "$DBOUND" && le "${e%% *}" "$DBOUND" \
                && say "$a $lab: every field and tracer0's every entry at $TL2 within $DBOUND (worst $w; entry $e)" PASS \
                || say "$a $lab: every field and tracer0's every entry at $TL2 within $DBOUND (worst $w; entry $e)" FAIL
        fi
    done
done

# PREMISES
w=$(worst "$W/of-T1steady" "$W/of-T1" tracer0)
gt "${w%% *}" "$PREMISE" && say "premise: OpenFOAM's tracer0 under ddt(rho,tracer0) steadyState differs from Euler ($w)" PASS \
                         || say "premise: OpenFOAM's tracer0 under ddt(rho,tracer0) steadyState differs from Euler ($w)" FAIL
w=$(worst "$W/of-T2" "$W/of-T1" tracer0)
gt "${w%% *}" "$PREMISE" && say "premise: OpenFOAM's tracer0 with nCorr 1 differs from nCorr 0 ($w)" PASS \
                         || say "premise: OpenFOAM's tracer0 with nCorr 1 differs from nCorr 0 ($w)" FAIL
w=$(worst "$W/of-T4" "$W/of-T1" tracer0)
gt "${w%% *}" 1e-9 && say "premise: OpenFOAM's tracer0 under the default tolerance differs from 1e-14 ($w)" PASS \
                   || say "premise: OpenFOAM's tracer0 under the default tolerance differs from 1e-14 ($w)" FAIL

for a in T6 T7 T8; do
    w=$(FIRST=$((DEV2 + 1)) LAST=$LAST2 worst "$W/of-$a" "$W/of-T5" tracer0)
    gt "${w%% *}" 1e-9 && say "premise: OpenFOAM's tracer0 under $a's entry differs from the tightened T5 ($w)" PASS \
                       || say "premise: OpenFOAM's tracer0 under $a's entry differs from the tightened T5 ($w)" FAIL
done

# CONTROLS
CB=$BOUND
[ "$CB" = report ] && CB=1e-9
# each control on tracer0 over the iterations it is judged at: the write control from DEV+2, where both codes write
# the field (its red is the previous iteration's solve, not the missing first directory)
for c in T1:BRAE_CONTROL_TRACER_DDT_IGNORED:$((DEV + 1)) T2:BRAE_CONTROL_TRACER_NCORR_AS_SOLVES:$((DEV + 1)) \
         T1:BRAE_CONTROL_TRACER_WRITE_BEFORE_SOLVE:$((DEV + 2)) T1:BRAE_CONTROL_TRACER_GRAD_GAUSS:$((DEV + 1)) \
         T4:BRAE_CONTROL_TRACER_TOL_DEFAULT_OLD:$((DEV + 1)):cuda; do
    a=${c%%:*}
    v=${c#*:}
    first=${v#*:}
    v=${v%%:*}
    modes="1 cuda"
    case "$first" in
        *:cuda) modes=cuda; first=${first%:cuda} ;;
    esac
    for mode in $modes; do
        lab=$([ $mode = 1 ] && echo host || echo CUDA)
        cd_=$W/ctl-$a-$lab-${v##*_}
        restart "$cd_" "$a"
        # a control run that did not finish proves nothing: it is a FAIL, not a red
        brrun "$cd_" "$mode" "$v=1" || { say "control $v=1: $a $lab did not run" FAIL; continue; }
        w=$(FIRST=$first worst "$cd_" "$W/of-$a" tracer0)
        case "$w" in
            *missing*) say "control $v=1: $a $lab wrote no tracer0 to judge ($w)" FAIL; continue ;;
        esac
        gt "${w%% *}" "$CB" && say "control $v=1: $a $lab goes red ($w)" PASS \
                            || say "control $v=1: $a $lab goes red ($w)" FAIL
    done
done

# the developed arms' controls, on tracer0 entry by entry, red above the developed arms' bound
DCB=$DBOUND
[ "$BOUND" = report ] && DCB=1e-8
for c in T5:BRAE_CONTROL_TRACER_INLETOUTLET_STALE:both T6:BRAE_CONTROL_TRACER_MIRROR_SOLVE_OLD:cuda \
         T7:BRAE_CONTROL_TRACER_MIRROR_SOLVE_OLD:cuda T8:BRAE_CONTROL_TRACER_MIRROR_SOLVE_OLD:cuda; do
    a=${c%%:*}
    v=${c#*:}
    v=${v%%:*}
    modes=$([ "${c##*:}" = both ] && echo "1 cuda" || echo cuda)
    for mode in $modes; do
        lab=$([ $mode = 1 ] && echo host || echo CUDA)
        cd_=$W/ctl-$a-$lab-${v##*_}
        restart2 "$cd_" "$a"
        RUNLAST=$LAST2 brrun "$cd_" "$mode" "$v=1" || { say "control $v=1: $a $lab did not run" FAIL; continue; }
        e=$(entry "$cd_" "$W/of-$a")
        gt "${e%% *}" "$DCB" && say "control $v=1: $a $lab goes red ($e)" PASS \
                             || say "control $v=1: $a $lab goes red ($e)" FAIL
    done
done

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
