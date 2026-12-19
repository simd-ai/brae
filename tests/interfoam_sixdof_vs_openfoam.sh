#!/usr/bin/env bash
# brae's interFoam with a sixDoF body against REAL OpenFOAM v2412: the body the fluid moves, the mesh it carries, and
# the state it writes and reads back.
#
# THE ORACLE is OpenFOAM run SERIALLY for ten fixed steps, written every step at precision 18; the RESTART arms are
# each code started again from its own write at 0.025 (half way), with OpenFOAM's restart the oracle of brae's (the
# user's decision of 2026-12-18).
#
# THE FIXTURE is RAS/floatingObject, meshed as its Allrun meshes it, staged by tests/sixdof_e2e_stage.py (which says what
# and why: the inertia and mass as literal values in place of #codeStream, Euler, converged pressure solves). Its forms:
#   solver     sixDoFRigidBodyMotion (the tutorial's constant/dynamicMeshDict.sixDoF): the body integrated from the
#              pressure and shear on floatingObject, the mesh blended by the cosine scale between innerDistance and
#              outerDistance; uniform/sixDoFRigidBodyMotionState written at every step
#   patch      displacementLaplacian with the body as floatingObject's sixDoFRigidBodyDisplacement condition: the motion
#              and its state written in pointDisplacement's own patch entry
#   uncoupled  the same with uncoupledSixDoFRigidBodyDisplacement: the body under gravity alone
# motionScale, the solver's blend, is written into the start time at construction (sixDoFRigidBodyMotionSolver.C:148),
# so a straight run's 0 and a restart's 0.025 hold one each.
# Every written file is compared by tools/foam_time_compare.py: structure exactly, values within BOUND of the file's
# largest. The points (polyMesh/points), the point and cell displacement, meshPhi and Uf are among them: the mesh motion.
#
# PREMISE: the body moves -- its centre of rotation leaves its start by more than 1e-6 m and a field leaves the frozen
# body's by more than 1e-5 of its scale. CONTROLS (each must miss OpenFOAM by more than 1e3 x BOUND):
#   BRAE_CONTROL_SIXDOF_FROZEN=1      the body never updated
#   BRAE_CONTROL_SIXDOF_NO_MOMENT=1   the body handed the force without the moment
#   BRAE_CONTROL_START_MESHPHI_UNREAD=1 (restart arms) the start's meshPhi not read; it must fail the bound
#   BRAE_CONTROL_CLOSURE_BOUNDARY_STALE=1 (device arm; patch, uncoupled) the closure's k, epsilon and nut boundary
#                                       descriptors keep the deltaCoeffs and |Sf| of the mesh they were built on; it
#                                       must fail the bound
#   BRAE_CONTROL_BODY_LOAD_GEOMETRY_STALE=1 (device arm; solver, patch) the body's load, one reduction on the device,
#                                       with the face areas and centres of its first move; it must fail the bound
# REFUSALS asserted against OpenFOAM's own message:
#   the patch condition without `value` -- "Required entry 'value' : missing" (valuePointPatchField.C:55, which runs
#   before the condition's own no-value branch).
#   `default backward` with `ddt(alpha) Euler`, which OpenFOAM runs and brae refuses by name on ddt(rho,U).
#
# MEASURED on Arrhenius (H100), job 6908235: host solver 1.3e-10 (pointDisplacement at the first write), patch 3.1e-11
# (meshPhi), uncoupled 2.0e-13; device 1.3e-10 / 1.1e-10 / 2.0e-13; restart 4.3e-11 / 3.1e-11 / 1.1e-13. Controls: meshPhi
# unread 2.2e-05 / 1.6e-05; the closure's boundary geometry stale 1.1e-07 (nut) / 2.0e-04 (k); the body's load on its
# first move's face geometry 2.3e-03 / 1.1e-03; frozen and no-moment 1 (the file's scale). Each code's restart against
# its own straight run, side by side: solver 5.689e-03 both, patch 3.749e-01 both, uncoupled 6.250e-02 both -- the
# restart's own departure (the start-up CorrectPhi on the moving wall) is OpenFOAM's.
# uniform/cumulativeContErr is a signed sum at round-off and is held to an absolute bound, as the write gate holds it.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BUILD:-$ROOT/build}/brae_interFoam"
CMP="$ROOT/tools/foam_time_compare.py"
STAGE="$ROOT/tests/sixdof_e2e_stage.py"
OFBASHRC=${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}
TUT=${BRAE_OF_TUTORIALS:-/usr/lib/openfoam/openfoam2412/tutorials}
FO="$TUT/multiphase/interFoam/RAS/floatingObject"
BOUND=1e-8
BOUND_CONTERR_ABS=1e-12

[ -x "$BIN" ]      || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: real OpenFOAM not available"; exit 77; }
[ -d "$FO" ]       || { echo "SKIP: the floatingObject tutorial is not at $TUT"; exit 77; }

W=${KEEP_W:-$(mktemp -d)}
[ -n "${KEEP_W:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
set +u
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v interFoam > /dev/null 2>&1 || { echo "SKIP: interFoam not on PATH"; exit 77; }
GPU=0
command -v nvidia-smi > /dev/null 2>&1 && nvidia-smi -L > /dev/null 2>&1 && GPU=1

rc=0
say()   # say <text> ok|FAIL
{
    printf '  %-100s %s\n' "$1" "$2"
    [ "$2" = ok ] || rc=1
}

# the meshed tutorial, once: blockMesh, topoSet, subsetMesh -patch floatingObject, setFields (its Allrun's order)
M="$W/mesh"
if [ ! -d "$M/constant/polyMesh" ]
then
    cp -r "$FO" "$M"
    cp -r "$M/0.orig" "$M/0"
    ( cd "$M" && blockMesh > log.blockMesh 2>&1 && topoSet > log.topoSet 2>&1 \
      && subsetMesh -overwrite c0 -patch floatingObject > log.subsetMesh 2>&1 && setFields > log.setFields 2>&1 ) \
        || { echo "FAIL: meshing floatingObject (see $M)"; exit 1; }
fi

stage()   # stage <form> <dir>
{
    rm -rf "$2"
    mkdir -p "$2"
    cp -r "$M/0" "$M/constant" "$2/"
    cp -r "$FO/system" "$2/"
    python3 "$STAGE" floating "$2" "$1" || { echo "FAIL: staging $1"; exit 1; }
}

restartFrom()   # restartFrom <run> <dir>: a copy of <run> that starts from its own write at 0.025
{
    rm -rf "$2"
    mkdir -p "$2"
    cp -r "$1/constant" "$1/system" "$1/0.025" "$2/"
    sed -i -E 's/^(startFrom\s+)[^;]*;/\1latestTime;/' "$2/system/controlDict"
}

runof()  { ( cd "$1" && interFoam > log.interFoam 2>&1 ) || { echo "FAIL: OpenFOAM in $1"; tail -20 "$1/log.interFoam"; exit 1; }; }
runbrae()   # runbrae <dir> [-device] [env...]
{
    local d="$1" flag="${2:-}"
    shift 2 2>/dev/null || shift $#
    ( cd "$d" && env BRAE_TURBULENCE_CASE_SOLVER=1 BRAE_ALPHA_CASE_SOLVER=1 BRAE_PRESSURE_CASE_SOLVER=1 "$@" \
        "$BIN" -case . $flag > log.brae 2>&1 )
}

# compare <OpenFOAM case> <brae case> <label>: prints the worst file; 0 when every structure is OpenFOAM's and every value
# within BOUND (cumulativeContErr within BOUND_CONTERR_ABS absolute). Leaves the worst relative gap in $worst.
compare()
{
    # every time both hold: 0 too, where the solver form's motionScale is written at construction
    local times
    times=$(comm -12 <(cd "$1" && ls -d [0-9]* | sort) <(cd "$2" && ls -d [0-9]* | sort) | sort -g | tr '\n' ' ')
    python3 "$CMP" "$1" "$2" $times > "$W/cmp_$3.txt" 2>&1
    worst=$(python3 - "$W/cmp_$3.txt" "$BOUND" "$BOUND_CONTERR_ABS" <<'PY'
import json, sys
r = json.loads([l for l in open(sys.argv[1]) if l.startswith('RESULT ')][-1][7:])
bound, conterr = float(sys.argv[2]), float(sys.argv[3])
worst, where, bad = 0.0, '-', r['structure'] > 0
for k, v in r['files'].items():
    if k.endswith('uniform/cumulativeContErr'):
        bad = bad or v['abs'] > conterr
        continue
    if v['rel'] > worst:
        worst, where = v['rel'], k
    bad = bad or not v['structure'] or v['rel'] > bound
print('%.3e %s %s' % (worst, where, 'bad' if bad else 'good'))
PY
)
    [ "${worst##* }" = good ]
}

stateOf()   # stateOf <case> <time>: the body's centre of rotation, from whichever form wrote it
{
    python3 - "$1" "$2" <<'PY'
import os, re, sys
c, t = sys.argv[1], sys.argv[2]
p = os.path.join(c, t, 'uniform/sixDoFRigidBodyMotionState')
text = open(p).read() if os.path.exists(p) else open(os.path.join(c, t, 'pointDisplacement')).read()
m = re.search(r'centreOfRotation\s+\(\s*([^)]*)\)', text)
print(' '.join(m.group(1).split()))
PY
}

for form in solver patch uncoupled
do
    echo "== $form"
    O="$W/of_$form"
    OR="$W/ofr_$form"
    stage "$form" "$O"
    runof "$O"
    restartFrom "$O" "$OR"
    runof "$OR"
    # PREMISE: the body moves
    c0=$(stateOf "$O" 0.005)
    c1=$(stateOf "$O" 0.05)
    moved=$(python3 -c "import sys; a=[float(x) for x in '$c0'.split()]; b=[float(x) for x in '$c1'.split()]; print(max(abs(x-y) for x,y in zip(a,b)))")
    python3 -c "import sys; sys.exit(0 if $moved > 1e-6 else 1)" \
        && say "[$form] PREMISE: OpenFOAM's body moves ($moved m between the first and last write)" ok \
        || say "[$form] PREMISE: OpenFOAM's body moves ($moved m between the first and last write)" FAIL

    B="$W/br_$form"
    stage "$form" "$B"
    runbrae "$B" ""
    compare "$O" "$B" "${form}_host" && say "[$form] host: every written file OpenFOAM's (worst $worst)" ok \
                                     || say "[$form] host: every written file OpenFOAM's (worst $worst)" FAIL
    # RESTART: brae from its own write at 0.025 against OpenFOAM's restart from its own
    BR="$W/brr_$form"
    restartFrom "$B" "$BR"
    runbrae "$BR" ""
    compare "$OR" "$BR" "${form}_restart" && say "[$form] restart: brae's restart is OpenFOAM's restart (worst $worst)" ok \
                                          || say "[$form] restart: brae's restart is OpenFOAM's restart (worst $worst)" FAIL
    # CONTROL: the start's meshPhi not read, so the start-up CorrectPhi leaves the moving wall's U as the file has it
    # -- what OpenFOAM's own restart gives with meshPhi taken out of 0.025. The uncoupled body's load reads no U
    if [ "$form" != uncoupled ]
    then
        BRC="$W/brrc_$form"
        restartFrom "$B" "$BRC"
        runbrae "$BRC" "" BRAE_CONTROL_START_MESHPHI_UNREAD=1
        compare "$OR" "$BRC" "${form}_restart_ctl"
        python3 -c "import sys; sys.exit(0 if ${worst%% *} > $BOUND else 1)" \
            && say "[$form] restart control (meshPhi unread) misses OpenFOAM's restart (worst ${worst% *})" ok \
            || say "[$form] restart control (meshPhi unread) misses OpenFOAM's restart (worst ${worst% *})" FAIL
    fi
    # ...and each code's restart against its own straight run, side by side: the two must agree with each other
    compare "$O" "$OR" "${form}_of_rs" > /dev/null
    ofrs=${worst%% *}
    compare "$B" "$BR" "${form}_br_rs" > /dev/null
    brrs=${worst%% *}
    echo "  REPORT [$form] restart vs straight: OpenFOAM $ofrs, brae $brrs"
    if [ $GPU -eq 1 ]
    then
        BD="$W/brd_$form"
        stage "$form" "$BD"
        runbrae "$BD" -device BRAE_INTER_DEVICE_BODY_LOAD=1
        compare "$O" "$BD" "${form}_device" && say "[$form] device: every written file OpenFOAM's (worst $worst)" ok \
                                            || say "[$form] device: every written file OpenFOAM's (worst $worst)" FAIL
        # DEVICE CONTROL: the closure's k and epsilon boundaries keep the geometry they were built on; under
        # displacementLaplacian the cells under the atmosphere's inflow faces move, and their diffusion reads deltaCoeffs
        if [ "$form" != solver ]
        then
            BDC="$W/brdc_$form"
            stage "$form" "$BDC"
            runbrae "$BDC" -device BRAE_CONTROL_CLOSURE_BOUNDARY_STALE=1
            compare "$O" "$BDC" "${form}_device_ctl"
            python3 -c "import sys; sys.exit(0 if ${worst%% *} > $BOUND else 1)" \
                && say "[$form] device control (closure boundary geometry stale) misses OpenFOAM (worst ${worst% *})" ok \
                || say "[$form] device control (closure boundary geometry stale) misses OpenFOAM (worst ${worst% *})" FAIL
        fi
        # DEVICE CONTROL: the body's load on the device with the face geometry of its first move, where the mesh moves
        # under it. The uncoupled body takes no load.
        if [ "$form" != uncoupled ]
        then
            BDS="$W/brds_$form"
            stage "$form" "$BDS"
            runbrae "$BDS" -device BRAE_INTER_DEVICE_BODY_LOAD=1 BRAE_CONTROL_BODY_LOAD_GEOMETRY_STALE=1
            compare "$O" "$BDS" "${form}_device_geom"
            python3 -c "import sys; sys.exit(0 if ${worst%% *} > $BOUND else 1)" \
                && say "[$form] device control (the body's load on its first move's face geometry) misses OpenFOAM (worst ${worst% *})" ok \
                || say "[$form] device control (the body's load on its first move's face geometry) misses OpenFOAM (worst ${worst% *})" FAIL
        fi
    fi
    # CONTROLS
    for ctl in BRAE_CONTROL_SIXDOF_FROZEN=1 BRAE_CONTROL_SIXDOF_NO_MOMENT=1
    do
        [ "$form" = uncoupled ] && [ "$ctl" = BRAE_CONTROL_SIXDOF_NO_MOMENT=1 ] && continue   # its moment is zero
        C="$W/ctl_${form}_${ctl%%=*}"
        stage "$form" "$C"
        runbrae "$C" "" "$ctl"
        compare "$O" "$C" "${form}_${ctl%%=*}"
        python3 -c "import sys; sys.exit(0 if ${worst%% *} > 1e3*$BOUND else 1)" \
            && say "[$form] control $ctl misses OpenFOAM (worst ${worst% *})" ok \
            || say "[$form] control $ctl misses OpenFOAM (worst ${worst% *})" FAIL
    done
done

# BACKWARD IS REFUSED BY NAME, so a backward restart's mesh flux cannot arise here. `default backward` with `ddt(alpha)
# Euler` (alphaEqn.H:49 stops on an alpha scheme other than Euler or CrankNicolson) is a case OpenFOAM runs -- MEASURED,
# its ten steps and its restart from 0.025 ran on this fixture (Arrhenius 6908235) -- and brae stops on ddt(rho,U)
# before the first step (inter_case_cpp.cu), writing nothing.
BB="$W/br_backward"
stage solver "$BB"
sed -i -E 's/^(\s*default\s+)Euler;/\1backward;\n    ddt(alpha) Euler;/' "$BB/system/fvSchemes"
grep -q "default *backward;" "$BB/system/fvSchemes" && grep -q "ddt(alpha) Euler;" "$BB/system/fvSchemes" \
    || { echo "FAIL: staging backward"; exit 1; }
runbrae "$BB" ""
grep -q "resolves \`ddt(rho,U)\` to \`backward\`" "$BB/log.brae" && [ ! -d "$BB/0.005" ] \
    && say "refusal: brae stops on ddt(rho,U) backward by name, nothing written" ok \
    || say "refusal: brae stops on ddt(rho,U) backward by name, nothing written" FAIL

# REFUSAL: the patch condition without `value`, as OpenFOAM stops on it
R="$W/nv"
stage patch "$R"
python3 - "$R/0/pointDisplacement" <<'PY'
import re, sys
p = sys.argv[1]
t = open(p).read()
m = re.search(r'floatingObject\s*\{', t)
head, tail = t[:m.end()], t[m.end():]
tail = re.sub(r'\n\s*value\s+uniform \(0 0 0\);', '', tail, count=1)
open(p, 'w').write(head + tail)
PY
( cd "$R" && interFoam > log.interFoam 2>&1 )
grep -q "Required entry 'value' : missing for patch floatingObject" "$R/log.interFoam" \
    && say "refusal: OpenFOAM stops on the patch condition without value" ok \
    || say "refusal: OpenFOAM stops on the patch condition without value" FAIL
runbrae "$R" ""
grep -q "Required entry 'value' : missing" "$R/log.brae" && [ ! -d "$R/0.005" ] \
    && say "refusal: brae stops on it with OpenFOAM's words, nothing written" ok \
    || say "refusal: brae stops on it with OpenFOAM's words, nothing written" FAIL

[ $rc -eq 0 ] && echo "PASS" || echo "FAIL"
exit $rc
