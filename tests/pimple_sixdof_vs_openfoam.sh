#!/usr/bin/env bash
# brae's pimpleFoam with a sixDoF body against REAL OpenFOAM v2412: the body the fluid moves, the mesh it carries, and
# the state it writes and reads back.
#
# THE ORACLE is OpenFOAM run SERIALLY for twenty fixed steps of 1e-5, written every five at precision 18; the RESTART arms
# are each code started again from its own write at 1e-4 (half way), with OpenFOAM's restart the oracle of brae's (the
# user's decision of 2026-12-18).
#
# THE FIXTURE is the stock RAS/wingMotion/wingMotion2D_pimpleFoam, meshed and initialised by its own Allrun chain
# (snappyHexMesh, extrudeMesh, createPatch, simpleFoam to its 3000 iterations, mapFields), then staged by
# tests/sixdof_e2e_stage.py (which says what and why: its first twenty steps, not the 5 s it ships; every solve converged;
# the post-processing functions removed). Its forms:
#   solver     sixDoFRigidBodyMotion as shipped: the wing on its line and axis constraints, a linear and an axial-angular
#              spring, symplectic, integrated from the pressure and shear on `wing`; the 2-D mesh blended by the cosine
#              scale between innerDistance and outerDistance and put back on its planes by twoDPointCorrector
#   patch      displacementLaplacian with the same body as the wing's sixDoFRigidBodyDisplacement point condition
#   uncoupled  the same with uncoupledSixDoFRigidBodyDisplacement: no fluid load, and pimpleFoam registers no g, so the
#              body turns under its springs and its initial angular momentum alone
# brae's pimpleFoam has ONE path, the device solver (DeviceSimpleSolver), with the motion on the host; the body's load
# is one reduction on the device per update (DeviceSimpleSolver::bodyForcePatchSums).
#
# COMPARED at every write both codes hold, each entry on its own scale (tests/pimple_entry_compare.py): U, p, phi, k,
# omega, nut, Uf, meshPhi, pointDisplacement (and cellDisplacement for the displacementLaplacian forms); the moved points
# (polyMesh/points) over the largest displacement OpenFOAM writes; and the body's six state entries (centreOfRotation,
# orientation, velocity, acceleration, angularMomentum, torque), from uniform/sixDoFRigidBodyMotionState or the point
# condition's own entry, each over its own largest component. motionScale at 0 for the solver form, which writes it at
# its construction (sixDoFRigidBodyMotionSolver.C:148).
#
# PREMISE: the body moves -- its orientation leaves its start by more than 1e-6. CONTROLS (each must miss OpenFOAM by
# more than 1e3 x BOUND unless said otherwise):
#   BRAE_CONTROL_SIXDOF_FROZEN=1                the body never updated
#   BRAE_CONTROL_SIXDOF_NO_MOMENT=1             (solver, patch) the body handed the force without the moment
#   BRAE_CONTROL_BODY_LOAD_GEOMETRY_STALE=1     (solver, patch) the load's face areas and centres kept from the first
#                                               update; must miss by more than BOUND
#   BRAE_CONTROL_CORRECTPHI_IO_UNSWITCHED=1     the outlet's inletOutlet U neither seeded with its file value in Uf nor
#                                               switched on Sf & Uf in correctPhi's correctUphiBCs (correctUphiBCs.C:45-61,
#                                               inletOutletFvPatchField.C:114-126), as before; must miss by more than BOUND.
#                                               MEASURED at the first step against OpenFOAM's instrumented pimpleFoam
#                                               (tools/dumpPimpleFoam): the outlet's Sf & Uf 0 where OpenFOAM's is 0.97, its
#                                               flux after the projection 0.93 for 0.975, U 1.4e-04 off at nOuterCorrectors
#                                               1 and 1.9e-06 at 2; with the fix every intermediate to 4e-12 and U 9.5e-12
#                                               (Arrhenius 6915491, 6915851)
#   BRAE_CONTROL_MOVING_RESTART_POINTS_UNREAD=1 (restart arms) the restart's points not read; must miss by more than BOUND
# REFUSAL: a motion solver brae does not port (displacementSBRStress) stops brae by name before the first step.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BUILD:-$ROOT/build}/brae_pimpleFoam"
CMP="$ROOT/tests/pimple_entry_compare.py"
STAGE="$ROOT/tests/sixdof_e2e_stage.py"
OFBASHRC=${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}
TUT=${BRAE_OF_TUTORIALS:-/usr/lib/openfoam/openfoam2412/tutorials}
WING="$TUT/incompressible/pimpleFoam/RAS/wingMotion"
BOUND=1e-8
FINAL=0.0002
HALF=0.0001

[ -x "$BIN" ]      || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: real OpenFOAM not available"; exit 77; }
[ -d "$WING" ]     || { echo "SKIP: the wingMotion tutorial is not at $TUT"; exit 77; }

W=${KEEP_W:-$(mktemp -d)}
[ -n "${KEEP_W:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
set +u
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }

rc=0
say()   # say <text> ok|FAIL
{
    printf '  %-100s %s\n' "$1" "$2"
    [ "$2" = ok ] || rc=1
}

# the tutorial's Allrun chain, once, serially; the mapped start kept in $M
M="$W/start"
if [ ! -d "$M/constant/polyMesh" ]
then
    A="$W/chain"
    rm -rf "$A"
    cp -r "$WING" "$A"
    ( cd "$A/wingMotion_snappyHexMesh" && mkdir -p constant/triSurface \
      && cp "$TUT/resources/geometry/wing_5degrees.obj.gz" constant/triSurface/ \
      && blockMesh > log.blockMesh 2>&1 && snappyHexMesh -overwrite > log.snappyHexMesh 2>&1 ) \
        || { echo "FAIL: meshing the wing (see $A)"; exit 1; }
    ( cd "$A/wingMotion2D_simpleFoam" && extrudeMesh > log.extrudeMesh 2>&1 && createPatch -overwrite > log.createPatch 2>&1 \
      && cp -r 0.orig 0 && simpleFoam > log.simpleFoam 2>&1 ) || { echo "FAIL: the steady start (see $A)"; exit 1; }
    P="$A/wingMotion2D_pimpleFoam"
    ( cd "$P" && rm -rf constant/polyMesh && cp -r ../wingMotion2D_simpleFoam/constant/polyMesh constant && cp -r 0.orig 0 \
      && mapFields ../wingMotion2D_simpleFoam -sourceTime latestTime -consistent > log.mapFields 2>&1 \
      && mv -f 0/pointDisplacement.unmapped 0/pointDisplacement ) || { echo "FAIL: mapFields (see $P)"; exit 1; }
    mkdir -p "$M"
    cp -r "$P/0" "$P/constant" "$P/system" "$M/"
fi

stage()   # stage <form> <dir>
{
    rm -rf "$2"
    cp -r "$M" "$2"
    python3 "$STAGE" wing "$2" "$1" || { echo "FAIL: staging $1"; exit 1; }
}

restartFrom()   # restartFrom <run> <dir>: a copy of <run> that starts from its own write at HALF
{
    rm -rf "$2"
    mkdir -p "$2"
    cp -r "$1/constant" "$1/system" "$1/$HALF" "$2/"
    sed -i -E 's/^(startFrom\s+)[^;]*;/\1latestTime;/' "$2/system/controlDict"
}

runof()  { ( cd "$1" && pimpleFoam > log.pimpleFoam 2>&1 ) || { echo "FAIL: OpenFOAM in $1"; tail -20 "$1/log.pimpleFoam"; exit 1; }; }
runbrae()   # runbrae <dir> [env...]
{
    local d="$1"
    shift
    ( cd "$d" && env "$@" "$BIN" -case . > log.brae 2>&1 )
}

# compare <OpenFOAM case> <brae case> <label> <form>: 0 when every compared value is within BOUND; the worst in $worst
compare()
{
    local a=$1 b=$2 form=$4 times fields
    times=$(comm -12 <(cd "$a" && ls -d [0-9]* | grep -v '^0$' | sort) <(cd "$b" && ls -d [0-9]* | grep -v '^0$' | sort) \
            | sort -g | tr '\n' ',' | sed 's/,$//')
    fields="U p phi k omega nut Uf meshPhi pointDisplacement"
    [ "$form" = solver ] || fields="$fields cellDisplacement"
    python3 "$CMP" "$a" "$b" "$times" $fields > "$W/cmp_$3.txt" 2>&1
    worst=$(python3 - "$W/cmp_$3.txt" "$a" "$b" "$times" "$BOUND" "$form" <<'PY'
import os, re, sys
cmp, a, b, times, bound, form = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(','), float(sys.argv[5]), sys.argv[6]
lines = [l for l in open(cmp) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
worst, where = (float('inf'), 'compare') if len(rows) != len(lines) or not rows else (0.0, '-')
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
for r in rows:
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[2] != 'internal':
        sc = max(sc, internal.get((r[0], r[1]), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    if rel > worst:
        worst, where = rel, '%s/%s/%s' % (r[0], r[1], r[2])

def vecs(text):
    return [tuple(map(float, x.split())) for x in re.findall(r'\(([-0-9.eE+ ]+)\)', text)]

def body(p):
    return open(p).read()[open(p).read().index('}', open(p).read().index('FoamFile')):]

STATE = ['centreOfRotation', 'orientation', 'velocity', 'acceleration', 'angularMomentum', 'torque']
def state(case, t):
    p = os.path.join(case, t, 'uniform/sixDoFRigidBodyMotionState')
    text = open(p).read() if os.path.exists(p) else open(os.path.join(case, t, 'pointDisplacement')).read()
    out = {}
    for k in STATE:
        m = re.search(r'\b%s\s+\(([^)]*)\)' % k, text)
        out[k] = [float(x) for x in m.group(1).split()]
    return out

for t in times:
    try:
        x, y = vecs(body(os.path.join(a, t, 'polyMesh/points'))), vecs(body(os.path.join(b, t, 'polyMesh/points')))
        d0 = vecs(body(os.path.join(a, t, 'pointDisplacement')))
        scale = max(max(abs(c) for c in v) for v in d0) if d0 else 0.0
        if len(x) != len(y) or scale == 0:
            raise ValueError('sizes')
        rel = max(max(abs(p[c] - q[c]) for c in range(3)) for p, q in zip(x, y)) / scale
    except Exception:
        rel = float('inf')
    if rel > worst:
        worst, where = rel, '%s/polyMesh/points' % t
    try:
        sa, sb = state(a, t), state(b, t)
        for k in STATE:
            sc = max(abs(v) for v in sa[k])
            d = max(abs(p - q) for p, q in zip(sa[k], sb[k]))
            rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
            if rel > worst:
                worst, where = rel, '%s/state/%s' % (t, k)
    except Exception:
        worst, where = float('inf'), '%s/state' % t
# motionScale, written at the solver's construction into 0
if form == 'solver' and os.path.exists(os.path.join(a, '0/motionScale')):
    try:
        def scal(p):
            s = body(p)
            m = re.search(r'internalField\s+nonuniform\s+List<scalar>\s*\d+\s*\(([^)]*)\)', s)
            return [float(v) for v in m.group(1).split()]
        sa, sb = scal(os.path.join(a, '0/motionScale')), scal(os.path.join(b, '0/motionScale'))
        rel = max(abs(p - q) for p, q in zip(sa, sb)) if len(sa) == len(sb) else float('inf')
    except Exception:
        rel = float('inf')
    if rel > worst:
        worst, where = rel, '0/motionScale'
print('%.3e %s %s' % (worst, where, 'good' if worst <= bound else 'bad'))
PY
)
    [ "${worst##* }" = good ]
}

orientationMoved()   # orientationMoved <case>: the largest change of the body's orientation from the first write to FINAL
{
    python3 - "$1" "$FINAL" <<'PY'
import os, re, sys
c, t = sys.argv[1], sys.argv[2]
def ori(t):
    p = os.path.join(c, t, 'uniform/sixDoFRigidBodyMotionState')
    text = open(p).read() if os.path.exists(p) else open(os.path.join(c, t, 'pointDisplacement')).read()
    return [float(x) for x in re.search(r'\borientation\s+\(([^)]*)\)', text).group(1).split()]
print(max(abs(x - y) for x, y in zip(ori('5e-05'), ori(t))))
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
    moved=$(orientationMoved "$O")
    python3 -c "import sys; sys.exit(0 if $moved > 1e-6 else 1)" \
        && say "[$form] PREMISE: OpenFOAM's body turns ($moved in its orientation from the first write to $FINAL)" ok \
        || say "[$form] PREMISE: OpenFOAM's body turns ($moved in its orientation from the first write to $FINAL)" FAIL

    B="$W/br_$form"
    stage "$form" "$B"
    runbrae "$B"
    compare "$O" "$B" "$form" "$form" && say "[$form] brae: every compared value OpenFOAM's (worst $worst)" ok \
                                     || say "[$form] brae: every compared value OpenFOAM's (worst $worst)" FAIL
    # RESTART: brae from its own write at HALF against OpenFOAM's restart from its own
    BR="$W/brr_$form"
    restartFrom "$B" "$BR"
    runbrae "$BR"
    compare "$OR" "$BR" "${form}_restart" "$form" \
        && say "[$form] restart: brae's restart is OpenFOAM's restart (worst $worst)" ok \
        || say "[$form] restart: brae's restart is OpenFOAM's restart (worst $worst)" FAIL
    BRC="$W/brrc_$form"
    restartFrom "$B" "$BRC"
    runbrae "$BRC" BRAE_CONTROL_MOVING_RESTART_POINTS_UNREAD=1
    compare "$OR" "$BRC" "${form}_restart_ctl" "$form"
    python3 -c "import sys; sys.exit(0 if ${worst%% *} > $BOUND else 1)" \
        && say "[$form] restart control (the restart's points unread) misses OpenFOAM's restart (worst ${worst% *})" ok \
        || say "[$form] restart control (the restart's points unread) misses OpenFOAM's restart (worst ${worst% *})" FAIL
    # each code's restart against its own straight run, side by side
    compare "$O" "$OR" "${form}_of_rs" "$form" > /dev/null
    ofrs=${worst%% *}
    compare "$B" "$BR" "${form}_br_rs" "$form" > /dev/null
    echo "  REPORT [$form] restart vs straight: OpenFOAM $ofrs, brae ${worst%% *}"
    # CONTROLS
    for ctl in BRAE_CONTROL_SIXDOF_FROZEN=1 BRAE_CONTROL_SIXDOF_NO_MOMENT=1 BRAE_CONTROL_BODY_LOAD_GEOMETRY_STALE=1 \
               BRAE_CONTROL_CORRECTPHI_IO_UNSWITCHED=1
    do
        [ "$form" = uncoupled ] && [ "$ctl" != BRAE_CONTROL_SIXDOF_FROZEN=1 ] \
            && [ "$ctl" != BRAE_CONTROL_CORRECTPHI_IO_UNSWITCHED=1 ] && continue   # no load, no moment
        C="$W/ctl_${form}_${ctl%%=*}"
        stage "$form" "$C"
        runbrae "$C" "$ctl"
        compare "$O" "$C" "${form}_${ctl%%=*}" "$form"
        case $ctl in
            BRAE_CONTROL_BODY_LOAD_GEOMETRY_STALE=1|BRAE_CONTROL_CORRECTPHI_IO_UNSWITCHED=1) need=$BOUND ;;
            *) need=$(python3 -c "print(1e3*$BOUND)") ;;
        esac
        python3 -c "import sys; sys.exit(0 if ${worst%% *} > $need else 1)" \
            && say "[$form] control $ctl misses OpenFOAM (worst ${worst% *})" ok \
            || say "[$form] control $ctl misses OpenFOAM (worst ${worst% *})" FAIL
    done
done

# REPORT: the flow's own agreement on this mesh with no motion (staticFvMesh), the floor the moving forms are read
# against -- a gap the static run shows too is the flow's, not the coupling's
S="$W/of_static"
stage static "$S"
runof "$S"
SB="$W/br_static"
stage static "$SB"
runbrae "$SB"
st=$(comm -12 <(cd "$S" && ls -d [0-9]* | grep -v '^0$' | sort) <(cd "$SB" && ls -d [0-9]* | grep -v '^0$' | sort) \
     | sort -g | tr '\n' ',' | sed 's/,$//')
python3 "$CMP" "$S" "$SB" "$st" U p phi k omega nut > "$W/cmp_static.txt" 2>&1
echo "  REPORT static (no motion), brae against OpenFOAM: $(grep '^MAX' "$W/cmp_static.txt")"

# REFUSAL: a motion solver brae does not port stops brae by name, before the first step
R="$W/refused"
stage solver "$R"
sed -i -E 's/^(motionSolver\s+)sixDoFRigidBodyMotion;/\1displacementSBRStress;/' "$R/constant/dynamicMeshDict"
grep -q "displacementSBRStress" "$R/constant/dynamicMeshDict" || { echo "FAIL: staging the refusal"; exit 1; }
runbrae "$R"
grep -q "motionSolver 'displacementSBRStress' is not implemented" "$R/log.brae" && [ ! -d "$R/5e-05" ] \
    && say "refusal: brae stops on motionSolver displacementSBRStress by name, nothing written" ok \
    || say "refusal: brae stops on motionSolver displacementSBRStress by name, nothing written" FAIL

[ $rc -eq 0 ] && echo "PASS" || echo "FAIL"
exit $rc
