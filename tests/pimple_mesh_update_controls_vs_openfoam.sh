#!/usr/bin/env bash
# brae_pimpleFoam's moving-mesh update controls other than always/timeStep against OpenFOAM v2412: pimpleFoam/laminar/movingCone.
#
# WHAT IT HOLDS. dynamicFvMesh::controlledUpdate moves the mesh when its timeControl (prefix `update`) says so, asked on every
# mesh.update() call (timeControl.C:169-268): runTime and adjustableRunTime when label(((t - startTime) + deltaT/2)/interval)
# passes the last index fired, counted from THIS run's start time; writeTime on every interval-th write step of this run;
# none never; onEnd at the last step (t > endTime - deltaT/2). The mesh's control adjusts no deltaT (dynamicFvMesh has no
# maxTimeStep), so adjustableRunTime executes as runTime. brae runs the same port the function objects use (FoTimeControl).
# Under moveMeshOuterCorrectors a control that latches fires on the first corrector only, and the later corrector keeps the
# step's mesh flux (fvMesh::phi zeroes only on a new time index, fvMeshGeometry.C:426-431) and runs correctPhi again.
# THE FIXTURE: the interval gate's (tests/pimple_mesh_update_interval_vs_openfoam.sh): the tutorial as its Allrun meshes it,
# laminar, every laplacian and snGrad uncorrected, deltaT 5e-6, ten steps written at each, ASCII at writePrecision 17, tight.
# ARMS, every entry of U, p, phi, Uf and meshPhi on the larger of its own and its field's internal scale, the points, and the
# STEPS THAT MOVE THE MESH, read from each code's written points (a step moved when its points differ from the step before):
#   RT   runTime, updateInterval 1.3e-5 (OpenFOAM moves on steps 3 5 8 10)
#   RTr  RT restarted from each code's own write at step 4 (the interval counted from 2e-5: steps 7 9)
#   AR   adjustableRunTime 1.3e-5 under adjustTimeStep (maxCo 0.1, deltaT growing), written every step
#   WT   writeTime, updateInterval 2, writeControl timeStep writeInterval 2 (writes on 2 4 6 8 10: moves on 4 8)
#   WTr  WT restarted from each code's own write at step 2 (writes counted from there: moves on 6 10)
#   NO   none (never moves: the mesh is dynamic and still), the flow started at U (1 0 0) so it has something to carry
#   OE   onEnd (moves on step 10 only), the flow started at U (1 0 0)
#   MO   RT with nOuterCorrectors 2 and moveMeshOuterCorrectors (the second corrector of a moving step does not move)
# NOT HERE: backward on a moving mesh (tests/pimple_backward_moving_vs_openfoam.sh holds it, updateInterval 2 among its arms);
#   CrankNicolson on a moving mesh, refused by name (tests/pimple_moving_ddt_refusal.sh) until its moving-mesh forms are
#   ported.
# CONTROLS, asserted red: UPDATE_CONTROL_UNCHECKED on RT (the mesh never moves, as before #164's refusal);
# UPDATE_RUNTIME_GLOBAL_ORIGIN on RTr (the interval counted from 0); UPDATE_ONCE_PER_STEP on MO (the step's answer reused for the
# second corrector); NONUPDATE_SAME_STEP_ZEROED on MO (the second corrector of a moving step handled as a new step without one).
# BRAE_MUC_REPORT=1 reports every number without judging it.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
REPORT=${BRAE_MUC_REPORT:-}
# BOUNDS, about a decade above the worst measured on one GH200 (Arrhenius 6182033, and 6180128, 6180316 and 6181740 on all
# but NO and OE, the same to the digit): RT 1.5e-09, RTr 1.2e-09, AR 1.4e-09, WT 1.7e-09 and WTr 1.4e-09, MO 1.5e-09, NO and
# OE 2.2e-09 (p in every arm; NO and OE start the flow at U (1 0 0), an impulsive pressure transient). Before fvc::ddtCorr read
# U.oldTime()'s stored patch values and the wedges were evaluated at the start they were RT 6.4e-08, RTr 1.0e-06, WT 1.1e-07,
# NO 3.8e-06, OE 4.7e-06, MO 6.4e-08 (Arrhenius 6176869) and AR 1.5e-03 (6177232).
B_RT=2e-8
B_RTR=2e-8
B_WT=2e-8
B_NO=3e-8
B_OE=3e-8
B_MO=2e-8
B_AR=2e-8
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: OpenFOAM not found at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
source "$OFBASHRC" > /dev/null 2>&1
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on the PATH"; exit 77; }
ST=$FOAM_TUTORIALS/incompressible/pimpleFoam/laminar/movingCone
[ -d "$ST" ] || { echo "SKIP: no movingCone tutorial"; exit 77; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT
FIELDS="U p phi Uf meshPhi"
fail=0
say()   # <text> <PASS|FAIL|INFO>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}

C=$W/c
cp -r "$ST" "$C"
python3 - "$C" <<'EOF'
import re, sys
d = sys.argv[1]

def sub(path, pat, rep):
    s = open(path).read()
    s2, n = re.subn(pat, rep, s, flags=re.M)
    assert n == 1, (path, pat)
    open(path, 'w').write(s2)

p = d + '/system/controlDict'
c = open(p).read()
i = c.find('\nfunctions')
if i >= 0:
    j = c.index('{', i)
    depth = 0
    k = j
    while True:
        depth += {'{': 1, '}': -1}.get(c[k], 0)
        k += 1
        if depth == 0:
            break
    c = c[:i] + '\n' + c[k:]
for key, v in (('endTime', '5e-05'), ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17'),
               ('timePrecision', '8')):
    c, n = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', c)
    assert n == 1, key
open(p, 'w').write(c)
sub(d + '/system/fvSchemes', r'(laplacianSchemes\s*\{\s*default\s+)Gauss linear corrected;', r'\1Gauss linear uncorrected;')
sub(d + '/system/fvSchemes', r'(snGradSchemes\s*\{\s*default\s+)corrected;', r'\1uncorrected;')
p = d + '/system/fvSolution'
s = open(p).read()
s = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', s)
s = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', s)
open(p, 'w').write(s)
EOF
[ $? = 0 ] || { echo "FAIL: staging"; exit 1; }
( cd "$C" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }

restartFrom()   # <source case> <time> <dest>: the staged case started from <source>/<time>
{
    rm -rf "$3"
    mkdir -p "$3"
    cp -r "$C/constant" "$C/system" "$1/$2" "$3/"
    sed -i 's/^\(startFrom *\)[^;]*;/\1latestTime;/' "$3/system/controlDict"
}

of()   # <case>
{
    ( cd "$1" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM on $1"; tail -5 "$1/log"; exit 1; }
}

brae()   # <case> [env...]: 0 when it ran
{
    local c=$1
    shift
    ( cd "$c" && env "$@" timeout 1200 "$BIN" -case . > log 2>&1 )
}

# "<rel> <time> <field> <entry>": the entries of <fields> at <times>, each on the larger of its own and its field's internal
# scale, and the points over a step's displacement
worst()   # <reference case> <case> <times> <fields...>
{
    local a=$1 b=$2 t=$3
    shift 3
    python3 "$CMP" "$a" "$b" "$t" "$@" > "$b.cmp" 2>&1
    python3 - "$b.cmp" "$a" "$b" "$t" <<'EOF'
import re, sys
cmp, a, b, times = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(',')
# a file neither run wrote (meshPhi before the mesh has moved) is not a difference
lines = [l for l in open(cmp) if l.strip() and not l.startswith('MAX') and 'missing: reference False other False' not in l]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
worst = (float('inf'), '-', '-', '-') if len(rows) != len(lines) or not rows else (0.0, '-', '-', '-')
for r in rows:
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[2] != 'internal':
        sc = max(sc, internal.get((r[0], r[1]), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    if rel > worst[0]:
        worst = (rel, r[0], r[1], r[2])

def pts(p):
    s = open(p).read()
    s = s[s.index('}', s.index('FoamFile')):]
    return [tuple(map(float, x.split())) for x in re.findall(r'\(([-0-9.eE+ ]+)\)', s)]

import os
for t in times:
    # a step that did not move the mesh may carry no points (OpenFOAM writes them at the first write after a move, and its
    # restart not before its first move; brae at every write of a moving mesh): compared where both have them
    if not os.path.exists(a + '/' + t + '/polyMesh/points') or not os.path.exists(b + '/' + t + '/polyMesh/points'):
        continue
    try:
        x, y = pts(a + '/' + t + '/polyMesh/points'), pts(b + '/' + t + '/polyMesh/points')
        if len(x) != len(y):
            raise ValueError('sizes')
        rel = max(max(abs(p[c] - q[c]) for c in range(3)) for p, q in zip(x, y)) / 5e-6
    except Exception:
        rel = float('inf')
    if rel > worst[0]:
        worst = (rel, t, 'points', 'polyMesh')
print('%.3e %s %s %s' % worst)
EOF
}

judge()   # <label> <"rel time field entry"> <bound> <hold|red|info>
{
    local label=$1 b=$3 want=$4
    set -- $2
    local rel=$1 where="$3 $4 at $2"
    if [ -n "$REPORT" ] || [ "$want" = info ]; then
        say "$label: worst rel $rel ($where)" INFO
    elif [ "$want" = hold ]; then
        python3 -c "import sys; sys.exit(0 if float('$rel') <= float('$b') else 1)" \
            && say "$label within $b (worst $rel, $where)" PASS || say "$label within $b (worst $rel, $where)" FAIL
    else
        python3 -c "import sys; sys.exit(0 if float('$rel') > float('$b') else 1)" \
            && say "control $label goes red (worst $rel, $where)" PASS || say "control $label goes red (worst $rel, $where)" FAIL
    fi
}


# ---- helpers for the arms ---------------------------------------------------------------------------------------------
# variant <dir> <dynamicMeshDict lines> [python edits of the staged case]
variant()
{
    rm -rf "$1"
    cp -r "$C" "$1"
    printf '\n%s\n' "$2" >> "$1/constant/dynamicMeshDict"
    if [ -n "${3:-}" ]; then
        python3 - "$1" "$3" <<'EOF' || { echo "FAIL: editing $1"; exit 1; }
import re, sys
d, edits = sys.argv[1], sys.argv[2]
def kv(path, key, value):
    s = open(path).read()
    s2, n = re.subn(r'(?m)^(\s*)%s\s[^;]*;' % key, lambda m: m.group(1) + key.ljust(15) + ' ' + value + ';', s)
    if n == 0:
        if key in ('nOuterCorrectors', 'moveMeshOuterCorrectors'):
            s2, n = re.subn(r'(PIMPLE\s*\{)', r'\1\n    %s %s;' % (key.ljust(15), value), s)
        else:
            s2 = s.rstrip('\n') + '\n' + key.ljust(15) + ' ' + value + ';\n'
            n = 1
    assert n >= 1, (path, key)
    open(path, 'w').write(s2)
for e in edits.split(';'):
    e = e.strip()
    if not e:
        continue
    f, k, v = e.split(':', 2)
    if f == 'U0':
        p = d + '/0/U'
        s = open(p).read()
        s2, n = re.subn(r'internalField\s+uniform\s+\([^)]*\);', 'internalField   uniform ' + v + ';', s)
        assert n == 1
        open(p, 'w').write(s2)
        continue
    if f == 'motionFinal':
        # the motion's entry as a pattern, so a solve on the last outer corrector finds its Final entry (fvMatrix::solverDict)
        p = d + '/system/fvSolution'
        s = open(p).read()
        s2, n = re.subn(r'(?m)^(\s*)%s\s*$' % k, r'\g<1>"%s%s"' % (k, v), s)
        assert n == 1, k
        open(p, 'w').write(s2)
        continue
    if f == 'ddt':
        p = d + '/system/fvSchemes'
        s = open(p).read()
        s2, n = re.subn(r'(ddtSchemes\s*\{\s*default\s+)\w+;', r'\g<1>' + v + ';', s)
        assert n == 1
        open(p, 'w').write(s2)
    else:
        kv(d + '/system/' + f, k, v)
EOF
    fi
}
restartOwn()   # <source run> <time> <dest>: the run's own case started from its own write
{
    rm -rf "$3"
    mkdir -p "$3"
    cp -r "$1/constant" "$1/system" "$1/$2" "$3/"
    rm -rf "$3"/constant/polyMesh/points.orig 2> /dev/null
    sed -i 's/^\(startFrom *\)[^;]*;/\1latestTime;/' "$3/system/controlDict"
}
times()   # <case>: its written times after the start, ascending, comma-separated
{
    ( cd "$1" && ls -d [0-9]* 2> /dev/null | python3 -c "import sys; t=sorted((float(x), x.strip()) for x in sys.stdin); print(','.join(n for v, n in t if v > 0))" )
}
# alignTimes <OpenFOAM case> <brae case>: under adjustTimeStep each code's deltaT is OpenFOAM's rule applied to ITS OWN Courant
# number (pimple_adjusttimestep_vs_openfoam holds that clock to the bit), so the two codes' times differ by what their fluxes do:
# 1.8e-10 of the value at the 11th step here (Arrhenius 6177088), and a name rounded at timePrecision can differ in its last digit.
# The writes are paired by ORDER and by uniform/time's index, which must be the same; brae's directory takes OpenFOAM's name.
# Prints "same <n> <largest relative difference of the paired values>", or what differs.
alignTimes()
{
    python3 - "$1" "$2" <<'EOF'
import os, re, sys
a, b = sys.argv[1], sys.argv[2]
def ut(d, x, key):
    try:
        m = re.search(r'\b%s\s+([-0-9.eE+]+);' % key, open(os.path.join(d, x, 'uniform', 'time')).read())
        return float(m.group(1)) if m else None
    except OSError:
        return None
def names(d):
    return sorted(((ut(d, x, 'value') or float(x)), x) for x in os.listdir(d) if re.match(r'^[0-9.eE+-]+$', x) and float(x) > 0)
ta, tb = names(a), names(b)
if len(ta) != len(tb):
    print('count %d %d' % (len(ta), len(tb)))
    sys.exit(0)
worst = 0.0
for (va, na), (vb, nb) in zip(ta, tb):
    if ut(a, na, 'index') != ut(b, nb, 'index'):
        print('index %s %s' % (na, nb))
        sys.exit(0)
    worst = max(worst, abs(va - vb) / abs(va))
    if na != nb:
        os.rename(os.path.join(b, nb), os.path.join(b, na))
print('same %d %.3e' % (len(ta), worst))
EOF
}
# moves <case> <start time name>: the written times whose points differ from the step before's (the last written, else the
# start's polyMesh/points, else constant's)
moves()
{
    python3 - "$1" "$2" <<'EOF'
import os, re, sys
d, start = sys.argv[1], sys.argv[2]
def pts(p):
    s = open(p).read()
    s = s[s.index('}', s.index('FoamFile')):]
    return [tuple(map(float, x.split())) for x in re.findall(r'\(([-0-9.eE+ ]+)\)', s)]
names = sorted((float(x), x) for x in os.listdir(d) if re.match(r'^[0-9.eE+-]+$', x))
prev = None
for cand in (d + '/' + start + '/polyMesh/points', d + '/constant/polyMesh/points'):
    if os.path.exists(cand):
        prev = pts(cand)
        break
out = []
for v, n in names:
    if v <= float(start):
        continue
    p = d + '/' + n + '/polyMesh/points'
    if not os.path.exists(p):
        continue
    cur = pts(p)
    if len(cur) != len(prev) or max(max(abs(a[i] - b[i]) for i in range(3)) for a, b in zip(cur, prev)) > 1e-13:
        out.append(n)
    prev = cur
print(' '.join(out) if out else '-')
EOF
}
# arm <label> <OpenFOAM case> <brae case> <start time name> <expected OpenFOAM moves> <bound>
arm()
{
    local label=$1 o=$2 b=$3 st=$4 want=$5 bound=$6
    local mo mb
    mo=$(moves "$o" "$st")
    mb=$(moves "$b" "$st")
    if [ "$mo" = "$want" ]; then say "$label premise: OpenFOAM moves the mesh on $mo" PASS; else say "$label premise: OpenFOAM moves on $mo, expected $want" FAIL; fi
    if [ -n "$REPORT" ]; then say "$label: brae moves on $mb" INFO
    elif [ "$mb" = "$mo" ]; then say "$label: brae moves the mesh on the same steps ($mb)" PASS
    else say "$label: brae moves on $mb, OpenFOAM on $mo" FAIL; fi
    judge "$label: brae against OpenFOAM, every written step" "$(worst "$o" "$b" "$(times "$o")" $FIELDS)" "$bound" hold
}
ctlred()   # <label> <OpenFOAM case> <brae control case> <start time name> <the arm's bound>
{
    local B=$5
    local mo mb
    mo=$(moves "$2" "$4")
    mb=$(moves "$3" "$4")
    local w
    w=$(worst "$2" "$3" "$(times "$2")" $FIELDS)
    if [ -n "$REPORT" ]; then say "control $1: moves on $mb (OpenFOAM $mo), worst $(echo "$w" | cut -d' ' -f1)" INFO; return; fi
    if [ "$mb" != "$mo" ] || python3 -c "import sys; sys.exit(0 if float('${w%% *}') > float('$B') else 1)"; then
        say "control $1 goes red (moves on $mb against $mo; worst ${w%% *})" PASS
    else
        say "control $1 goes red (moves on $mb against $mo; worst ${w%% *})" FAIL
    fi
}
both()   # <dir>: OpenFOAM on <dir>_of, brae on <dir>_b (each a copy of <dir>)
{
    rm -rf "$1_of" "$1_b"
    cp -r "$1" "$1_of"
    cp -r "$1" "$1_b"
    of "$1_of"
    brae "$1_b" || { echo "FAIL: brae on $1_b: $(grep -v NOTICE "$1_b/log" | tail -1)"; exit 1; }
}
RT='updateControl   runTime;
updateInterval  1.3e-05;'

# ---- RT, RTr ----------------------------------------------------------------------------------------------------------
variant "$W/rt" "$RT"
both "$W/rt"
arm "RT" "$W/rt_of" "$W/rt_b" 0 "1.5e-05 2.5e-05 4e-05 5e-05" "$B_RT"
cp -r "$W/rt" "$W/rt_ctl"
brae "$W/rt_ctl" BRAE_CONTROL_UPDATE_CONTROL_UNCHECKED=1 || { echo "FAIL: control run"; exit 1; }
ctlred "UPDATE_CONTROL_UNCHECKED: RT" "$W/rt_of" "$W/rt_ctl" 0 "$B_RT"
restartOwn "$W/rt_of" 2e-05 "$W/rtr_of"
restartOwn "$W/rt_b" 2e-05 "$W/rtr_b"
restartOwn "$W/rt_b" 2e-05 "$W/rtr_ctl"
of "$W/rtr_of"
brae "$W/rtr_b" || { echo "FAIL: brae RTr: $(grep -v NOTICE "$W/rtr_b/log" | tail -1)"; exit 1; }
brae "$W/rtr_ctl" BRAE_CONTROL_UPDATE_RUNTIME_GLOBAL_ORIGIN=1 || { echo "FAIL: control RTr"; exit 1; }
arm "RTr" "$W/rtr_of" "$W/rtr_b" 2e-05 "3.5e-05 4.5e-05" "$B_RTR"
ctlred "UPDATE_RUNTIME_GLOBAL_ORIGIN: RTr" "$W/rtr_of" "$W/rtr_ctl" 2e-05 "$B_RTR"

# ---- AR -----------------------------------------------------------------------------------------------------------------
variant "$W/ar" 'updateControl   adjustableRunTime;
updateInterval  1.3e-05;' "controlDict:adjustTimeStep:yes;controlDict:maxCo:0.1;controlDict:maxDeltaT:1"
both "$W/ar"
al=$(alignTimes "$W/ar_of" "$W/ar_b")
case $al in
    same*) set -- $al
           say "AR: brae writes as many adaptive steps as OpenFOAM, each pair at the same time index ($2 writes; times $3 apart at most)" PASS ;;
    *) say "AR: written steps differ ($al)" FAIL ;;
esac
arm "AR" "$W/ar_of" "$W/ar_b" 0 "$(moves "$W/ar_of" 0)" "$B_AR"

# ---- WT, WTr ----------------------------------------------------------------------------------------------------------
variant "$W/wt" 'updateControl   writeTime;
updateInterval  2;' "controlDict:writeControl:timeStep;controlDict:writeInterval:2"
both "$W/wt"
arm "WT" "$W/wt_of" "$W/wt_b" 0 "2e-05 4e-05" "$B_WT"
restartOwn "$W/wt_of" 1e-05 "$W/wtr_of"
restartOwn "$W/wt_b" 1e-05 "$W/wtr_b"
of "$W/wtr_of"
brae "$W/wtr_b" || { echo "FAIL: brae WTr: $(grep -v NOTICE "$W/wtr_b/log" | tail -1)"; exit 1; }
arm "WTr" "$W/wtr_of" "$W/wtr_b" 1e-05 "3e-05 5e-05" "$B_WT"

# ---- NO, OE -----------------------------------------------------------------------------------------------------------
variant "$W/no" 'updateControl   none;' "U0:internalField:(1 0 0)"
both "$W/no"
arm "NO" "$W/no_of" "$W/no_b" 0 "-" "$B_NO"
variant "$W/oe" 'updateControl   onEnd;' "U0:internalField:(1 0 0)"
both "$W/oe"
arm "OE" "$W/oe_of" "$W/oe_b" 0 "5e-05" "$B_OE"

# ---- MO -----------------------------------------------------------------------------------------------------------
# cellMotionUx.*: OpenFOAM's MO never moves on its last corrector, so never reads cellMotionUxFinal; the UPDATE_ONCE_PER_STEP
# control moves there, where brae, as OpenFOAM, solves on the Final entry and refuses by name without one
variant "$W/mo" "$RT" "fvSolution:nOuterCorrectors:2;fvSolution:moveMeshOuterCorrectors:yes;motionFinal:cellMotionUx:.*"
both "$W/mo"
arm "MO" "$W/mo_of" "$W/mo_b" 0 "1.5e-05 2.5e-05 4e-05 5e-05" "$B_MO"
for v in once zeroed; do
    rm -rf "$W/mo_$v"
    cp -r "$W/mo" "$W/mo_$v"
done
brae "$W/mo_once" BRAE_CONTROL_UPDATE_ONCE_PER_STEP=1 || { echo "FAIL: control MO once"; exit 1; }
brae "$W/mo_zeroed" BRAE_CONTROL_NONUPDATE_SAME_STEP_ZEROED=1 || { echo "FAIL: control MO zeroed"; exit 1; }
ctlred "UPDATE_ONCE_PER_STEP: MO" "$W/mo_of" "$W/mo_once" 0 "$B_MO"
ctlred "NONUPDATE_SAME_STEP_ZEROED: MO" "$W/mo_of" "$W/mo_zeroed" 0 "$B_MO"

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
