#!/usr/bin/env bash
# pimpleFoam/LES/periodicHill/transient on a coarsened mesh, restarted as the tutorial restarts it, against OpenFOAM v2412.
#
# WHAT IT HOLDS, four things the shipped case needs:
#   1. SpalartAllmarasBase's Cb2 term takes fvc::grad(nuTilda) (SpalartAllmarasBase.C:471), whose Gauss sum carries every
#      patch's face value, a cyclic pair's interpolated across it (gaussGrad.C:89-101). brae's left the pair's faces out:
#      on the shipped case nuTilda was 9.3x OpenFOAM's beside both pairs at step 50 and the run diverged at step 88.
#   2. meanVelocityForce reads its gradient from the start's uniform/<name>Properties (meanVelocityForce.C:104-117), and
#      corrects U after the momentum predictor's solve as well as after every pressure corrector (UEqn.H:23, pEqn.H's last
#      line); brae corrected after the correctors only, and H() read the uncorrected zone (U 8.5e-05 rms off on the zone at
#      the shipped case's first step, every solve tight).
#   3. The start is steadyState's last iteration (index 2 or more, no U_0 or phi_0): backward takes its own form on the
#      first step, across the cyclic pairs too (backwardDdtScheme.C:738-776), with the old-old levels copies of the old
#      ones (GeometricField.C:944-961). brae refused that step by name.
#
# THE CASE. The tutorial's steadyState mesh (one block, the hill as #codeStream edges) at 50 x 40 x 20 instead of
# 200 x 160 x 80, its topoSet (inletCellZone); OpenFOAM's simpleFoam on steadyState's settings to NSTEADY iterations (the
# start: nuTilda developed, a gradient written); then the transient's own constant/ and system/ (SpalartAllmarasIDDES,
# IDDESDelta, DEShybrid, meanVelocityForce on inletCellZone, backward, cyclic both ways) for NSTEPS steps at its deltaT,
# every solve tight, written every step, no function objects.
#
# ARM T: brae against OpenFOAM from the same start, every entry of p, U, nuTilda and nut on its own scale
# (tests/pimple_entry_compare.py) at every step, within BOUND.
# PREMISE: the start holds a nonzero gradient and uniform/time with an index of 2 or more, and no U_0 or phi_0.
# CONTROLS, each must go red:
#   BRAE_CONTROL_SA_GRAD_PAIR_OMITTED=1          the pair's faces left out of grad(nuTilda)
#   BRAE_CONTROL_MVF_GRADIENT_UNREAD=1           the gradient starts from 0
#   BRAE_CONTROL_MVF_PREDICTOR_CORRECT_OMITTED=1 no correct after the momentum predictor
#   BRAE_CONTROL_BACKWARD_RESTART_PAIR_REFUSED=1 the first step refused by name
# MEASURED (Arrhenius 6902320, NSTEADY 300, NSTEPS 10): T worst 2.6e-9 (nut beside the hills). Controls: SA_GRAD_PAIR_OMITTED
# 1.0e-2 (growing 7e-4 a step), MVF_GRADIENT_UNREAD 7.6e-2, MVF_PREDICTOR_CORRECT_OMITTED 1.2e-6. BOUND 1e-7 is 39x the worst
# step and 11x below the smallest control.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM (and a compiler for #codeStream), a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_PH_BOUND:-1e-7}
REPORT=${BRAE_PH_REPORT:-}
NSTEADY=${BRAE_PH_NSTEADY:-300}
NSTEPS=${BRAE_PH_NSTEPS:-10}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TROOT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
PH="$TROOT/incompressible/pimpleFoam/LES/periodicHill"
[ -d "$PH/transient/system" ] || { echo "SKIP: no periodicHill tutorial at $PH"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_PH_KEEP:-$(mktemp -d)}
[ -n "${BRAE_PH_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
over() { python3 -c "import sys; sys.exit(0 if float('$1') > float('$2') else 1)"; }

# ---- the start: steadyState coarsened, NSTEADY iterations of OpenFOAM's simpleFoam
S=$W/steady
mkdir -p "$S"
cp -r "$PH/steadyState/0.orig" "$PH/steadyState/constant" "$PH/steadyState/system" "$S/"
sed -i 's/(200 160 80)/(50 40 20)/' "$S/system/blockMeshDict"
grep -q '(50 40 20)' "$S/system/blockMeshDict" || { echo "FAIL: steadyState's blockMeshDict moved (no 200 160 80 block)"; exit 1; }
sed -i -E "s/^(endTime[ \t]+)[^;]*;/\1$NSTEADY;/; s/^(writeInterval[ \t]+)[^;]*;/\1$NSTEADY;/; s/^(writeFormat[ \t]+)[^;]*;/\1ascii;/; s/^(writePrecision[ \t]+)[^;]*;/\1 17;/" \
    "$S/system/controlDict"
if ! ( cd "$S" && blockMesh > log.blockMesh 2>&1 ); then
    grep -qi "codeStream\|compil\|wmake" "$S/log.blockMesh" && { echo "SKIP: blockMesh cannot build the hill's #codeStream here"; exit 77; }
    echo "FAIL: blockMesh"
    tail -5 "$S/log.blockMesh"
    exit 1
fi
( cd "$S" && topoSet > log.topoSet 2>&1 && cp -r 0.orig 0 && simpleFoam > log.simpleFoam 2>&1 ) \
    || { echo "FAIL: OpenFOAM's steadyState"; tail -5 "$S/log.simpleFoam" "$S/log.topoSet" 2>/dev/null; exit 1; }
T0=$NSTEADY
[ -d "$S/$T0" ] || { echo "FAIL: steadyState wrote no $T0"; exit 1; }
G=$S/$T0/uniform/momentumSourceProperties
idx=$(sed -n 's/^index[ \t]\+\([0-9]*\);.*/\1/p' "$S/$T0/uniform/time" 2>/dev/null)
g=$(sed -n 's/^gradient[ \t]\+\([^;]*\);.*/\1/p' "$G" 2>/dev/null)
if [ -n "$g" ] && [ "${idx:-0}" -ge 2 ] && [ ! -e "$S/$T0/U_0" ] && [ ! -e "$S/$T0/phi_0" ] && over "$(python3 -c "print(abs($g))")" 0
then
    say "premise: the start $T0 holds index $idx, gradient $g, no U_0 or phi_0" PASS
else
    say "premise: the start $T0 holds index >= 2 ($idx), a gradient ($g), no U_0 or phi_0" FAIL
fi

# ---- the transient's own settings on that start
C=$W/T
mkdir -p "$C/constant"
cp -r "$PH/transient/system" "$C/"
cp -r "$PH/transient/constant/." "$C/constant/"
cp -r "$S/constant/polyMesh" "$C/constant/"
cp -r "$S/$T0" "$C/$T0"
python3 - "$C" "$T0" "$NSTEPS" <<'EOF'
import re, sys
c, t0, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
p = c + '/system/controlDict'
s = open(p).read()
dt = float(re.search(r'(?m)^deltaT\s+([^;]+);', s).group(1))
if '\nfunctions' in s:
    i = s.index('\nfunctions')
    j = s.index('{', i)
    d = 0
    for k in range(j, len(s)):
        d += {'{': 1, '}': -1}.get(s[k], 0)
        if d == 0:
            break
    s = s[:i] + s[k + 1:]
for key, v in (('startFrom', 'startTime'), ('startTime', t0), ('endTime', repr(round(float(t0) + n * dt, 10))),
               ('writeControl', 'timeStep'), ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17'),
               ('purgeWrite', '0')):
    s, k = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', s)
    assert k == 1, key
open(p, 'w').write(s)
f = c + '/system/fvSolution'
t = open(f).read()
i = t.index('solvers')
j = t.index('SIMPLE')
blk = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', t[i:j])
blk = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', blk)
blk = re.sub(r'(\bsolver\s+[^;]+;)', r'\g<1>\n        maxIter         5000;', blk)
open(f, 'w').write(t[:i] + blk + t[j:])
EOF
grep -q SpalartAllmarasIDDES "$C/constant/turbulenceProperties" || { echo "FAIL: the transient is not SpalartAllmarasIDDES -- the premise moved"; exit 1; }
cp -r "$C" "$C-of"
( cd "$C-of" && nice -n 10 pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM's transient"; tail -5 "$C-of/log"; exit 1; }
TS=$(cd "$C-of" && ls -d [0-9]* | grep -E '^[0-9.e+-]+$' | grep -vx "$T0" | sort -g | paste -sd,)

judge()   # <case>: per step, the worst entry of p, U, nuTilda, nut; then the worst over all
{
    python3 "$CMP" "$C-of" "$1" "$TS" p U nuTilda nut > "$1.cmp"
    python3 - "$1.cmp" <<'EOF'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
w = float('inf') if len(rows) != len(lines) or not rows else 0.0
per = {}
for r in rows:
    v = float(r[r.index('rel') + 1])
    w = max(w, v)
    if v >= per.get(r[0], (-1.0, ''))[0]:
        per[r[0]] = (v, r[1] + '/' + r[2])
sys.stderr.write(' '.join('%s:%.1e(%s)' % (t, v, e) for t, (v, e) in sorted(per.items(), key=lambda x: float(x[0]))) + '\n')
print('%.3e' % w)
EOF
}
run()   # <case> [env...]: brae, then its worst entry, or ran-not
{
    local c=$1
    shift
    if ( cd "$c" && env "$@" "$BIN" -case . > log 2>&1 ); then
        judge "$c" 2> "$c.steps"
    else
        echo ran-not
    fi
}

cp -r "$C" "$C-br"
cp -r "$C" "$C-ctl-grad"
cp -r "$C" "$C-ctl-mvf"
cp -r "$C" "$C-ctl-pred"
cp -r "$C" "$C-ctl-pair"
m=$(run "$C-br")
[ -f "$C-br.steps" ] && sed 's/^/      per step: /' "$C-br.steps"
if [ "$m" = ran-not ]; then
    say "T: brae runs the coarse periodicHill ($(grep -v NOTICE "$C-br/log" | tail -1 | cut -c1-80))" FAIL
elif [ -n "$REPORT" ]; then
    say "T: every entry of p, U, nuTilda, nut over $NSTEPS steps, rel $m (report only)" INFO
else
    over "$m" "$BOUND" && say "T: every entry of p, U, nuTilda, nut over $NSTEPS steps within $BOUND (worst $m)" FAIL \
                       || say "T: every entry of p, U, nuTilda, nut over $NSTEPS steps within $BOUND (worst $m)" PASS
fi
for ctl in SA_GRAD_PAIR_OMITTED:grad MVF_GRADIENT_UNREAD:mvf MVF_PREDICTOR_CORRECT_OMITTED:pred; do
    r=$(run "$C-ctl-${ctl#*:}" "BRAE_CONTROL_${ctl%:*}=1")
    [ -f "$C-ctl-${ctl#*:}.steps" ] && sed 's/^/      per step: /' "$C-ctl-${ctl#*:}.steps"
    if [ "$r" = ran-not ]; then
        say "control ${ctl%:*}: brae runs" FAIL
    elif [ -n "$REPORT" ]; then
        say "control ${ctl%:*}: rel $r (report only)" INFO
    else
        over "$r" "$BOUND" && say "control ${ctl%:*}: T goes red (rel $r)" PASS || say "control ${ctl%:*}: T goes red (rel $r)" FAIL
    fi
done
if ( cd "$C-ctl-pair" && env BRAE_CONTROL_BACKWARD_RESTART_PAIR_REFUSED=1 "$BIN" -case . > log 2>&1 ); then
    say "control BACKWARD_RESTART_PAIR_REFUSED: refused by name" FAIL
else
    grep -q "a restart's first step" "$C-ctl-pair/log" \
        && say "control BACKWARD_RESTART_PAIR_REFUSED: refused by name" PASS \
        || say "control BACKWARD_RESTART_PAIR_REFUSED: refused by name ($(tail -1 "$C-ctl-pair/log" | cut -c1-60))" FAIL
fi

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
