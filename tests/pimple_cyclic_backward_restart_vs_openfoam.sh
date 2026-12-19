#!/usr/bin/env bash
# A backward restart across a cyclic pair, with meanVelocityForce's state, against OpenFOAM v2412.
#
# WHAT IT HOLDS.
#   1. backwardDdtScheme::fvcDdtPhiCorr reads phi.oldTime().oldTime() on every face, a cyclic pair's included
#      (backwardDdtScheme.C:738-776), and on a restart's first step (time index 2 or more) it takes backward's own form. That
#      level is phi_0 as read when the start holds phi_0 (readOldTimeIfPresent makes phi_0_0 a copy of it, GeometricField.C:
#      130-166), else a copy of phi as it stands (oldTime(), GeometricField.C:944-961). brae refused the step by name on the
#      pair, so pimpleFoam/LES/periodicHill/transient as shipped (restarted from steadyState's 1500) did not run.
#   2. meanVelocityForce's constructor reads its gradient from the start's uniform/<name>Properties (meanVelocityForce.C:
#      104-117) and correct() writes it there at every write time (:49-73, 186). brae read none (gradient 0 at the restart)
#      and wrote none.
#
# THE CASE. incompressible/pimpleFoam/LES/periodicPlaneChannel as shipped (cyclic both ways, WALE, meanVelocityForce, backward,
# pRefCell 1001) at its own fixed deltaT 0.2, every solve tight. OpenFOAM runs four steps written every step (C). Both codes then
# restart from OpenFOAM's 0.4 (index 2, its U_0 and phi_0, its gradient) to 0.8.
#
# ARMS, every entry of p, U and nut on its own scale (tests/pimple_entry_compare.py) within BOUND
#   R1  from OpenFOAM's 0.4 as written: brae against OpenFOAM's continuous run at 0.6 and 0.8
#   R0  from OpenFOAM's 0.4 with U_0 and phi_0 removed (the levels then copies, as at periodicHill's start): brae against
#       OpenFOAM's run from the same start
#   W   brae's own 0.4 (two steps from 0) holds uniform/momentumSourceProperties with OpenFOAM's gradient (relative 1e-8),
#       and brae restarted from it is within BOUND of OpenFOAM's continuous run at 0.6 and 0.8
# PREMISES: OpenFOAM's 0.4 holds U_0, phi_0 and a nonzero gradient; OpenFOAM's restart R1 equals its continuous run; its R0
# differs from it.
# CONTROLS, each must go red on the arm it guards:
#   BRAE_CONTROL_MVF_GRADIENT_UNREAD=1           R1, the gradient starts from 0
#   BRAE_CONTROL_CN_PAIR_PHI0_UNREAD=1           R1, the pair's old-old flux a copy of phi rather than phi_0 as read
#   BRAE_CONTROL_MVF_PREDICTOR_CORRECT_OMITTED=1 R1, no meanVelocityForce correct after the momentum predictor (UEqn.H:23)
#   BRAE_CONTROL_BACKWARD_RESTART_PAIR_REFUSED=1 R0, refused by name, as before
# MEASURED (Arrhenius 6902320, every solve tight): R1 1.5e-10, R0 2.2e-10, W restart 5.4e-10, W gradient rel 1.6e-11; OpenFOAM's
# R0 off its continuous run 0.11. Controls: MVF_GRADIENT_UNREAD 7.8e-4, CN_PAIR_PHI0_UNREAD 0.39, MVF_PREDICTOR_CORRECT_OMITTED
# 1.6e-5 (Arrhenius 6903580). BOUND 1e-8 is 18x the worst arm.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_CBR_BOUND:-1e-8}
REPORT=${BRAE_CBR_REPORT:-}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TROOT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
PC="$TROOT/incompressible/pimpleFoam/LES/periodicPlaneChannel"
[ -d "$PC/system" ] || { echo "SKIP: no periodicPlaneChannel tutorial at $PC"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_CBR_KEEP:-$(mktemp -d)}
[ -n "${BRAE_CBR_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
over() { python3 -c "import sys; sys.exit(0 if float('$1') > float('$2') else 1)"; }

# controlDict: <start> to <end>, fixed deltaT, written every step at full precision, no function objects; fvSolution: tight
setup()   # <case> <startTime> <endTime>
{
    python3 - "$1" "$2" "$3" <<'EOF'
import re, sys
c, t0, t1 = sys.argv[1], sys.argv[2], sys.argv[3]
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
for key, v in (('startFrom', 'startTime'), ('startTime', t0), ('endTime', t1), ('writeControl', 'timeStep'),
               ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17')):
    s, k = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', s)
    assert k == 1, key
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

# the worst entry of a comparison file (every line of it must carry a rel)
worst()
{
    python3 - "$1" <<'EOF'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
w = float('inf') if len(rows) != len(lines) or not rows else 0.0
for r in rows:
    w = max(w, float(r[r.index('rel') + 1]))
print('%.3e' % w)
EOF
}

gradient() { sed -n 's/^gradient[ \t]\+\([^;]*\);.*/\1/p' "$1" | head -1; }

# ---- C: OpenFOAM, four steps from 0
C=$W/C
mkdir -p "$C"
cp -r "$PC/0.orig" "$PC/constant" "$PC/system" "$C/"
( cd "$C" && blockMesh > log.blockMesh 2>&1 && cp -r 0.orig 0 && rm -rf 0.orig ) \
    || { echo "FAIL: meshing periodicPlaneChannel"; tail -3 "$C/log.blockMesh"; exit 1; }
grep -Eq 'default\s+backward;' "$C/system/fvSchemes" || { echo "FAIL: periodicPlaneChannel is not backward -- the premise moved"; exit 1; }
grep -Eq 'type\s+cyclic;' "$C/constant/polyMesh/boundary" || { echo "FAIL: periodicPlaneChannel has no cyclic pair"; exit 1; }
grep -q meanVelocityForce "$C/constant/fvOptions" || { echo "FAIL: periodicPlaneChannel has no meanVelocityForce -- the premise moved"; exit 1; }
setup "$C" 0 0.8
cp -r "$C" "$W/Wb"
( cd "$C" && nice -n 10 pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM on periodicPlaneChannel"; tail -5 "$C/log"; exit 1; }
S=$C/0.4
G=$S/uniform/momentumSourceProperties
if [ -f "$S/U_0" ] && [ -f "$S/phi_0" ] && [ -f "$G" ] && over "$(python3 -c "print(abs(float('$(gradient "$G")')))")" 0
then
    say "premise: OpenFOAM's 0.4 holds U_0, phi_0 and a gradient ($(gradient "$G"))" PASS
else
    say "premise: OpenFOAM's 0.4 holds U_0, phi_0 and a gradient" FAIL
fi

mkstart()   # <case>: a case starting from OpenFOAM's 0.4
{
    mkdir -p "$1"
    cp -r "$C/constant" "$C/system" "$1/"
    cp -r "$S" "$1/0.4"
    setup "$1" 0.4 0.8
}
judge()   # <reference case> <case>: the worst entry of p, U, nut at 0.6 and 0.8
{
    python3 "$CMP" "$1" "$2" 0.6,0.8 p U nut > "$2.cmp"
    worst "$2.cmp"
}
arm()   # <label> <reference> <case> [env...]: brae on the case, judged against the reference
{
    local label=$1 ref=$2 c=$3
    shift 3
    if ( cd "$c" && env "$@" "$BIN" -case . > log 2>&1 ); then
        judge "$ref" "$c"
    else
        echo "ran-not"
    fi
}
verdict()   # <label> <worst>
{
    if [ "$2" = ran-not ]; then
        say "$1: brae runs ($(grep -v NOTICE "$3/log" 2>/dev/null | tail -1 | cut -c1-80))" FAIL
    elif [ -n "$REPORT" ]; then
        say "$1: rel $2 (report only)" INFO
    else
        over "$2" "$BOUND" && say "$1 within $BOUND (worst $2)" FAIL || say "$1 within $BOUND (worst $2)" PASS
    fi
}
control()   # <label> <worst>: a control must go red
{
    if [ "$2" = ran-not ]; then
        say "$1: brae refused" FAIL
    elif [ -n "$REPORT" ]; then
        say "$1: rel $2 (report only)" INFO
    else
        over "$2" "$BOUND" && say "$1 goes red (rel $2)" PASS || say "$1 goes red (rel $2)" FAIL
    fi
}

# ---- premises on OpenFOAM's own restarts
mkstart "$W/R1-of"
( cd "$W/R1-of" && nice -n 10 pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM restarted"; tail -5 "$W/R1-of/log"; exit 1; }
r=$(judge "$C" "$W/R1-of")
over "$r" 1e-12 && say "premise: OpenFOAM's restart from its 0.4 equals its continuous run (rel $r)" FAIL \
                || say "premise: OpenFOAM's restart from its 0.4 equals its continuous run (rel $r)" PASS
mkstart "$W/R0-of"
rm -f "$W/R0-of/0.4/"*_0
( cd "$W/R0-of" && nice -n 10 pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM restarted without _0"; tail -5 "$W/R0-of/log"; exit 1; }
r=$(judge "$C" "$W/R0-of")
over "$r" "$BOUND" && say "premise: without U_0 and phi_0 OpenFOAM's restart leaves its continuous run (rel $r)" PASS \
                   || say "premise: without U_0 and phi_0 OpenFOAM's restart leaves its continuous run (rel $r)" FAIL

# ---- R1, R0
mkstart "$W/R1"
cp -r "$W/R1" "$W/R1-ctl-grad"
cp -r "$W/R1" "$W/R1-ctl-phi0"
cp -r "$W/R1" "$W/R1-ctl-pred"
verdict "R1: from OpenFOAM's 0.4 as written, against its continuous run" "$(arm R1 "$C" "$W/R1")" "$W/R1"
mkstart "$W/R0"
rm -f "$W/R0/0.4/"*_0
cp -r "$W/R0" "$W/R0-ctl"
verdict "R0: from OpenFOAM's 0.4 without U_0 and phi_0, against OpenFOAM's run from it" "$(arm R0 "$W/R0-of" "$W/R0")" "$W/R0"

# ---- W: brae's own write at 0.4, and its restart from it
Wb=$W/Wb
python3 - "$Wb" <<'EOF'
import re, sys
p = sys.argv[1] + '/system/controlDict'
s = open(p).read()
s = re.sub(r'(?m)^endTime\s[^;]*;', 'endTime         0.4;', s)
open(p, 'w').write(s)
EOF
if ( cd "$Wb" && "$BIN" -case . > log 2>&1 ) && [ -f "$Wb/0.4/uniform/momentumSourceProperties" ]; then
    gb=$(gradient "$Wb/0.4/uniform/momentumSourceProperties")
    d=$(python3 -c "g = float('$(gradient "$G")'); print('%.3e' % (abs(float('$gb') - g) / abs(g)))")
    over "$d" 1e-8 && say "W: brae's 0.4 gradient $gb, OpenFOAM's $(gradient "$G") (rel $d)" FAIL \
                   || say "W: brae's 0.4 gradient $gb, OpenFOAM's $(gradient "$G") (rel $d)" PASS
    setup "$Wb" 0.4 0.8
    verdict "W: brae restarted from its own 0.4, against OpenFOAM's continuous run" "$(arm W "$C" "$Wb")" "$Wb"
else
    say "W: brae writes 0.4/uniform/momentumSourceProperties" FAIL
fi

# ---- controls
control "control MVF_GRADIENT_UNREAD on R1" "$(arm ctl "$C" "$W/R1-ctl-grad" BRAE_CONTROL_MVF_GRADIENT_UNREAD=1)"
control "control CN_PAIR_PHI0_UNREAD on R1" "$(arm ctl "$C" "$W/R1-ctl-phi0" BRAE_CONTROL_CN_PAIR_PHI0_UNREAD=1)"
control "control MVF_PREDICTOR_CORRECT_OMITTED on R1" "$(arm ctl "$C" "$W/R1-ctl-pred" BRAE_CONTROL_MVF_PREDICTOR_CORRECT_OMITTED=1)"
if ( cd "$W/R0-ctl" && env BRAE_CONTROL_BACKWARD_RESTART_PAIR_REFUSED=1 "$BIN" -case . > log 2>&1 ); then
    say "control BACKWARD_RESTART_PAIR_REFUSED on R0: refused by name" FAIL
else
    grep -q "a restart's first step" "$W/R0-ctl/log" \
        && say "control BACKWARD_RESTART_PAIR_REFUSED on R0: refused by name" PASS \
        || say "control BACKWARD_RESTART_PAIR_REFUSED on R0: refused by name ($(tail -1 "$W/R0-ctl/log" | cut -c1-60))" FAIL
fi

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
