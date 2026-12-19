#!/usr/bin/env bash
# fvc::ddtCorr under `backward` across a cyclic pair, against OpenFOAM v2412.
#
# WHAT IT HOLDS. backwardDdtScheme::fvcDdtPhiCorr (backwardDdtScheme.C:738-776) corrects
# (coefft0*phi_o - coefft00*phi_oo) - (Sf & interpolate(coefft0*U_o - coefft00*U_oo)), the coupling coefficient on the single
# old level, on every face where fvcDdtPhiCoeff leaves it -- a cyclic's faces included (ddtScheme.C:175-184 zeroes it only where
# U fixes its value and on a cyclicAMI). On its first step deltaT0_ is GREAT and the form is Euler's. brae refused the
# correction across a cyclic pair under backward at every step, so pimpleFoam/LES/periodicPlaneChannel as shipped did not run.
#
# THE ARM: periodicPlaneChannel as shipped (cyclic both ways, WALE, meanVelocityForce, backward, pRefCell 1001), four steps at
# its own deltaT, fixed, every solve tight: the first in Euler's form, three in backward's. Every entry of p, U and nut on the
# larger of its own and its field's internal scale, rel <= BOUND.
# CONTROL, which must exceed it: BRAE_CONTROL_CYCLIC_BACKWARD_EULER_FORM=1 (Euler's form across the pair at every step).
# MEASURED (Arrhenius 5976091): B1 7.4e-05, the control 1.7e-01. Develop 50b54880 refuses the case by name. With
# meanVelocityForce's correct after the momentum predictor (UEqn.H:23), B1 1.5e-09 (Arrhenius 6903580), so BOUND is 1e-8.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=1e-8
REPORT=${BRAE_CBD_REPORT:-}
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
W=${BRAE_CBD_KEEP:-$(mktemp -d)}
[ -n "${BRAE_CBD_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-96s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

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

# the gate's measure over a comparison file, "<all> <p>": each patch entry on the larger of its own scale and its field's
# internal one (header)
worst()
{
    python3 - "$1" <<'EOF'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
# a missing file, an entry written on one side only, sizes that differ: no rel, and never a pass
worst = float('inf') if len(rows) != len(lines) or not rows else 0.0
pw = 0.0
for r in rows:
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[2] != 'internal':
        sc = max(sc, internal.get((r[0], r[1]), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    worst = max(worst, rel)
    if r[1] == 'p':
        pw = max(pw, rel)
print('%.3e %.3e' % (worst, pw))
EOF
}

# ---- B1: periodicPlaneChannel as shipped
C=$W/B1
mkdir -p "$C"
cp -r "$PC/0.orig" "$PC/constant" "$PC/system" "$C/"
( cd "$C" && blockMesh > log.blockMesh 2>&1 && cp -r 0.orig 0 && rm -rf 0.orig ) \
    || { echo "FAIL: meshing periodicPlaneChannel"; tail -3 "$C/log.blockMesh"; exit 1; }
grep -Eq 'default\s+backward;' "$C/system/fvSchemes" || { echo "FAIL: periodicPlaneChannel is not backward -- the premise moved"; exit 1; }
grep -Eq 'type\s+cyclic;' "$C/constant/polyMesh/boundary" || { echo "FAIL: periodicPlaneChannel has no cyclic pair"; exit 1; }
tighten "$C" 4
cp -r "$C" "$C-of"
cp -r "$C" "$C-br"
( cd "$C-of" && nice -n 10 pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM on periodicPlaneChannel"; tail -5 "$C-of/log"; exit 1; }
T=$(cd "$C-of" && ls -d [0-9]* | grep -E '^[0-9.e+-]+$' | grep -v '^0$' | sort -g | paste -sd,)
judge()   # <dir> <label>: prints the worst entry
{
    python3 "$CMP" "$C-of" "$1" "$T" p U nut > "$1.cmp"
    local m mp
    read -r m mp < <(worst "$1.cmp")
    echo "$m"
}
if ( cd "$C-br" && "$BIN" -case . > log 2>&1 ); then
    m=$(judge "$C-br")
    sed 's/^/      /' "$C-br.cmp"
    if [ -n "$REPORT" ]; then
        say "B1: periodicPlaneChannel, backward, every entry of p,U,nut at $T, rel $m (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$m') <= float('$BOUND') else 1)" \
            && say "B1: periodicPlaneChannel, backward, every entry of p,U,nut at $T within $BOUND (worst $m)" PASS \
            || say "B1: periodicPlaneChannel, backward, every entry of p,U,nut at $T within $BOUND (worst $m)" FAIL
    fi
else
    say "B1: periodicPlaneChannel, backward: brae runs ($(grep -v NOTICE "$C-br/log" | tail -1))" FAIL
fi

cp -r "$C" "$C-ctl"
if ( cd "$C-ctl" && env BRAE_CONTROL_CYCLIC_BACKWARD_EULER_FORM=1 "$BIN" -case . > log 2>&1 ); then
    r=$(judge "$C-ctl")
    if [ -n "$REPORT" ]; then
        say "control CYCLIC_BACKWARD_EULER_FORM: rel $r (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$r') > float('$BOUND') else 1)" \
            && say "control CYCLIC_BACKWARD_EULER_FORM: B1 goes red (rel $r)" PASS \
            || say "control CYCLIC_BACKWARD_EULER_FORM: B1 goes red (rel $r)" FAIL
    fi
else
    say "control CYCLIC_BACKWARD_EULER_FORM: brae ran" FAIL
fi

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
