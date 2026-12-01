#!/usr/bin/env bash
# fixedFluxPressure on pimpleFoam's device driver, against OpenFOAM v2412.
#
# WHAT IT HOLDS. pEqn.H calls constrainPressure(p, U, phiHbyA, rAtU(), MRF) after adjustPhi and the SIMPLEC flux, and each
# fixedFluxPressure face takes the gradient (phiHbyA_b - (Sf_b & U_b))/(magSf_b * rAtU_b) (constrainPressure.C:60-77). The
# driver refused the patch, because it never ran constrainPressure. Where U fixes the value the two fluxes are the same number
# (constrainHbyA puts U_b in HbyA_b and ddtCorr is zero there), so on a no-slip wall the gradient is zero, the same as
# zeroGradient. A slip or symmetry U gives zero as well (slip is not assignable; symmetry's HbyA carries the projection). Only a
# U condition that lets HbyA through -- zeroGradient, an inletOutlet's outflow -- makes it move: there HbyA_b = rAU_P*H_P and
# U_b = U_P.
#
# THE ARMS. pimpleFoam/RAS/pitzDaily (kEpsilon), its own deltaT 1e-4 fixed for 3 steps, every solve tight:
#   F1  p fixedFluxPressure on the outlet, where U is zeroGradient; p fixedValue 0 at the inlet takes the reference
#   F2  p fixedFluxPressure on both walls (noSlip U): the gradient is zero, as zeroGradient
#
# NOT HERE: pimpleFoam/RAS/rotatingFanInRoom, the tutorial that carries fixedFluxPressure (on walls whose U fixes the value, so
# its gradient is zero). brae now runs it, and it is 1e-2 (p) to 2.4e-1 (nut) off OpenFOAM by its second step, with its cyclicAMI
# patch values written `uniform 0` (Arrhenius 5952489): a rotating-AMI kOmegaSST gap of its own, not this boundary condition's.
#
# CHECKS, each entry of p, U, k, epsilon and nut at each step on its own scale (nut's patch entries on nut's internal one):
# rel <= BOUND; and each patch's written `gradient` on its own scale: rel <= GBOUND. The gradient is a difference of two fluxes
# about a million times its size, so it carries their round-off: OpenFOAM against itself (p by GAMG and by PCG with DIC) differs
# there by 1.5e-02 at this deltaT and 8.5e-02 at 1e-5, where every field agrees to 1e-10 (Arrhenius 5954595). CONTROL, which
# must exceed GBOUND on F1's outlet gradient: BRAE_CONTROL_FIXED_FLUX_PRESSURE_FROZEN=1 (the file's gradient, never updated).
# MEASURED (Arrhenius 5954595, deltaT 1e-4): F1 fields 7.1e-11, outlet gradient 1.3e-02; the control 1.0. F2 at 1e-5:
# 2.7e-09, its gradients zero in both codes (5954350).
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_FFP_BOUND:-1e-8}
GBOUND=${BRAE_FFP_GRADIENT_BOUND:-1e-1}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TROOT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
PITZ="$TROOT/incompressible/pimpleFoam/RAS/pitzDaily"
[ -d "$PITZ/system" ] || { echo "SKIP: no pimpleFoam/RAS/pitzDaily tutorial at $PITZ"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_FFP_KEEP:-$(mktemp -d)}
[ -n "${BRAE_FFP_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-96s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

# controlDict: fixed deltaT, three steps written at full precision, no function objects; fvSolution: every solve tight
tighten()   # <case> <deltaT>
{
    python3 - "$1" "$2" <<'EOF'
import re, sys
c, dt = sys.argv[1:3]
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
end = '%.10g' % (3 * float(dt))
for key, v in (('startFrom', 'startTime'), ('startTime', '0'), ('endTime', end), ('deltaT', dt), ('writeControl', 'timeStep'),
               ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17'), ('adjustTimeStep', 'no')):
    s, n = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', s)
    assert n == 1, key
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
# one patch's block in a field file, replaced by <body>
setpatch()   # <file> <patch> <body>
{
    python3 - "$1" "$2" "$3" <<'EOF'
import re, sys
p, name, body = sys.argv[1:4]
s = open(p).read()
m = re.search(r'\n(\s*)%s\s*\{[^}]*\}' % re.escape(name), s)
assert m, name
ind = m.group(1)
s = s[:m.start()] + '\n' + ind + name + '\n' + ind + '{\n' + ind + '    ' + body + '\n' + ind + '}' + s[m.end():]
open(p, 'w').write(s)
EOF
}

# ---- pitzDaily
mkdir -p "$W/pitz"
cp -r "$PITZ/0" "$PITZ/constant" "$PITZ/system" "$W/pitz/"
grep -q 'type            zeroGradient;' "$W/pitz/0/U" && grep -A2 '^    outlet' "$W/pitz/0/p" | grep -q fixedValue \
    || { echo "FAIL: pitzDaily's outlet moved -- the gate's premise moved"; exit 1; }
( cd "$W/pitz" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; tail -5 "$W/pitz/log.blockMesh"; exit 1; }
tighten "$W/pitz" 1e-4
for a in F1 F2; do cp -r "$W/pitz" "$W/$a"; done
setpatch "$W/F1/0/p" inlet 'type            fixedValue;
        value           uniform 0;'
setpatch "$W/F1/0/p" outlet 'type            fixedFluxPressure;
        value           uniform 0;'
for w in upperWall lowerWall; do
    setpatch "$W/F2/0/p" "$w" 'type            fixedFluxPressure;
        value           uniform 0;'
done
[ "$(grep -c fixedFluxPressure "$W/F1/0/p")" = 1 ] && [ "$(grep -c fixedFluxPressure "$W/F2/0/p")" = 2 ] \
    || { echo "FAIL: staging (fixedFluxPressure patches)"; exit 1; }


ofrun() { ( cd "$1" && nice -n 10 pimpleFoam > log 2>&1 ); }
brrun() { local d=$1; shift; ( cd "$d" && env "$@" "$BIN" -case . > log 2>&1 ); }
fields() { echo "p U k epsilon nut"; }
times() { ( cd "$1" && ls -d [0-9]* | grep -E '^[0-9.e+-]+$' | grep -v '^0$' | sort -g | head -3 | paste -sd, ); }

# the gate's measure over a comparison file, printed as "<fields> <gradients>": nut's patch entries on the larger of their own
# scale and nut's internal one; a written `gradient` on its own
worst()
{
    python3 - "$1" <<'EOF'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
# a missing file, an entry written on one side only, sizes that differ: no rel, and never a pass
worst = float('inf') if len(rows) != len(lines) or not rows else 0.0
gworst = 0.0
for r in rows:
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[1] == 'nut' and r[2] != 'internal':
        sc = max(sc, internal.get((r[0], 'nut'), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    if r[2].endswith('.gradient'):
        gworst = max(gworst, rel)
    else:
        worst = max(worst, rel)
print('%.3e %.3e' % (worst, gworst))
EOF
}

for a in F1 F2; do
    cp -r "$W/$a" "$W/$a-of"
    cp -r "$W/$a" "$W/$a-br"
    ofrun "$W/$a-of" || { echo "FAIL: OpenFOAM $a"; tail -5 "$W/$a-of/log"; exit 1; }
    brrun "$W/$a-br" || { say "$a: brae runs" FAIL; grep -v NOTICE "$W/$a-br/log" | tail -3 | sed 's/^/      /'; continue; }
    T=$(times "$W/$a-of")
    # shellcheck disable=SC2046
    python3 "$CMP" "$W/$a-of" "$W/$a-br" "$T" $(fields $a) > "$W/$a.cmp"
    sed 's/^/      /' "$W/$a.cmp"
    read -r m mg < <(worst "$W/$a.cmp")
    if [ "$BOUND" = report ]; then
        say "$a: worst entry over steps $T, rel $m; worst gradient $mg (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$m') <= float('$BOUND') else 1)" \
            && say "$a: every entry of $(fields $a | tr ' ' ',') at $T within $BOUND (worst $m)" PASS \
            || say "$a: every entry of $(fields $a | tr ' ' ',') at $T within $BOUND (worst $m)" FAIL
        python3 -c "import sys; sys.exit(0 if float('$mg') <= float('$GBOUND') else 1)" \
            && say "$a: every written p gradient at $T within $GBOUND (worst $mg)" PASS \
            || say "$a: every written p gradient at $T within $GBOUND (worst $mg)" FAIL
    fi
done

controlWorst()   # <name> <arm>: the arm's worst entry by the gate's measure
{
    local name=$1 arm=$2
    rm -rf "$W/$arm-$name"
    cp -r "$W/$arm" "$W/$arm-$name"
    brrun "$W/$arm-$name" "BRAE_CONTROL_$name=1" || { say "control $name: brae ran" FAIL; return; }
    # shellcheck disable=SC2046
    python3 "$CMP" "$W/$arm-of" "$W/$arm-$name" "$(times "$W/$arm-of")" $(fields $arm) > "$W/$arm-$name.cmp"
    local r rg
    read -r r rg < <(worst "$W/$arm-$name.cmp")
    python3 -c "import sys; sys.exit(0 if '$rg' and float('$rg') > float('$GBOUND') else 1)" \
        && say "control $name: $arm's written p gradient goes red (rel $rg; fields $r)" PASS \
        || say "control $name: $arm's written p gradient goes red (rel ${rg:-none}; fields $r)" FAIL
}
controlWorst FIXED_FLUX_PRESSURE_FROZEN F1

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
