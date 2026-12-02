#!/usr/bin/env bash
# leastSquares gradients on pimpleFoam's device driver, against OpenFOAM v2412.
#
# WHAT IT HOLDS. Each fvc::grad OpenFOAM's pimpleFoam step takes looks its scheme up by the gradient's name, then a quoted
# entry, then `default` (fvcGrad.C, schemesLookupDetail.C:76-89). `leastSquares` is leastSquaresGrad.C's fit over each cell's
# faces with the inverse-distance weighted vectors of leastSquaresVectors.C; `cellLimited leastSquares <k>` limits that fit
# (cellLimitedGrad.C calls the base scheme first). The driver computed every gradient as Gauss and refused a case that named
# leastSquares; it now fits grad(p), grad(U), the turbulence fields' gradients and the gradient a linearUpwind entry names, each
# limited where its Gauss gradient is, on a mesh with no coupled interface, and refuses the rest by name.
#
# THE ARMS. pimpleFoam/RAS/pitzDaily, its own deltaT 1e-4 fixed for 3 steps, every solve tight. pitzDaily's laplacians are
# `corrected` on a mesh that is not orthogonal, so the non-orthogonal correction takes grad(U), grad(k) and grad(epsilon), and
# div(phi,U) is `Gauss linearUpwind grad(U)`:
#   L1  kEpsilon, gradSchemes `default leastSquares`
#   L2  kEpsilon, `default cellLimited leastSquares 1` with `grad(p) leastSquares` (no limiter follows grad(p) here), and
#       div(phi,k|epsilon) `Gauss limitedLinear 1`, whose limiter takes grad(k) and grad(epsilon)
#   L3  SpalartAllmaras (nutUSpaldingWallFunction on the walls, `wallDist meshWave`), `default leastSquares`: the Cb2 term's
#       grad(nuTilda)
# REFUSALS, at start-up and by name: R1 L1 with `grad(p) cellLimited leastSquares 1` (this driver limits no grad(p)); R2
# pimpleFoam/LES/periodicPlaneChannel, whose cyclic pairs no least-squares fit here carries, through `brae check`, and its
# pair: the same case on its own Gauss schemes is not refused for a gradient. R2's case is also pure LES (WALE), which the
# fit is refused under too; the mesh's reason is the one named, which is what R2 checks (Arrhenius 6020346 named the model's
# before the order was fixed).
#
# CHECKS. Each entry of every field at each step on its own scale (nut's patch entries on nut's internal one): rel <= BOUND,
# 2e-9, a decade above the worst measured (Arrhenius 6020033: L1 1.98e-10, L2 1.82e-10; L3 below). BRAE_LSQ_BOUND=report
# reports without judging.
# CONTROL, each arm: BRAE_CONTROL_LSQ_AS_GAUSS=1 (every leastSquares gradient taken as Gauss, its limiter kept -- the driver
# before the fit) must exceed BOUND.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binaries.

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
CLI="${BRAE_CLI_BIN:-$ROOT/build/brae}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_LSQ_BOUND:-2e-9}

[ -x "$BIN" ] || { echo "SKIP: no brae_pimpleFoam at $BIN"; exit 77; }
[ -x "$CLI" ] || { echo "SKIP: no brae at $CLI"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TROOT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
PITZ="$TROOT/incompressible/pimpleFoam/RAS/pitzDaily"
PPC="$TROOT/incompressible/pimpleFoam/LES/periodicPlaneChannel"
[ -d "$PITZ/system" ] || { echo "SKIP: no pimpleFoam/RAS/pitzDaily tutorial at $PITZ"; exit 77; }
[ -d "$PPC/system" ] || { echo "SKIP: no pimpleFoam/LES/periodicPlaneChannel tutorial at $PPC"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_LSQ_KEEP:-$(mktemp -d)}
[ -n "${BRAE_LSQ_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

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
# the gradSchemes block of <case> replaced by <entries>
setgrad()   # <case> <entries>
{
    python3 - "$1" "$2" <<'EOF'
import re, sys
c, body = sys.argv[1:3]
p = c + '/system/fvSchemes'
s = open(p).read()
s2, n = re.subn(r'gradSchemes\s*\{[^}]*\}', 'gradSchemes\n{\n' + body + '\n}', s)
assert n == 1
open(p, 'w').write(s2)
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
grep -q 'div(phi,U) *Gauss linearUpwind grad(U);' "$W/pitz/system/fvSchemes" \
    && grep -q 'default *Gauss linear corrected;' "$W/pitz/system/fvSchemes" \
    || { echo "FAIL: pitzDaily's schemes moved -- the gate's premise moved"; exit 1; }
( cd "$W/pitz" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; tail -5 "$W/pitz/log.blockMesh"; exit 1; }
tighten "$W/pitz" 1e-4
for a in L1 L2 L3; do cp -r "$W/pitz" "$W/$a"; done
setgrad "$W/L1" '    default         leastSquares;'
setgrad "$W/L2" '    default         cellLimited leastSquares 1;
    grad(p)         leastSquares;'
sed -i 's/^\( *turbulence *\)Gauss upwind;/\1Gauss limitedLinear 1;/' "$W/L2/system/fvSchemes"
grep -q 'turbulence *Gauss limitedLinear 1;' "$W/L2/system/fvSchemes" || { echo "FAIL: staging (L2 limitedLinear)"; exit 1; }
setgrad "$W/L3" '    default         leastSquares;'
sed -i 's/^\( *RASModel *\)kEpsilon;/\1SpalartAllmaras;/' "$W/L3/constant/turbulenceProperties"
grep -q 'RASModel *SpalartAllmaras;' "$W/L3/constant/turbulenceProperties" || { echo "FAIL: staging (L3 model)"; exit 1; }
# SpalartAllmaras takes the wall distance, whose method fvSchemes names (wallDist.C); pitzDaily's kEpsilon needs none
grep -q wallDist "$W/L3/system/fvSchemes" && { echo "FAIL: staging (pitzDaily now names a wallDist)"; exit 1; }
printf '\nwallDist\n{\n    method          meshWave;\n}\n' >> "$W/L3/system/fvSchemes"
# ...and nuTilda's solve: pitzDaily's entries cover (U|k|epsilon)
sed -i 's/"(U|k|epsilon)"/"(U|k|epsilon|nuTilda)"/; s/"(U|k|epsilon)Final"/"(U|k|epsilon|nuTilda)Final"/' "$W/L3/system/fvSolution"
grep -q '"(U|k|epsilon|nuTilda)Final"' "$W/L3/system/fvSolution" || { echo "FAIL: staging (L3 nuTilda solver)"; exit 1; }
for w in upperWall lowerWall; do
    setpatch "$W/L3/0/nut" "$w" 'type            nutUSpaldingWallFunction;
        value           uniform 0;'
done

ofrun() { ( cd "$1" && nice -n 10 pimpleFoam > log 2>&1 ); }
brrun() { local d=$1; shift; ( cd "$d" && env "$@" "$BIN" -case . > log 2>&1 ); }
fields() { case "$1" in L3*) echo "p U nuTilda nut";; *) echo "p U k epsilon nut";; esac; }
times() { ( cd "$1" && ls -d [0-9]* | grep -E '^[0-9.e+-]+$' | grep -v '^0$' | sort -g | head -3 | paste -sd, ); }

# the gate's measure over a comparison file: nut's patch entries on the larger of their own scale and nut's internal one; a
# missing file, an entry written on one side only, sizes that differ: no rel, and never a pass
worst()
{
    python3 - "$1" <<'EOF'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
worst = float('inf') if len(rows) != len(lines) or not rows else 0.0
for r in rows:
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[1] == 'nut' and r[2] != 'internal':
        sc = max(sc, internal.get((r[0], 'nut'), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    worst = max(worst, rel)
print('%.3e' % worst)
EOF
}

for a in L1 L2 L3; do
    cp -r "$W/$a" "$W/$a-of"
    cp -r "$W/$a" "$W/$a-br"
    ofrun "$W/$a-of" || { echo "FAIL: OpenFOAM $a"; tail -5 "$W/$a-of/log"; exit 1; }
    brrun "$W/$a-br" || { say "$a: brae runs" FAIL; grep -v NOTICE "$W/$a-br/log" | tail -3 | sed 's/^/      /'; continue; }
    T=$(times "$W/$a-of")
    # shellcheck disable=SC2046
    python3 "$CMP" "$W/$a-of" "$W/$a-br" "$T" $(fields $a) > "$W/$a.cmp"
    m=$(worst "$W/$a.cmp")
    if [ "$BOUND" = report ]; then
        say "$a: every entry of $(fields $a | tr ' ' ',') at $T, rel $m (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$m') <= float('$BOUND') else 1)" \
            && say "$a: every entry of $(fields $a | tr ' ' ',') at $T within $BOUND (worst $m)" PASS \
            || { say "$a: every entry of $(fields $a | tr ' ' ',') at $T within $BOUND (worst $m)" FAIL; sed 's/^/      /' "$W/$a.cmp"; }
    fi
    # the control: every leastSquares gradient taken as Gauss
    rm -rf "$W/$a-ctl"
    cp -r "$W/$a" "$W/$a-ctl"
    brrun "$W/$a-ctl" BRAE_CONTROL_LSQ_AS_GAUSS=1 || { say "control LSQ_AS_GAUSS on $a: brae ran" FAIL; continue; }
    # shellcheck disable=SC2046
    python3 "$CMP" "$W/$a-of" "$W/$a-ctl" "$T" $(fields $a) > "$W/$a-ctl.cmp"
    r=$(worst "$W/$a-ctl.cmp")
    if [ "$BOUND" = report ]; then
        say "control LSQ_AS_GAUSS on $a: rel $r (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$r') > float('$BOUND') else 1)" \
            && say "control LSQ_AS_GAUSS: $a goes red (rel $r)" PASS \
            || say "control LSQ_AS_GAUSS: $a goes red (rel $r)" FAIL
    fi
done

# R1: a limited grad(p), which no site here limits
cp -r "$W/L1" "$W/R1"
setgrad "$W/R1" '    default         leastSquares;
    grad(p)         cellLimited leastSquares 1;'
if brrun "$W/R1"; then
    say "R1: grad(p) cellLimited leastSquares 1 refused by name" FAIL
else
    grep -q 'grad(p) resolves to `cellLimited leastSquares 1` (this driver applies no limiter to that gradient)' "$W/R1/log" \
        && [ ! -d "$W/R1/0.0001" ] \
        && say "R1: grad(p) cellLimited leastSquares 1 refused by name, nothing written" PASS \
        || say "R1: grad(p) cellLimited leastSquares 1 refused by name: $(grep -a -m1 'brae:' "$W/R1/log" | cut -c1-120)" FAIL
fi

# R2: a cyclic mesh, through `brae check` (the mesh and the schemes are what it reads; no step runs), and its Gauss pair
mkdir -p "$W/ppc"
cp -r "$PPC/0.orig" "$PPC/constant" "$PPC/system" "$W/ppc/"
mv "$W/ppc/0.orig" "$W/ppc/0"
( cd "$W/ppc" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh (periodicPlaneChannel)"; exit 1; }
grep -q cyclic "$W/ppc/constant/polyMesh/boundary" || { echo "FAIL: periodicPlaneChannel has no cyclic patch"; exit 1; }
cp -r "$W/ppc" "$W/R2"
setgrad "$W/R2" '    default         leastSquares;'
"$CLI" check -case "$W/R2" > "$W/R2.log" 2>&1
rc=$?
[ $rc = 2 ] && grep -q 'resolves to `leastSquares` (the mesh has a cyclic, cyclicAMI or cyclicACMI interface' "$W/R2.log" \
    && say "R2: leastSquares on periodicPlaneChannel's cyclic mesh refused by name (exit 2)" PASS \
    || say "R2: leastSquares on periodicPlaneChannel's cyclic mesh refused by name (exit $rc)" FAIL
"$CLI" check -case "$W/ppc" > "$W/R2pair.log" 2>&1
rc=$?
{ [ $rc = 0 ] || [ $rc = 1 ]; } && ! grep -q 'resolves to `' "$W/R2pair.log" \
    && say "R2 pair: periodicPlaneChannel on its own Gauss schemes not refused for a gradient (exit $rc)" PASS \
    || say "R2 pair: periodicPlaneChannel on its own Gauss schemes not refused for a gradient (exit $rc)" FAIL

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
