#!/usr/bin/env bash
# fixedMean p on pimpleFoam's device driver, against OpenFOAM v2412.
#
# WHAT IT HOLDS. fixedMeanFvPatchField::updateCoeffs (fixedMeanFvPatchField.C:99-126) sets the face values from p's adjacent
# cells, shifted or scaled so their area-weighted mean is meanValue. It runs in the pressure fvMatrix constructor of every
# corrector and, because each solve's evaluate clears the patch's updated flag, of every non-orthogonal pass; p.relax() then
# blends the faces with prevIter as it does the cells. The driver set the faces once, at the momentum assembly, from the step
# before's cells, and never relaxed them. Its only stock use is p on pimpleFoam/LES/wallMountedHump (meanValue 0, nOuter 5,
# p relaxed 0.4).
#
# THE ARMS. pimpleFoam/RAS/pitzDaily (kEpsilon), p's outlet fixedMean, deltaT 1e-4 fixed for 3 steps, every solve tight:
#   M1  meanValue 0 (the shift branch), the tutorial's own PIMPLE (1 outer x 2 correctors)
#   M2  meanValue 2 (shift on the first assembly from rest, scale after), 3 outer x 2 correctors, nNonOrthogonalCorrectors 1,
#       p relaxed 0.4 and U 0.8 ("(p|pFinal)", "(U|UFinal)", as wallMountedHump writes them)
#   R1  meanValue a table: refused by name (a time-varying Function1 was read as its last token); R2 meanValue missing:
#       refused by name (it was read as 0, where OpenFOAM requires it)
# CHECKS, each entry of p, U, k, epsilon and nut at each step on its own scale (nut's patch entries on nut's internal one):
# rel <= BOUND. CONTROLS, each of which must exceed BOUND:
#   BRAE_CONTROL_FIXED_MEAN_AT_MOMENTUM=1 on M1      the momentum assembly's point, unrelaxed, as before
#   BRAE_CONTROL_FIXED_MEAN_UNRELAXED=1 on M2        the pressure assembly's value, never relaxed
#   BRAE_CONTROL_FIXED_MEAN_ONCE_PER_CORRECTOR=1 on M2  the first non-orthogonal pass's value kept through the second
# BOUND 1e-8: tests/pimple_fixed_flux_pressure_vs_openfoam.sh holds the same case, steps and solves at that bound (F1 7.1e-11,
# Arrhenius 5954595).
# MEASURED (Arrhenius, one GH200, OpenFOAM v2412 serial, 2026-12-07, job 6288872): worst entry M1 2.1e-10, M2 3.5e-11.
# Controls: AT_MOMENTUM 1.7 on M1 (the driver as it was), UNRELAXED 6.1e-01 and ONCE_PER_CORRECTOR 2.4 on M2.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_FIXED_MEAN_BOUND:-1e-8}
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
W=${BRAE_FIXED_MEAN_KEEP:-$(mktemp -d)}
[ -n "${BRAE_FIXED_MEAN_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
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
# M2's PIMPLE dictionary and relaxation factors
pimple_m2()   # <case>
{
    python3 - "$1" <<'EOF'
import re, sys
f = sys.argv[1] + '/system/fvSolution'
t = open(f).read()
i = t.index('PIMPLE')
j = t.index('{', i)
k = t.index('}', j)
t = (t[:i] + 'PIMPLE\n{\n    nOuterCorrectors 3;\n    nCorrectors 2;\n    nNonOrthogonalCorrectors 1;\n}\n\n'
     'relaxationFactors\n{\n    fields\n    {\n        "(p|pFinal)" 0.4;\n    }\n    equations\n    {\n'
     '        "(U|UFinal)" 0.8;\n    }\n}\n' + t[k + 1:])
open(f, 'w').write(t)
EOF
}

# ---- pitzDaily
mkdir -p "$W/pitz"
cp -r "$PITZ/0" "$PITZ/constant" "$PITZ/system" "$W/pitz/"
grep -A2 '^    outlet' "$W/pitz/0/p" | grep -q fixedValue \
    || { echo "FAIL: pitzDaily's p outlet moved -- the gate's premise moved"; exit 1; }
( cd "$W/pitz" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; tail -5 "$W/pitz/log.blockMesh"; exit 1; }
tighten "$W/pitz" 1e-4
for a in M1 M2 R1 R2; do cp -r "$W/pitz" "$W/$a"; done
setpatch "$W/M1/0/p" outlet 'type            fixedMean;
        meanValue       0;
        value           uniform 0;'
setpatch "$W/M2/0/p" outlet 'type            fixedMean;
        meanValue       2;
        value           uniform 0;'
pimple_m2 "$W/M2"
setpatch "$W/R1/0/p" outlet 'type            fixedMean;
        meanValue       table ((0 0) (1 1));
        value           uniform 0;'
setpatch "$W/R2/0/p" outlet 'type            fixedMean;
        value           uniform 0;'
for a in M1 M2 R1 R2; do
    [ "$(grep -c fixedMean "$W/$a/0/p")" = 1 ] || { echo "FAIL: staging ($a: fixedMean outlet)"; exit 1; }
done
grep -q 'nNonOrthogonalCorrectors 1' "$W/M2/system/fvSolution" && grep -q '"(p|pFinal)" 0.4' "$W/M2/system/fvSolution" \
    || { echo "FAIL: staging (M2's PIMPLE and relaxation)"; exit 1; }

ofrun() { ( cd "$1" && nice -n 10 pimpleFoam > log 2>&1 ); }
brrun() { local d=$1; shift; ( cd "$d" && env "$@" "$BIN" -case . > log 2>&1 ); }
FIELDS="p U k epsilon nut"
times() { ( cd "$1" && ls -d [0-9]* | grep -E '^[0-9.e+-]+$' | grep -v '^0$' | sort -g | head -3 | paste -sd, ); }

# the gate's measure over a comparison file: nut's patch entries on the larger of their own scale and nut's internal one
worst()
{
    python3 - "$1" <<'EOF'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
# a missing file, an entry written on one side only, sizes that differ: no rel, and never a pass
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

for a in M1 M2; do
    cp -r "$W/$a" "$W/$a-of"
    cp -r "$W/$a" "$W/$a-br"
    ofrun "$W/$a-of" || { echo "FAIL: OpenFOAM $a"; tail -5 "$W/$a-of/log"; exit 1; }
    brrun "$W/$a-br" || { say "$a: brae runs" FAIL; grep -v NOTICE "$W/$a-br/log" | tail -3 | sed 's/^/      /'; continue; }
    T=$(times "$W/$a-of")
    # shellcheck disable=SC2086
    python3 "$CMP" "$W/$a-of" "$W/$a-br" "$T" $FIELDS > "$W/$a.cmp"
    sed 's/^/      /' "$W/$a.cmp"
    m=$(worst "$W/$a.cmp")
    if [ "$BOUND" = report ]; then
        say "$a: worst entry over steps $T, rel $m (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$m') <= float('$BOUND') else 1)" \
            && say "$a: every entry of ${FIELDS// /,} at $T within $BOUND (worst $m)" PASS \
            || say "$a: every entry of ${FIELDS// /,} at $T within $BOUND (worst $m)" FAIL
    fi
done

for a in R1 R2; do
    if brrun "$W/$a"; then
        say "$a: refused" FAIL
        continue
    fi
    want="is not a constant"
    [ "$a" = R2 ] && want="is missing"
    written=$(cd "$W/$a" && ls -d [0-9]* 2>/dev/null | grep -v '^0$' | wc -l)
    grep -q "fixedMean on patch outlet of p -- its \`meanValue\` $want" "$W/$a/log" && [ "$written" -eq 0 ] \
        && say "$a: refused by name ($want), no time written" PASS \
        || say "$a: refused by name ($want) ($(grep -v NOTICE "$W/$a/log" | tail -1 | cut -c1-70))" FAIL
done

controlWorst()   # <name> <arm>: the arm's worst entry by the gate's measure must exceed BOUND
{
    local name=$1 arm=$2
    rm -rf "$W/$arm-$name"
    cp -r "$W/$arm" "$W/$arm-$name"
    brrun "$W/$arm-$name" "BRAE_CONTROL_$name=1" || { say "control $name: brae ran" FAIL; return; }
    python3 "$CMP" "$W/$arm-of" "$W/$arm-$name" "$(times "$W/$arm-of")" $FIELDS > "$W/$arm-$name.cmp"
    local r
    r=$(worst "$W/$arm-$name.cmp")
    python3 -c "import sys; sys.exit(0 if '$r' and float('$r') > float('$BOUND') else 1)" \
        && say "control $name on $arm goes red (rel $r)" PASS \
        || say "control $name on $arm goes red (rel ${r:-none})" FAIL
}
controlWorst FIXED_MEAN_AT_MOMENTUM M1
controlWorst FIXED_MEAN_UNRELAXED M2
controlWorst FIXED_MEAN_ONCE_PER_CORRECTOR M2

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
