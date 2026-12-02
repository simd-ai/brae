#!/usr/bin/env bash
# timeVaryingMappedFixedValue's start-up value on the pimpleFoam/simpleFoam device driver, against OpenFOAM v2412.
#
# WHAT IT HOLDS. The dictionary constructor takes the entry's `value` when it has one and maps only at the first
# updateCoeffs (timeVaryingMappedFixedValueFvPatchField.C:69-76): until the field's first assembly, createPhi's flux, a
# turbulence model's validate(), a `calculated` patch built from the field, and grad(p) in the first UEqn all read the file's
# value. brae mapped at construction. The driver now starts the device boundary from the file's value and hands the mapped
# values over at the field's first update: U at the momentum assembly, p at the pressure assembly, the turbulence fields at
# their own equations (DeviceSimpleSolver::applyMappedStart). Found on pimpleFoam/LES/surfaceMountedCube, whose nuTilda inlet
# says `value $internalField`: 2.2e-05 on U at step 1, exact with the entry removed.
#
# THE ARMS, each OpenFOAM and brae on the same bytes, every solve tight:
#   T1  pimpleFoam/RAS/pitzDaily (kEpsilon), deltaT 1e-4 fixed, 3 steps: U, k and epsilon on the inlet mapped from
#       simpleFoam/pitzDailyExptInlet's boundaryData, each with `value $internalField` (U's is zero, the profile ~10 m/s)
#   T2  T1 without the `value` entries: OpenFOAM maps at construction, the path brae already ran
#   S1  simpleFoam/pitzDailyExptInlet itself with the `value $internalField` entries added (and `mapMethod nearest`),
#       3 iterations
# Every mapped entry says `mapMethod nearest`. The default, planar, differs from OpenFOAM on this boundaryData on its own
# (its 35 y-stations at two z 0.173 apart: OpenFOAM's first inlet faces read epsilon 9635.5, 8539.8, 3886.0 and brae's
# 9813.8, 8629.2, 2008.5, the start-up value aside; Arrhenius 6021717) -- an open defect of brae's planar triangulation with
# a gate of its own to come, which would otherwise swamp what this gate holds.
# PREMISE: OpenFOAM's T1 and T2 differ, so the start-up value is visible at all.
# CHECKS: each entry of every field at each written step/iteration on its own scale (nut's patch entries on nut's internal one):
# rel <= BOUND, 2e-9, a decade above the worst measured (Arrhenius 6021759: T1 1.37e-10, T2 1.35e-10, S1 1.20e-10).
# CONTROL, on T1 and S1: BRAE_CONTROL_MAPPED_AT_CONSTRUCTION=1 (the mapping at construction) must exceed BOUND: 3.5e-01 and
# 6.3e-01 (6021759); the premise 3.5e-01. BRAE_MAPPED_START_BOUND=report reports without judging.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binaries.

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PBIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
SBIN="${BRAE_SIMPLE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_MAPPED_START_BOUND:-2e-9}

[ -x "$PBIN" ] || { echo "SKIP: no brae_pimpleFoam at $PBIN"; exit 77; }
[ -x "$SBIN" ] || { echo "SKIP: no brae at $SBIN"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TROOT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
PITZ="$TROOT/incompressible/pimpleFoam/RAS/pitzDaily"
EXPT="$TROOT/incompressible/simpleFoam/pitzDailyExptInlet"
[ -d "$PITZ/system" ] || { echo "SKIP: no pimpleFoam/RAS/pitzDaily at $PITZ"; exit 77; }
[ -d "$EXPT/constant/boundaryData/inlet" ] || { echo "SKIP: no simpleFoam/pitzDailyExptInlet at $EXPT"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 && command -v simpleFoam > /dev/null 2>&1 || { echo "SKIP: OpenFOAM not on PATH"; exit 77; }
W=${BRAE_MAPPED_START_KEEP:-$(mktemp -d)}
[ -n "${BRAE_MAPPED_START_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

# controlDict: <n> steps or iterations of <deltaT>, each written at full precision, no function objects; fvSolution: every
# solve tight, no residualControl
tighten()   # <case> <deltaT> <n> <algorithm dict>
{
    python3 - "$1" "$2" "$3" "$4" <<'EOF'
import re, sys
c, dt, n, algo = sys.argv[1:5]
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
end = '%.10g' % (int(n) * float(dt))
for key, v in (('startFrom', 'startTime'), ('startTime', '0'), ('endTime', end), ('deltaT', dt), ('writeControl', 'timeStep'),
               ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17')):
    s, m = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', s)
    assert m == 1, key
s = re.sub(r'(?m)^adjustTimeStep\s[^;]*;', 'adjustTimeStep  no;', s)
open(p, 'w').write(s)
f = c + '/system/fvSolution'
t = open(f).read()
i = t.index('solvers')
j = t.index(algo)
blk = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', t[i:j])
blk = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', blk)
blk = re.sub(r'(\bsolver\s+[^;]+;)', r'\g<1>\n        maxIter         5000;', blk)
rest = re.sub(r'residualControl\s*\{[^}]*\}', '', t[j:])
open(f, 'w').write(t[:i] + blk + rest)
EOF
}
# the inlet of <field> made timeVaryingMappedFixedValue, with `value $internalField` when <withValue> is 1
mapinlet()   # <case> <field> <offset> <withValue>
{
    python3 - "$1/0/$2" "$3" "$4" <<'EOF'
import re, sys
p, off, wv = sys.argv[1:4]
s = open(p).read()
m = re.search(r'\n(\s*)inlet\s*\{[^}]*\}', s)
assert m
ind = m.group(1)
body = ['type            timeVaryingMappedFixedValue;', 'offset          %s;' % off, 'setAverage      off;',
        'mapMethod       nearest;']
if wv == '1':
    body.append('value           $internalField;')
s = s[:m.start()] + '\n' + ind + 'inlet\n' + ind + '{\n' + ''.join(ind + '    ' + b + '\n' for b in body) + ind + '}' + s[m.end():]
open(p, 'w').write(s)
EOF
}
# the inlet entries of simpleFoam's pitzDailyExptInlet given `value $internalField`
addvalue()   # <case> <field>
{
    python3 - "$1/0/$2" <<'EOF'
import re, sys
p = sys.argv[1]
s = open(p).read()
m = re.search(r'\n(\s*)inlet\s*\{([^}]*)\}', s)
assert m and 'timeVaryingMappedFixedValue' in m.group(2) and 'value ' not in m.group(2)
ind = m.group(1)
s = s[:m.end() - 1] + ind + '    mapMethod       nearest;\n' + ind + '    value           $internalField;\n' + ind + s[m.end() - 1:]
open(p, 'w').write(s)
EOF
}

# ---- T1, T2: pimpleFoam pitzDaily with the experimental inlet
mkdir -p "$W/pitz"
cp -r "$PITZ/0" "$PITZ/constant" "$PITZ/system" "$W/pitz/"
mkdir -p "$W/pitz/constant/boundaryData"
cp -r "$EXPT/constant/boundaryData/inlet" "$W/pitz/constant/boundaryData/"
( cd "$W/pitz" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; tail -5 "$W/pitz/log.blockMesh"; exit 1; }
tighten "$W/pitz" 1e-4 3 PIMPLE
for a in T1 T2; do cp -r "$W/pitz" "$W/$a"; done
mapinlet "$W/T1" U '(0 0 0)' 1
mapinlet "$W/T1" k 0 1
mapinlet "$W/T1" epsilon 0 1
mapinlet "$W/T2" U '(0 0 0)' 0
mapinlet "$W/T2" k 0 0
mapinlet "$W/T2" epsilon 0 0
grep -q 'value           $internalField;' "$W/T1/0/U" && ! grep -A5 '^    inlet' "$W/T2/0/U" | grep -q 'value' \
    || { echo "FAIL: staging (T1/T2 inlet entries)"; exit 1; }

# ---- S1: simpleFoam's pitzDailyExptInlet with the start-up values
mkdir -p "$W/S1"
cp -r "$EXPT/0" "$EXPT/constant" "$EXPT/system" "$W/S1/"
( cd "$W/S1" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh (S1)"; exit 1; }
tighten "$W/S1" 1 3 SIMPLE
for f in U k epsilon; do addvalue "$W/S1" "$f"; done

ofrun() { ( cd "$1" && nice -n 10 "$2" > log 2>&1 ); }
brrun() { local d=$1 b=$2; shift 2; ( cd "$d" && env "$@" "$b" -case . > log 2>&1 ); }
times() { ( cd "$1" && ls -d [0-9]* | grep -E '^[0-9.e+-]+$' | grep -v '^0$' | sort -g | head -3 | paste -sd, ); }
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
judge()   # <label> <worst>
{
    if [ "$BOUND" = report ]; then
        say "$1, rel $2 (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$2') <= float('$BOUND') else 1)" \
            && say "$1 within $BOUND (worst $2)" PASS || say "$1 within $BOUND (worst $2)" FAIL
    fi
}
control()   # <label> <worst>
{
    if [ "$BOUND" = report ]; then
        say "control $1: rel $2 (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$2') > float('$BOUND') else 1)" \
            && say "control $1 goes red (rel $2)" PASS || say "control $1 goes red (rel $2)" FAIL
    fi
}

for a in T1 T2 S1; do
    case $a in S1) of=simpleFoam; bin=$SBIN;; *) of=pimpleFoam; bin=$PBIN;; esac
    cp -r "$W/$a" "$W/$a-of"
    cp -r "$W/$a" "$W/$a-br"
    ofrun "$W/$a-of" $of || { echo "FAIL: OpenFOAM $a"; tail -5 "$W/$a-of/log"; exit 1; }
    brrun "$W/$a-br" "$bin" || { say "$a: brae runs" FAIL; grep -v NOTICE "$W/$a-br/log" | tail -3 | sed 's/^/      /'; continue; }
    T=$(times "$W/$a-of")
    python3 "$CMP" "$W/$a-of" "$W/$a-br" "$T" p U k epsilon nut > "$W/$a.cmp"
    judge "$a: every entry of p,U,k,epsilon,nut at $T" "$(worst "$W/$a.cmp")"
    if [ $a != T2 ]; then
        rm -rf "$W/$a-ctl"
        cp -r "$W/$a" "$W/$a-ctl"
        brrun "$W/$a-ctl" "$bin" BRAE_CONTROL_MAPPED_AT_CONSTRUCTION=1 || { say "control on $a: brae ran" FAIL; continue; }
        python3 "$CMP" "$W/$a-of" "$W/$a-ctl" "$T" p U k epsilon nut > "$W/$a-ctl.cmp"
        control "MAPPED_AT_CONSTRUCTION on $a" "$(worst "$W/$a-ctl.cmp")"
    fi
done
# PREMISE: OpenFOAM's own T1 and T2 differ
T=$(times "$W/T1-of")
python3 "$CMP" "$W/T2-of" "$W/T1-of" "$T" p U k epsilon nut > "$W/premise.cmp"
r=$(worst "$W/premise.cmp")
python3 -c "import sys; sys.exit(0 if float('$r') > 1e-6 else 1)" \
    && say "PREMISE OpenFOAM T1 vs T2 (the start-up value visible): rel $r" ok \
    || say "PREMISE OpenFOAM T1 vs T2 (the start-up value visible): rel $r" FAIL

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
