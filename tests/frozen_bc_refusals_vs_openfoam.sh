#!/usr/bin/env bash
# Boundary conditions OpenFOAM recomputes every updateCoeffs and a brae driver would hold at their file `value`,
# against OpenFOAM v2412: each refused by name at start-up, and each, with its refusal lifted, shown frozen.
#
# WHAT IT HOLDS.
#   (a) An `expression` PatchFunction1 -- uniformFixedValue's `uniformValue { type expression; ... }` -- is evaluated by
#       uniformFixedValueFvPatchField::updateCoeffs at every assembly of its field (uniformFixedValueFvPatchField.C:
#       171-182). The shared factory builds the patch and only rhoSimpleFoam evaluates it, on T (its OF-mirror, and since
#       DeviceSimpleSolver::evaluateTExpressions its default device path: tests/rho_default_t_expression_vs_openfoam.sh);
#       every other driver held it at its `value`. Now refused by name on each of them (frozen_bc_guard.cuh
#       refuseFrozenExpressionBC): rhoSimpleFoam's default device path (p, turbulence), gpuSimpleFoam (p, turbulence),
#       gpuPimpleFoam (p, turbulence), interFoam (alpha, p_rgh, turbulence).
#   (b) rhoSimpleFoam's default device path maintained no per-step boundary -- fixedMean (fixedMeanFvPatchField
#       updateCoeffs), fanPressure, the coded pair -- and had no guard: they too held their `value`. Now refused by name
#       there (refuseFrozenPerStepBC), as simpleFoam, interFoam and the mirror already refuse them; fixedMean on p alone
#       is now maintained (DeviceSimpleSolver::updateFixedMean, gated by the boundary row bc_row_rhoSimpleFoam_fixedMean),
#       so the arm holds fixedMean on T, which the path still does not update.
#
# ARMS: a tutorial with ONE boundary staged, OpenFOAM run a few steps, then
#   premise  OpenFOAM's staged patch at the last step is off the seed `value` (so a frozen patch is a wrong one);
#   refusal  this tree's brae stops at start-up naming the patch's condition, and writes nothing;
#   control  with the refusal lifted (BRAE_CONTROL_EXPRESSION_FROZEN=1, or BRAE_CONTROL_RHO_PER_STEP_UNGUARDED=1 for (b))
#            brae runs, its written patch is the seed, and it is off OpenFOAM's by more than CONTROL_MIN.
#   A1  rhoSimpleFoam default, squareBend   p outlet   uniformFixedValue expression 110000 + 1000*time() 3 iterations
#       (on T inlet, 1000 + 5*time(), until the default path evaluated T's expression; moved to p, which it still refuses)
#   A2  rhoSimpleFoam default, squareBend   T outlet   fixedMean, meanValue 1010 against the cells' 1000  3 iterations
#       (p outlet, meanValue the tutorial's p, until the default path maintained fixedMean on p)
#   A3  simpleFoam, pitzDaily               p outlet   uniformFixedValue expression 0.01*time()       3 iterations
#   A4  simpleFoam, pitzDaily               k inlet    uniformFixedValue expression 0.375*(1+0.1*time()) 3 iterations
#   A5  pimpleFoam, RAS/TJunction           p outlet2  uniformFixedValue expression 1000*time()       3 steps of 1e-3
#   A6  interFoam, laminar/damBreak         p_rgh atmosphere  uniformFixedValue expression 1000*time() 2 steps of 1e-3
#       interFoam did not run such a case frozen: its writer named the patch at start-up and stopped the run at its first
#       write, writing nothing (jobs 5892068, 5892184). The new refusal stops it at start-up for the reason it cannot
#       run, and the control asserts the writer's stop as before.
# MEASURED (Arrhenius, one GH200, OpenFOAM v2412 serial, jobs 5892068, 5892184, 5892193), the patch at the last step:
#   develop e086f27b: A1-A5 run to the end with the patch at its seed, OpenFOAM's off it by A1 1.5e-02 (T 1015 against
#     1000, the arm's former T inlet), A2 5.3e-05 (fixedMean), A3 1.0, A4 2.3e-01, A5 1.0; A6 stopped by the writer at its
#     first write. A1 on p outlet is NOT YET MEASURED: OpenFOAM's outlet is to read 113000 at 3 against the seed 110000.
#   this change: every arm refused at start-up by name, nothing written; every control as develop
#   A2 on T (Arrhenius, job 6743652): OpenFOAM's outlet off its seed by 1.214e-02 at 3, refused by name, and with the guard
#     lifted the patch stays at its seed and misses OpenFOAM's by 1.200e-02
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM or a binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RHOBIN="${BRAE_RHO_BIN:-$ROOT/build/brae_rhoSimpleFoam}"
SIMPLEBIN="${BRAE_SIMPLE_BIN:-$ROOT/build/brae}"
PIMPLEBIN="${BRAE_PIMPLE_BIN:-$ROOT/build/brae_pimpleFoam}"
INTERBIN="${BRAE_INTER_BIN:-$ROOT/build/brae_interFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CONTROL_MIN=1e-6
for b in "$RHOBIN" "$SIMPLEBIN" "$PIMPLEBIN" "$INTERBIN"; do
    [ -x "$b" ] || { echo "SKIP: $b not built"; exit 77; }
done
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
set --
set +u
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TUTS="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
[ -d "$TUTS/incompressible/simpleFoam/pitzDaily" ] || { echo "SKIP: no tutorials at $TUTS"; exit 77; }
W=${BRAE_FB_KEEP:-$(mktemp -d)}
[ -n "${BRAE_FB_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
echo "frozen_bc_refusals_vs_openfoam: boundaries a driver would hold at their value, refused by name"

# controls <case> key=value...: controlDict entries set (added where absent); functions dropped
controls()
{
    python3 - "$@" <<'EOF_CD'
import re
import sys
d = sys.argv[1]
p = d + '/system/controlDict'
s = open(p).read()
s = re.sub(r'\nfunctions\s*\{.*\n\}\s*\n', '\n', s, flags=re.S)
for kv in sys.argv[2:]:
    k, v = kv.split('=', 1)
    if re.search(r'^%s\s' % k, s, flags=re.M):
        s = re.sub(r'^%s\s.*' % k, '%-16s%s;' % (k, v), s, flags=re.M)
    else:
        s += '\n%-16s%s;\n' % (k, v)
open(p, 'w').write(s)
EOF_CD
}
# patchset <case> <field> <patch> <entry body>: the patch's entry in 0/<field> replaced
patchset()
{
    python3 - "$1/0/$2" "$3" "$4" <<'EOF_PS'
import re
import sys
p, patch, body = sys.argv[1:4]
s = open(p).read()
m = re.search(r'\n(\s*)%s\s*\{' % re.escape(patch), s)
assert m, 'no %s in %s' % (patch, p)
i = s.index('{', m.end() - 1)
depth, k = 0, i
while True:
    depth += {'{': 1, '}': -1}.get(s[k], 0)
    k += 1
    if depth == 0:
        break
ind = m.group(1)
s = s[:m.start()] + '\n' + ind + patch + '\n' + ind + '{\n' + body + ind + '}' + s[k:]
open(p, 'w').write(s)
EOF_PS
}
# patchvals <file> <patch>: the patch's `value`, one number per line (vector components in order); `$internalField`
# resolved to the file's uniform internal value; the patch's nested dictionaries (uniformValue { ... #{ ... #} }) skipped
patchvals()
{
    python3 - "$1" "$2" <<'EOF_PV'
import re
import sys
s = open(sys.argv[1]).read()
s = re.sub(r'/\*.*?\*/', ' ', s, flags=re.S)
s = re.sub(r'//[^\n]*', ' ', s)
s = re.sub(r'#\{.*?#\}', ' ', s, flags=re.S)
internal = re.search(r'\binternalField\s+uniform\s+\(?([^;)]*)\)?\s*;', s)
bf = s[s.find('boundaryField'):]
m = re.search(r'\n\s*"?%s"?\s*\{' % re.escape(sys.argv[2]), bf)
if not m:
    print('none')
    sys.exit(0)
i = bf.index('{', m.end() - 1)
depth, k = 0, i
while True:
    depth += {'{': 1, '}': -1}.get(bf[k], 0)
    k += 1
    if depth == 0:
        break
block = bf[i + 1:k - 1]
while True:
    flat = re.sub(r'\{[^{}]*\}', ' ', block)
    if flat == block:
        break
    block = flat
v = re.search(r'\bvalue\s+nonuniform\s+List<\w+>\s*\d+\s*\((.*)\)\s*;', block, re.S)
if v:
    print('\n'.join(v.group(1).replace('(', ' ').replace(')', ' ').split()))
    sys.exit(0)
u = re.search(r'\bvalue\s+uniform\s+\(?([^;)]*)\)?\s*;', block)
if u:
    print(u.group(1))
elif re.search(r'\bvalue\s+\$internalField\s*;', block) and internal:
    print(internal.group(1))
else:
    print('none')
EOF_PV
}
# off <a file> <b file>: max|a - b| over max|b|, the two lists being one value each or equal in length
off()
{
    python3 - "$1" "$2" <<'EOF_OFF'
import sys
a = [float(x) for x in open(sys.argv[1]).read().split()] if open(sys.argv[1]).read().strip() not in ('', 'none') else []
b = [float(x) for x in open(sys.argv[2]).read().split()] if open(sys.argv[2]).read().strip() not in ('', 'none') else []
if not a or not b:
    print('inf')
    sys.exit(0)
if len(a) == 1:
    a = a * len(b)
if len(b) == 1:
    b = b * len(a)
scale = max(abs(x) for x in b) or 1.0
print('%.3e' % (max(abs(x - y) for x, y in zip(a, b)) / scale))
EOF_OFF
}
gt() { python3 -c "import sys; sys.exit(0 if float('$1') > float('$2') else 1)"; }

stage_squareBend()
{
    rm -rf "$1"
    mkdir -p "$1"
    local T="$TUTS/compressible/rhoSimpleFoam/squareBend"
    cp -r "$T/0.orig" "$1/0"
    cp -r "$T/constant" "$T/system" "$1/"
    ( cd "$1" && blockMesh > log.blockMesh 2>&1 ) || return 1
    controls "$1" endTime=3 writeControl=timeStep writeInterval=1 writeFormat=ascii writePrecision=15 writeCompression=off
}
stage_pitzDaily()
{
    rm -rf "$1"
    mkdir -p "$1"
    local T="$TUTS/incompressible/simpleFoam/pitzDaily"
    cp -r "$T/0" "$T/constant" "$T/system" "$1/"
    ( cd "$1" && blockMesh > log.blockMesh 2>&1 ) || return 1
    controls "$1" endTime=3 writeControl=timeStep writeInterval=1 writeFormat=ascii writePrecision=15 writeCompression=off
}
stage_TJunction()
{
    rm -rf "$1"
    mkdir -p "$1"
    local T="$TUTS/incompressible/pimpleFoam/RAS/TJunction"
    cp -r "$T/0" "$T/constant" "$T/system" "$1/"
    ( cd "$1" && blockMesh > log.blockMesh 2>&1 ) || return 1
    controls "$1" endTime=0.003 deltaT=0.001 adjustTimeStep=no writeControl=timeStep writeInterval=1 writeFormat=ascii \
        writePrecision=15 writeCompression=off
}
stage_damBreak()
{
    rm -rf "$1"
    mkdir -p "$1"
    local T="$TUTS/multiphase/interFoam/laminar/damBreak/damBreak"
    cp -r "$T/0.orig" "$1/0"
    cp -r "$T/constant" "$T/system" "$1/"
    ( cd "$1" && blockMesh > log.blockMesh 2>&1 && setFields > log.setFields 2>&1 ) || return 1
    controls "$1" endTime=0.002 deltaT=0.001 adjustTimeStep=no writeControl=timeStep writeInterval=1 writeFormat=ascii \
        writePrecision=15 writeCompression=off
}
EXPR() { printf '        type            uniformFixedValue;\n        uniformValue\n        {\n            type        expression;\n            expression  #{ %s #};\n        }\n        value           %s;\n' "$1" "$2"; }

# arm <label> <stage fn> <field> <patch> <entry body> <OpenFOAM solver> <brae binary> <last time> <needle> <control env>
#     [<writer needle>: the control is expected to stop at its first write with this message instead, writing nothing]
arm()
{
    local lab=$1 st=$2 fld=$3 pat=$4 body=$5 ofsolver=$6 bin=$7 last=$8 needle=$9 ctl=${10} wneedle=${11:-}
    local O="$W/$lab-of" R="$W/$lab-ref" C="$W/$lab-ctl"
    "$st" "$O" || { say "$lab: staging failed" FAIL; return; }
    patchset "$O" "$fld" "$pat" "$body" || { say "$lab: the $fld $pat entry was not staged" FAIL; return; }
    cp -r "$O" "$R"
    cp -r "$O" "$C"
    ( cd "$O" && "$ofsolver" > log 2>&1 )
    [ -f "$O/$last/$fld" ] || { say "$lab: OpenFOAM did not write $fld at $last" FAIL; tail -3 "$O/log"; return; }
    patchvals "$O/0/$fld" "$pat" > "$W/$lab.seed"
    patchvals "$O/$last/$fld" "$pat" > "$W/$lab.of"
    local pr
    pr=$(off "$W/$lab.of" "$W/$lab.seed")
    gt "$pr" "$CONTROL_MIN" && say "$lab premise: OpenFOAM moves $fld on $pat off its seed by $pr at $last" PASS \
                            || say "$lab premise: OpenFOAM moves $fld on $pat off its seed by $pr at $last" FAIL
    local out rc
    out=$(cd "$R" && "$bin" -case . 2>&1)
    rc=$?
    [ $rc != 0 ] && echo "$out" | grep -qF -- "$needle" && [ ! -d "$R/$last" ] \
        && say "$lab refusal: stops at start-up naming it, nothing written" PASS \
        || { say "$lab refusal: stops at start-up naming it, nothing written (rc $rc)" FAIL; echo "$out" | grep -v NOTICE | tail -2; }
    ( cd "$C" && env "$ctl=1" "$bin" -case . > log 2>&1 )
    if [ -n "$wneedle" ]; then
        local written
        written=$(cd "$C" && ls -d [0-9]* 2>/dev/null | grep -E '^[0-9.e+-]+$' | grep -v '^0$' | tr '\n' ' ')
        grep -qF -- "$wneedle" "$C/log" && [ -z "$written" ] \
            && say "$lab control $ctl=1: as before, the writer stops the run at its first write, naming it, nothing written" PASS \
            || say "$lab control $ctl=1: as before, the writer stops the run at its first write, naming it, nothing written [$written]" FAIL
        return
    fi
    if [ ! -f "$C/$last/$fld" ]; then
        say "$lab control $ctl=1: brae did not run to $last" FAIL
        grep -v NOTICE "$C/log" | tail -2
        return
    fi
    patchvals "$C/$last/$fld" "$pat" > "$W/$lab.ctl"
    local frozen miss
    frozen=$(off "$W/$lab.ctl" "$W/$lab.seed")
    miss=$(off "$W/$lab.ctl" "$W/$lab.of")
    python3 -c "import sys; sys.exit(0 if float('$frozen') < 1e-12 else 1)" && gt "$miss" "$CONTROL_MIN" \
        && say "$lab control $ctl=1: the patch stays at its seed ($frozen) and misses OpenFOAM's by $miss" PASS \
        || say "$lab control $ctl=1: the patch stays at its seed ($frozen) and misses OpenFOAM's by $miss" FAIL
}

NE='with an `expression` uniformValue and never evaluates it'
arm A1 stage_squareBend p outlet "$(EXPR '110000 + 1000*time()' '$internalField')" rhoSimpleFoam "$RHOBIN" 3 "$NE" \
    BRAE_CONTROL_EXPRESSION_FROZEN
arm A2 stage_squareBend T outlet "$(printf '        type            fixedMean;\n        meanValue       constant 1010;\n        value           $internalField;\n')" \
    rhoSimpleFoam "$RHOBIN" 3 "of type 'fixedMean' from its file \`value\` and never updates it" BRAE_CONTROL_RHO_PER_STEP_UNGUARDED
arm A3 stage_pitzDaily p outlet "$(EXPR '0.01*time()' 'uniform 0')" simpleFoam "$SIMPLEBIN" 3 "$NE" BRAE_CONTROL_EXPRESSION_FROZEN
arm A4 stage_pitzDaily k inlet "$(EXPR '0.375*(1 + 0.1*time())' 'uniform 0.375')" simpleFoam "$SIMPLEBIN" 3 "$NE" \
    BRAE_CONTROL_EXPRESSION_FROZEN
arm A5 stage_TJunction p outlet2 "$(EXPR '1000*time()' 'uniform 0')" pimpleFoam "$PIMPLEBIN" 0.003 "$NE" BRAE_CONTROL_EXPRESSION_FROZEN
arm A6 stage_damBreak p_rgh atmosphere "$(EXPR '1000*time()' 'uniform 0')" interFoam "$INTERBIN" 0.002 "$NE" \
    BRAE_CONTROL_EXPRESSION_FROZEN "uniformValue is not a constant; only ConstantField's \`constant v\` is written"

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
