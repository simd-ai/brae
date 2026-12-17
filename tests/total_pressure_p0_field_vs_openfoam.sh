#!/usr/bin/env bash
# totalPressure's p0 is a FIELD, against OpenFOAM v2412, on the four solvers whose path builds the patch in the shared
# factory (simpleFoam, pimpleFoam, rhoSimpleFoam's default run, interFoam).
#
# WHAT IT HOLDS. totalPressureFvPatchScalarField reads p0 as a scalarField (totalPressureFvPatchScalarField.C:67), and
# Field::assign takes `uniform` or `nonuniform` and stops on anything else (Field.C:221-265): a table, `constant` or a
# bare number. The reader takes those forms for uniformTotalPressure, whose p0 is a Function1, and the factory took
# them on totalPressure too, so brae ran cases OpenFOAM refuses (interFoam built the patch at a table's first value and
# never ramped it; the steady drivers ramped it). The factory now refuses them by name, as it does on prghTotalPressure
# and as rhoCentralFoam and rhoSimpleFoam's mirror arms did. `$internalField`, OpenFOAM's macro for the field's own
# uniform/nonuniform entry, is a control: brae expands the file's macros before any patch is read
# (expandDictVariables), so the reader sees the field entry, and both codes run it.
#
# ARMS: a tutorial (or validation case) with its totalPressure patch's p0 written in each form, one step:
#   premise   OpenFOAM stops on the table, `constant` and bare forms, its log saying "Expected keyword 'uniform' or
#             'nonuniform'", and runs the `uniform` and `$internalField` forms to the step's write;
#   refusal   brae (the front door, `brae -case`) stops on each of the three at start-up, naming the field reader of
#             totalPressure ("reads p0 as a field"), and writes nothing;
#   control   brae runs the `uniform` and `$internalField` forms to the step's write, as OpenFOAM does.
#   S  simpleFoam      pitzDaily                     p      outlet      p0 0
#   P  pimpleFoam      RAS/TJunction                 p      inlet       p0 10 (the tutorial's uniformTotalPressure, plain)
#   R  rhoSimpleFoam   validation/rhoTP              p      inlet       p0 100200
#   I  interFoam       laminar/damBreak/damBreak     p_rgh  atmosphere  p0 0
# MEASURED (Arrhenius, one GH200, OpenFOAM v2412 uncached, job 6864215): with the refusal, 40 of 40. FAIL-PROOF, the
# same script on the build before it: all 12 refusal arms red, brae running each of the three forms to the step's write
# on all four solvers (interFoam included) where OpenFOAM stops; every premise and control green, `$internalField`
# included.
# Labels: default-path, slow. Honours OFBASHRC; exits 77 without OpenFOAM, its tutorials or a binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
set --
set +u
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TUTS="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
[ -d "$TUTS/incompressible/simpleFoam/pitzDaily" ] || { echo "SKIP: no tutorials at $TUTS"; exit 77; }
[ -d "$ROOT/validation/rhoTP" ] || { echo "SKIP: no validation/rhoTP"; exit 77; }
W=${BRAE_TP0_KEEP:-$(mktemp -d)}
[ -n "${BRAE_TP0_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
echo "total_pressure_p0_field_vs_openfoam: totalPressure's p0 is uniform or nonuniform, or the run stops"

# controls <case> key=value...: controlDict entries set (added where absent, a one-line dictionary included); functions
# dropped
controls()
{
    python3 - "$@" <<'EOF_CD'
import re
import sys
d = sys.argv[1]
p = d + '/system/controlDict'
s = open(p).read()
s = re.sub(r'functions\s*\{.*?\n\}', '', s, flags=re.S)
for kv in sys.argv[2:]:
    k, v = kv.split('=', 1)
    s, n = re.subn(r'\b%s\s+[^;]*;' % k, '%s %s;' % (k, v), s)
    if n == 0:
        s += '\n%s %s;\n' % (k, v)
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
s = s[:m.start()] + '\n' + m.group(1) + patch + '\n' + m.group(1) + '{\n' + body + '\n' + m.group(1) + '}' + s[k:]
open(p, 'w').write(s)
EOF_PS
}
stage_S()
{
    local T="$TUTS/incompressible/simpleFoam/pitzDaily"
    cp -r "$T/0" "$T/constant" "$T/system" "$1/"
    ( cd "$1" && blockMesh > log.blockMesh 2>&1 ) || return 1
    controls "$1" endTime=1 deltaT=1 writeControl=timeStep writeInterval=1
}
stage_P()
{
    local T="$TUTS/incompressible/pimpleFoam/RAS/TJunction"
    cp -r "$T/0" "$T/constant" "$T/system" "$1/"
    ( cd "$1" && blockMesh > log.blockMesh 2>&1 ) || return 1
    controls "$1" endTime=0.001 deltaT=0.001 adjustTimeStep=no writeControl=timeStep writeInterval=1
}
stage_R()
{
    cp -r "$ROOT/validation/rhoTP/0.orig" "$1/0"
    cp -r "$ROOT/validation/rhoTP/constant" "$ROOT/validation/rhoTP/system" "$1/"
    controls "$1" endTime=1 deltaT=1 writeControl=timeStep writeInterval=1
}
stage_I()
{
    local T="$TUTS/multiphase/interFoam/laminar/damBreak/damBreak"
    cp -r "$T/0.orig" "$1/0"
    cp -r "$T/constant" "$T/system" "$1/"
    ( cd "$1" && blockMesh > log.blockMesh 2>&1 && setFields > log.setFields 2>&1 ) || return 1
    controls "$1" endTime=0.001 deltaT=0.001 adjustTimeStep=no writeControl=timeStep writeInterval=1
}

# arm <label> <field> <patch> <p0 value> <OpenFOAM solver> <the time it writes>
arm()
{
    local lab=$1 fld=$2 pat=$3 x=$4 ofsolver=$5 last=$6
    local form body d out rc
    for form in table constant bare uniform internalField; do
        case $form in
            table)         body="        type totalPressure;\n        p0 table ((0 $x) (10 $x));\n        value uniform $x;" ;;
            constant)      body="        type totalPressure;\n        p0 constant $x;\n        value uniform $x;" ;;
            bare)          body="        type totalPressure;\n        p0 $x;\n        value uniform $x;" ;;
            uniform)       body="        type totalPressure;\n        p0 uniform $x;\n        value uniform $x;" ;;
            internalField) body="        type totalPressure;\n        p0 \$internalField;\n        value \$internalField;" ;;
        esac
        for side in of brae; do
            d="$W/$lab-$form-$side"
            rm -rf "$d"
            mkdir -p "$d"
            "stage_$lab" "$d" || { say "$lab $form: staging failed" FAIL; continue; }
            patchset "$d" "$fld" "$pat" "$(printf "$body")" \
                || { say "$lab $form: the $fld $pat entry was not staged" FAIL; continue; }
        done
        d="$W/$lab-$form-of"
        ( cd "$d" && "$ofsolver" > log.of 2>&1 )
        rc=$?
        if [ "$form" = uniform ] || [ "$form" = internalField ]; then
            [ $rc = 0 ] && [ -f "$d/$last/$fld" ] \
                && say "$lab premise: OpenFOAM runs p0 as $form to its write at $last" PASS \
                || { say "$lab premise: OpenFOAM runs p0 as $form to its write at $last (rc $rc)" FAIL; tail -4 "$d/log.of"; }
        else
            [ $rc != 0 ] && grep -q "Expected keyword 'uniform' or 'nonuniform'" "$d/log.of" && [ ! -d "$d/$last" ] \
                && say "$lab premise: OpenFOAM stops on p0 as $form (Expected keyword 'uniform' or 'nonuniform')" PASS \
                || { say "$lab premise: OpenFOAM stops on p0 as $form (rc $rc)" FAIL; tail -4 "$d/log.of"; }
        fi
        d="$W/$lab-$form-brae"
        out=$(cd "$d" && "$BIN" -case . 2>&1)
        rc=$?
        echo "$out" > "$d/log.brae"
        if [ "$form" = uniform ] || [ "$form" = internalField ]; then
            [ $rc = 0 ] && [ -f "$d/$last/$fld" ] \
                && say "$lab control: brae runs p0 as $form to its write at $last" PASS \
                || { say "$lab control: brae runs p0 as $form to its write at $last (rc $rc)" FAIL; echo "$out" | grep -v NOTICE | tail -3; }
        else
            [ $rc != 0 ] && echo "$out" | grep -q "reads p0 as a field" && [ ! -d "$d/$last" ] \
                && say "$lab refusal: brae stops on p0 as $form at start-up, naming totalPressure's field reader" PASS \
                || { say "$lab refusal: brae stops on p0 as $form at start-up, naming totalPressure's field reader (rc $rc)" FAIL; echo "$out" | grep -v NOTICE | tail -3; }
        fi
    done
}

arm S p outlet 0 simpleFoam 1
arm P p inlet 10 pimpleFoam 0.001
arm R p inlet 100200 rhoSimpleFoam 1
arm I p_rgh atmosphere 0 interFoam 0.001
[ $fail = 0 ] && echo PASS || echo FAIL
exit $fail
