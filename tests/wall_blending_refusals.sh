#!/bin/bash
# Item 16h-b. OpenFOAM's four blended wall functions -- epsilonWallFunction, omegaWallFunction,
# nutkWallFunction and nutUWallFunction, the only classes that reference blender_ -- read a `blending`
# word and a binomial exponent `n` from the PATCH dictionary (wallFunctionBlenders.C:59-82). Each has
# its OWN default: STEPWISE for the three, BINOMIAL with n = 2 for omega
# (omegaWallFunctionFvPatchScalarField.C:405). brae implements each one's default and nothing else, and
# used to skip the entry silently -- a case asking `blending tanh` got stepwise with no notice.
#
# The refusal must be exactly as wide as the gap. Since 2026-12-16 (Phase 2, VWALL) the legacy drivers, interFoam and
# rhoCentralFoam run every blender per face (resolveWallBlender, fv_patch_field.cuh; gated against OpenFOAM by the bc_row
# <solver>/<type>-blending rows), so arms 2, 3, 5 and 7, which refused a blender brae did not run, now assert that it
# runs; what is left to refuse is what OpenFOAM itself refuses, a word that is none of the five and an `n` below zero
# (wallFunctionBlenders.C:68-81, arms 12 and 13). The checks do NOT fire on the wall function's own default (arms 4 and
# 6), on a derived wall function that overrides calcNut and never consults the blender, and must not have taught the
# reader to swallow `n` where `n` is a vector.
#
# Fixture: validation/pitzDaily (nutkWallFunction + epsilonWallFunction on kEpsilon, omegaWallFunction
# with the model switched to kOmegaSST). One time step is enough: the refusal is in the field reader.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BRAE="${BRAE_BIN:-$ROOT/build/brae}"
SRC="$ROOT/validation/pitzDaily"
[ -x "$BRAE" ] || { echo "SKIP: no brae binary"; exit 77; }
[ -d "$SRC/constant" ] || { echo "SKIP: fixture $SRC missing"; exit 77; }
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT

fail=0
say() { printf '  %-72s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
stage() {   # stage() <model>: a clean copy of the fixture, one step, the named RAS model
    rm -rf "$W/c"; mkdir -p "$W/c"
    cp -r "$SRC/0" "$SRC/constant" "$SRC/system" "$W/c/"
    sed -i 's/^endTime.*/endTime         1;/;s/^writeInterval.*/writeInterval   1;/' "$W/c/system/controlDict"
    sed -i "s/RASModel        kEpsilon;/RASModel        $1;/" "$W/c/constant/turbulenceProperties"
}
add() {     # add() <field> <wall function type> <entry>: put an entry under every patch of that type
    python3 - "$W/c/0/$1" "$2" "$3" <<'PYEOF'
import sys
path, wf, entry = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(path).read()
old = "type            %s;" % wf
assert old in s, "no %s in %s" % (wf, path)
open(path, 'w').write(s.replace(old, old + "\n        " + entry))
PYEOF
}
run() { (cd "$W/c" && "$BRAE" -case "$W/c" 2>&1 || true); }
ran()     { echo "$1" | grep -qE "^Time = "; }
refused() { echo "$1" | grep -q "brae ERROR"; }

# ---- arm 1 (negative control): the shipped case carries no blending entry and runs -----------------
stage kEpsilon
out=$(run)
ran "$out" && ! refused "$out" \
    && say "pitzDaily kEpsilon with no blending entry runs (control)" ok \
    || { echo "$out" | tail -3; say "pitzDaily kEpsilon with no blending entry runs (control)" FAIL; }

# ---- arm 2: a blender other than nut's default runs (ported 2026-12-16) ----------------------------
stage kEpsilon; add nut nutkWallFunction "blending        max;"
out=$(run)
ran "$out" && ! refused "$out" \
    && say "nutkWallFunction + \`blending max\` runs (the blender is ported)" ok \
    || { echo "$out" | tail -3; say "nutkWallFunction + \`blending max\` runs (the blender is ported)" FAIL; }

# ---- arm 3: the same on epsilon ------------------------------------------------------------------
stage kEpsilon; add epsilon epsilonWallFunction "blending        tanh;"
out=$(run)
ran "$out" && ! refused "$out" \
    && say "epsilonWallFunction + \`blending tanh\` runs (the blender is ported)" ok \
    || { echo "$out" | tail -3; say "epsilonWallFunction + \`blending tanh\` runs (the blender is ported)" FAIL; }

# ---- arm 4 (control): the wall function's OWN default is accepted, not refused --------------------
stage kEpsilon; add nut nutkWallFunction "blending        stepwise;"
out=$(run)
ran "$out" && ! refused "$out" \
    && say "nutkWallFunction + \`blending stepwise\` runs (its own default, not blanket)" ok \
    || { echo "$out" | tail -3; say "nutkWallFunction + \`blending stepwise\` runs (its own default, not blanket)" FAIL; }

# ---- arm 5: stepwise on omega, not its default (binomial), runs (ported 2026-12-16) ------------------
stage kOmegaSST; add omega omegaWallFunction "blending        stepwise;"
out=$(run)
ran "$out" && ! refused "$out" \
    && say "omegaWallFunction + \`blending stepwise\` runs (the blender is ported)" ok \
    || { echo "$out" | tail -3; say "omegaWallFunction + \`blending stepwise\` runs (the blender is ported)" FAIL; }

# ---- arm 6 (control): binomial IS omega's default and runs ----------------------------------------
stage kOmegaSST; add omega omegaWallFunction "blending        binomial;"
out=$(run)
ran "$out" && ! refused "$out" \
    && say "omegaWallFunction + \`blending binomial\` runs (its own default)" ok \
    || { echo "$out" | tail -3; say "omegaWallFunction + \`blending binomial\` runs (its own default)" FAIL; }

# ---- arm 7: `n` is live on omega even with no blending entry, because binomial is its default: it runs --
stage kOmegaSST; add omega omegaWallFunction "n               4;"
out=$(run)
ran "$out" && ! refused "$out" \
    && say "omegaWallFunction + \`n 4\` runs (binomial's exponent is ported)" ok \
    || { echo "$out" | tail -3; say "omegaWallFunction + \`n 4\` runs (binomial's exponent is ported)" FAIL; }

# ---- arm 8 (control): the same `n` under stepwise is inert in OpenFOAM, so brae is silent ---------
stage kEpsilon; add nut nutkWallFunction "n               4;"
out=$(run)
ran "$out" && ! refused "$out" \
    && say "nutkWallFunction + \`n 4\` runs (stepwise never reads it, nor does OpenFOAM)" ok \
    || { echo "$out" | tail -3; say "nutkWallFunction + \`n 4\` runs (stepwise never reads it, nor does OpenFOAM)" FAIL; }

# ---- arm 9 (control): a wall function with NO blender is untouched -------------------------------
# nutUSpaldingWallFunction derives from nutWallFunction, not nutUWallFunction, and is one of the four
# classes that do NOT reference blender_ -- `blending` there is a dead key in OpenFOAM too, so brae
# must let it through. (nutkRoughWallFunction is the same argument: arm 11.)
stage kEpsilon
python3 - "$W/c/0/nut" <<'PYEOF'
import sys
p = sys.argv[1]
s = open(p).read()
open(p, 'w').write(s.replace("type            nutkWallFunction;",
                             "type            nutUSpaldingWallFunction;\n        blending        max;"))
PYEOF
out=$(run)
ran "$out" && ! refused "$out" \
    && say "nutUSpaldingWallFunction + \`blending max\` runs (it has no blender in OpenFOAM)" ok \
    || { echo "$out" | tail -3; say "nutUSpaldingWallFunction + \`blending max\` runs (it has no blender in OpenFOAM)" FAIL; }

# ---- arm 10 (control): `n` as a VECTOR still falls through to the unhandled-key skip --------------
# The new scalar parse is gated on the value being a number precisely so that `n (0 0 1)` -- a normal,
# not an exponent -- keeps skipping. Without the gate the reader would try to read a scalar and the
# whole file would fail to parse.
stage kEpsilon; add nut nutkWallFunction "n               (0 0 1);"
out=$(run)
ran "$out" && ! refused "$out" \
    && say "a VECTOR \`n (0 0 1)\` still parses and runs (the scalar gate)" ok \
    || { echo "$out" | tail -3; say "a VECTOR \`n (0 0 1)\` still parses and runs (the scalar gate)" FAIL; }

# ---- arm 11 (control): nutkRoughWallFunction + `blending max` runs, and runs AS nutkRough ----------
# nutkRoughWallFunction overrides calcNut and never consults the blender
# (nutkRoughWallFunctionFvPatchScalarField.C:58-127), so `blending` is a dead key there as on arm 9's
# Spalding wall. This driver carries the type now (DeviceSimpleSolver::applyNutkRoughWall, its history
# included; gated by the bc_row nutkRoughWallFunction rows), where it used to refuse it by name: the arm
# asserts the run reaches the step AND selects the rough law, so a reader that refused it, or a selector that
# fell back to nutk, both fail here.
stage kEpsilon
python3 - "$W/c/0/nut" <<'PYEOF2'
import sys
p = sys.argv[1]
s = open(p).read()
open(p, 'w').write(s.replace("type            nutkWallFunction;",
                             "type            nutkRoughWallFunction;\n        Ks              uniform 1e-4;\n"
                             "        Cs              uniform 0.5;\n        blending        max;"))
PYEOF2
out=$(run)
ran "$out" && ! refused "$out" && echo "$out" | grep -q "nut wall function: nutkRoughWallFunction" \
    && say "nutkRoughWallFunction + \`blending max\` runs as nutkRough (no blender in OpenFOAM)" ok \
    || { echo "$out" | tail -3; say "nutkRoughWallFunction + \`blending max\` runs as nutkRough (no blender in OpenFOAM)" FAIL; }

# ---- arm 12: a word that is none of the five is refused, as OpenFOAM's Enum refuses it -------------
stage kEpsilon; add nut nutkWallFunction "blending        smooth;"
out=$(run)
echo "$out" | grep -q "nutkWallFunction) sets \`blending smooth\`" \
    && say "nutkWallFunction + \`blending smooth\` refuses by name (wallFunctionBlenders.C:68-74)" ok \
    || { echo "$out" | tail -3; say "nutkWallFunction + \`blending smooth\` refuses by name (wallFunctionBlenders.C:68-74)" FAIL; }

# ---- arm 13: an `n` below zero is refused, as OpenFOAM's getCheckOrDefault refuses it ---------------
stage kOmegaSST; add omega omegaWallFunction "n               -1;"
out=$(run)
echo "$out" | grep -q "omegaWallFunction) sets \`n -1" \
    && say "omegaWallFunction + \`n -1\` refuses by name (wallFunctionBlenders.C:75-81)" ok \
    || { echo "$out" | tail -3; say "omegaWallFunction + \`n -1\` refuses by name (wallFunctionBlenders.C:75-81)" FAIL; }

[ "$fail" = 0 ] && echo "== PASSED ==" || echo "== FAILED =="
exit "$fail"
