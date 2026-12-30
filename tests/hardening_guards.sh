#!/usr/bin/env bash
# Regression lock for the single-GPU hardening fail-loud guards. Each sub-case mutates a valid case to trigger one
# guard and asserts brae exits NON-ZERO with the expected message. Fails if any guard stops firing (so a future edit
# that silently removes a guard is caught here). All guards fire at SETUP (before solving), so this is fast.
#   argv: <brae binary> <base case dir> <work dir>
set -u
BRAE="$1"; BASE="$2"; WORK="$3"
fail=0
CASE="$WORK/case"

setup() { rm -rf "$CASE"; cp -r "$BASE" "$CASE"; rm -rf "$CASE"/[1-9]* 2>/dev/null
          sed -i 's/endTime .*/endTime 1;/' "$CASE/system/controlDict"; }

expect() {   # $1=label  $2=expected substring (must appear in output, and exit must be non-zero)
    local out rc
    out=$(CUDA_VISIBLE_DEVICES=0 "$BRAE" -case "$CASE" 2>&1); rc=$?
    if [ "$rc" -eq 0 ]; then echo "FAIL [$1]: expected non-zero exit, got 0"; fail=1; return; fi
    if ! printf '%s' "$out" | grep -qF -- "$2"; then
        echo "FAIL [$1]: expected message '$2' not found"; printf '%s\n' "$out" | tail -2; fail=1; return; fi
    echo "PASS [$1]"
}

mkdir -p "$WORK"

# #15 non-Newtonian transportModel -> Newtonian-only guard
setup; sed -i 's/transportModel .*/transportModel CrossPowerLaw;/' "$CASE/constant/transportProperties"
expect "non-Newtonian(#15)" "transportModel"

# a transportProperties with no transportModel or no nu: OpenFOAM stops on both (viscosityModelNew.C:43; Newtonian.C:56,
# dimensionedType.C:102-107), brae ran them as Newtonian at nu 1e-5. The rebuilt path (BRAE_SIMPLEFOAM_V2=1) reads the
# same dictionary on its own and is held to the same refusals.
setup; sed -i '/transportModel/d' "$CASE/constant/transportProperties"
expect "no-transportModel" "has no transportModel entry"
setup; sed -i -E '/^\s*nu\b/d' "$CASE/constant/transportProperties"
expect "no-nu" "has no nu entry"
setup; sed -i '/transportModel/d' "$CASE/constant/transportProperties"
BRAE_SIMPLEFOAM_V2=1 expect "no-transportModel(v2)" "has no transportModel entry"
setup; sed -i -E '/^\s*nu\b/d' "$CASE/constant/transportProperties"
BRAE_SIMPLEFOAM_V2=1 expect "no-nu(v2)" "has no nu entry"

# #18 endTime not beyond the start time: OpenFOAM's Time runs no iteration (Time.C:785), brae refuses
setup; sed -i 's/endTime .*/endTime 0;/' "$CASE/system/controlDict"
expect "endTime<1(#18)" "is not beyond the start time"

# #17 #calc directive
setup; sed -i 's/endTime .*/endTime #calc "2*3";/' "$CASE/system/controlDict"
expect "calc-directive(#17)" "#calc"

# #10 no explicit div(phi,U)
setup; sed -i '/div(phi,U)/d' "$CASE/system/fvSchemes"
expect "no-div(phi,U)(#10)" "div(phi,U)"

# #9 internalField size mismatch
setup; sed -i 's/internalField.*/internalField nonuniform List<scalar> 2 (1 2);/' "$CASE/0/p"
expect "field-size(#9)" "size mismatch"

# #3 unsupported fvOptions source (scalarSemiImplicitSource is parsed but never applied)
setup; printf 's { type scalarSemiImplicitSource; active yes; scalarSemiImplicitSourceCoeffs { selectionMode all; injectionRateSuSp { k (1 0); } } }\n' > "$CASE/system/fvOptions"
expect "fvOptions-scalar(#3)" "cannot apply"

# #4 wall-function nut BC on a NON-wall patch -> silently inert, must fail loud.
#    (nutUSpalding/nutUBlended on a non-SA model are now HONOURED per the BC, not errors -- see setNutWall.)
#    Retype the inlet's nut (a 'patch') to a wall function; the first 'calculated' in 0/nut is the inlet.
setup; sed -i '0,/calculated/s//nutkWallFunction/' "$CASE/0/nut"
expect "wallfn-nonwall(#4)" "not 'wall'"

rm -rf "$CASE"
if [ "$fail" -ne 0 ]; then echo "HARDENING GUARDS: FAIL"; exit 1; fi
echo "HARDENING GUARDS: all guards fired"; exit 0
