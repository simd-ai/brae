#!/bin/bash
# Two lookups DeviceSimpleSolver's drivers made differently from OpenFOAM, against OpenFOAM's own runs:
#
#   A  grad(U)'s cellLimited coefficient when the limiter comes from gradSchemes `default` alone. fvc::grad(U) looks up
#      `grad(U)`, then a quoted pattern, then `default` (schemesLookupDetail.C:76-89); brae read the coefficient from a
#      statement spelling `grad(U)` only, so `default cellLimited Gauss linear 1` ran the unlimited gradient.
#      validation/pitzDaily (kEpsilon, div(phi,U) linearUpwind grad(U)), grad(p) named `Gauss linear` on every arm.
#        named    default cellLimited Gauss linear 1; grad(U) cellLimited Gauss linear 1
#        default  default cellLimited Gauss linear 1 (no grad(U))
#        plain    default cellLimited Gauss linear 1; grad(U) Gauss linear
#   B  kOmegaSSTLM's SST constants, from RAS.optionalSubDict(type() + "Coeffs") = kOmegaSSTLMCoeffs (RASModel.C:72); brae
#      read kOmegaSSTCoeffs, which OpenFOAM's kOmegaSSTLM never opens. validation/T3A.
#        lmbase   as shipped (no sub-dictionary)
#        lmown    kOmegaSSTLMCoeffs { a1 0.25; }
#        lmsst    kOmegaSSTCoeffs { a1 0.25; }
# THE ORACLE is OpenFOAM's relation between the arms, not a bound: its `default` arm is byte-identical to its `named` arm and
# differs from `plain`; its lmsst arm is byte-identical to lmbase and lmown differs from it. brae must show the same
# relations, byte for byte, on every field the run writes (the pressure solve is the AMG-PCG on every arm, so no arm is held
# to OpenFOAM's iterate here; the limited and named-coefficient paths themselves are gated elsewhere).
# MEASURED, the release build (main 96c7f9dd, Arrhenius 6919370): brae's `default` arm differed from `named`, its lmown arm
# was byte-identical to lmbase and its lmsst arm was not -- the two lookups this replaces; every premise held.
# CONTROLS, each asserted red: BRAE_CONTROL_GRADU_LIMIT_NAMED_ONLY=1 (`default` no longer equals `named`) and
# BRAE_CONTROL_SST_LM_COEFFS_SST_NAME=1 (lmsst no longer equals lmbase).
# Honours BRAE_BIN and OFBASHRC; exits 77 without the binary, a GPU or OpenFOAM.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BRAE="${BRAE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
PITZ="$ROOT/validation/pitzDaily"
T3A="$ROOT/validation/T3A"
NA=20
NB=20
[ -x "$BRAE" ] || { echo "SKIP: no brae binary"; exit 77; }
[ -d "$PITZ/constant/polyMesh" ] && [ -d "$T3A/constant/polyMesh" ] || { echo "SKIP: fixture missing"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: OpenFOAM not found at $OFBASHRC"; exit 77; }
set +u
set --
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v simpleFoam > /dev/null 2>&1 || { echo "SKIP: simpleFoam not on the PATH"; exit 77; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT

fail=0
say()
{
    printf '  %-96s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}

# stage <dir> <source> <iterations> <arm>: the case at 0, run to <iterations>, written there only
stage()
{
    rm -rf "$1"
    mkdir -p "$1"
    cp -r "$2/constant" "$2/system" "$1/"
    if [ -d "$2/0.orig" ]; then cp -r "$2/0.orig" "$1/0"; else cp -r "$2/0" "$1/0"; fi
    rm -f "$1/0/C" "$1/0/Cx" "$1/0/Cy" "$1/0/Cz" "$1/0/V" "$1/0/y"
    python3 - "$1" "$3" "$4" <<'PYEOF'
import re, sys
d, n, arm = sys.argv[1], int(sys.argv[2]), sys.argv[3]
def sub(path, pat, rep):
    s = open(path).read()
    s2, k = re.subn(pat, rep, s, count=1, flags=re.S)
    assert k == 1, (path, pat)
    open(path, 'w').write(s2)
c = d + '/system/controlDict'
s = open(c).read()
s = re.sub(r'functions\s*\{.*', '', s, flags=re.S)
s = re.sub(r'\bendTime\s+[^;]*;', 'endTime %d;' % n, s)
s = re.sub(r'\bwriteInterval\s+[^;]*;', 'writeInterval %d;' % n, s)
s = re.sub(r'\bwritePrecision\s+[^;]*;', 'writePrecision 16;', s)
open(c, 'w').write(s + '\n')
g = {
    'named':   'default cellLimited Gauss linear 1;\n    grad(p) Gauss linear;\n    grad(U) cellLimited Gauss linear 1;',
    'default': 'default cellLimited Gauss linear 1;\n    grad(p) Gauss linear;',
    'plain':   'default cellLimited Gauss linear 1;\n    grad(p) Gauss linear;\n    grad(U) Gauss linear;',
}
if arm in g:
    sub(d + '/system/fvSchemes', r'gradSchemes\s*\{[^}]*\}', 'gradSchemes\n{\n    ' + g[arm] + '\n}')
t = {
    'lmown': 'kOmegaSSTLMCoeffs { a1 0.25; }',
    'lmsst': 'kOmegaSSTCoeffs { a1 0.25; }',
}
if arm in t:
    sub(d + '/constant/turbulenceProperties', r'(RASModel\s+kOmegaSSTLM;)', r'\1\n    ' + t[arm])
PYEOF
}
ofrun()   # ofrun <dir> <iterations>
{
    ( cd "$1" && simpleFoam > log.of 2>&1 ) && [ -d "$1/$2" ] || { tail -3 "$1/log.of"; echo "FAIL: OpenFOAM did not reach $2 in $1"; exit 1; }
}
braerun()   # braerun <dir> <iterations> [env...]
{
    local d=$1 n=$2
    shift 2
    ( cd "$d" && env "$@" "$BRAE" -case "$d" > log.brae 2>&1 ) && [ -d "$d/$n" ] \
        || { grep -a 'brae' "$d/log.brae" | tail -3; echo "FAIL: brae did not reach $n in $d"; exit 1; }
}
# same <a> <b>: every field file written at the end time byte-identical (the end time is each case's only write)
same()
{
    local ta tb f
    ta=$(ls -d "$1"/[1-9]* | head -1)
    tb=$(ls -d "$2"/[1-9]* | head -1)
    for f in "$ta"/*
    do
        [ -f "$f" ] || continue
        cmp -s "$f" "$tb/$(basename "$f")" || return 1
    done
    return 0
}
check()   # check <label> <expect same|diff> <a> <b>
{
    local got=diff
    same "$3" "$4" && got=same
    [ "$got" = "$2" ] && say "$1: $got" ok || say "$1: $got, expected $2" FAIL
}

echo "== A: grad(U)'s limiter from gradSchemes default (validation/pitzDaily, $NA iterations)"
for arm in named default plain
do
    stage "$W/of_$arm" "$PITZ" $NA $arm
    ofrun "$W/of_$arm" $NA
    stage "$W/br_$arm" "$PITZ" $NA $arm
    braerun "$W/br_$arm" $NA
done
check "PREMISE OpenFOAM default vs named" same "$W/of_default" "$W/of_named"
check "PREMISE OpenFOAM named vs plain" diff "$W/of_named" "$W/of_plain"
check "brae default vs named" same "$W/br_default" "$W/br_named"
check "brae named vs plain" diff "$W/br_named" "$W/br_plain"
stage "$W/br_ctlA" "$PITZ" $NA default
braerun "$W/br_ctlA" $NA BRAE_CONTROL_GRADU_LIMIT_NAMED_ONLY=1
check "CONTROL BRAE_CONTROL_GRADU_LIMIT_NAMED_ONLY=1: default vs named" diff "$W/br_ctlA" "$W/br_named"

echo "== B: kOmegaSSTLM's coefficient dictionary (validation/T3A, $NB iterations)"
for arm in lmbase lmown lmsst
do
    stage "$W/of_$arm" "$T3A" $NB $arm
    ofrun "$W/of_$arm" $NB
    stage "$W/br_$arm" "$T3A" $NB $arm
    braerun "$W/br_$arm" $NB
done
check "PREMISE OpenFOAM lmsst vs lmbase" same "$W/of_lmsst" "$W/of_lmbase"
check "PREMISE OpenFOAM lmown vs lmbase" diff "$W/of_lmown" "$W/of_lmbase"
check "brae lmsst vs lmbase" same "$W/br_lmsst" "$W/br_lmbase"
check "brae lmown vs lmbase" diff "$W/br_lmown" "$W/br_lmbase"
stage "$W/br_ctlB" "$T3A" $NB lmsst
braerun "$W/br_ctlB" $NB BRAE_CONTROL_SST_LM_COEFFS_SST_NAME=1
check "CONTROL BRAE_CONTROL_SST_LM_COEFFS_SST_NAME=1: lmsst vs lmbase" diff "$W/br_ctlB" "$W/br_lmbase"

[ $fail = 0 ] && echo PASS || echo FAIL
exit $fail
