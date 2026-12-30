#!/usr/bin/env bash
# residualControl's TURBULENCE criteria are honoured when the case writes them as a REGEX, which is how
# every stock tutorial writes them -- pitzDaily ships `"(k|epsilon|omega|f|v2)" 1e-3;`, T3A ships
# `"(k|omega|gammaInt|ReThetat)" 1e-4;`.
#
# WHY IT EXISTS, and what it is NOT. It was written chasing a suspected defect that turned out not to be
# one: T3A prints `NOTICE [unread] SIMPLE/residualControl/(k|omega|gammaInt|ReThetat)`, and the obvious
# reading -- that the driver looks its turbulence targets up by exact name and misses the regex -- is
# wrong. FoamDict::find is exact-then-regex already (foam_dict.cuh) and marks the matched regex key
# queried, and routing the lookup through residual_control.cuh instead changes nothing: measured, the
# regex form stops at the same iteration either way. T3A's notice is a SYMPTOM of that case diverging
# (queue item 32): the turbulence criteria are only consulted once p and U have passed, and on T3A they
# never do, so the entry is never queried and the audit reports it unread.
#
# What remained was a real behaviour with no gate on it: that a regex-keyed turbulence criterion actually
# binds end to end. This asserts it.
#
#   ARM      the regex form must stop at the SAME iteration as the exact-name form. Not a bound but an
#            equality: the two dictionaries express the identical criterion and can only differ if one of
#            them is being ignored.
#   CONTROL  the same case with the turbulence criterion REMOVED must stop somewhere else, or the arm is
#            comparing two runs that were never gated on it and would pass however the lookup behaved.
#   CONTROL  the regex arm must raise no `unread` notice for the entry -- the audit that started this.
#   WORD     the names written as words, `U.* 1e-3; k|epsilon 1e-4;`, must stop where the exact-name form
#            does. OpenFOAM compiles each residualControl name as a wordRe DETECT, quoted or not
#            (solutionControl.C:69, wordReI.H:286-290), and gates each solved field on the first name that
#            matches it (applyToField, solutionControl.C:142-157; simpleControl.C:63). With simpleFoam on the
#            PATH, OpenFOAM's own runs of the two forms must stop together, and apart from `p 1e-2;` alone.
#   CONTROL  BRAE_CONTROL_SIMPLE_RESIDUAL_LOOKUP=1 (each target looked up as a dictionary key) must move the
#            word form's stop, or the word arm passes however the names are matched.
#
# Fail-proof, 2026-09-03: with the turbulence target forced to -1 (the criterion dropped, which is the
# regression this guards against) all three arms stop at 224 instead of 322, both controls fire and the
# gate exits 1. Note what does NOT work as a fail-proof: disabling FoamDict's regex arm globally makes
# brae lose the case's SOLVER settings too and the run goes nan, which fails this gate for a reason that
# has nothing to do with residualControl.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BRAE="${BRAE_BIN:-$ROOT/build/brae}"
SRC="$ROOT/validation/pitzDaily"
OFBASHRC=${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}
# Tight enough that the turbulence residuals bind well after p and U, loose enough that they are reached.
TURB="${TURB:-1e-4}"

[ -x "$BRAE" ]     || { echo "SKIP: no brae at $BRAE"; exit 77; }
[ -d "$SRC" ]      || { echo "SKIP: fixture $SRC missing"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: OpenFOAM (blockMesh) not available"; exit 77; }
set +u
# shellcheck disable=SC1091
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v blockMesh > /dev/null 2>&1 || { echo "SKIP: blockMesh not on PATH"; exit 77; }

W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
fail=0
say() { printf '  %-64s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

cp -r "$SRC" "$W/base"; rm -rf "$W"/base/[1-9]* "$W"/base/log.*
( cd "$W/base" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; tail -5 "$W/base/log.blockMesh"; exit 1; }
grep -q '"(k|epsilon' "$W/base/system/fvSolution" \
    || { echo "FAIL: the fixture no longer writes its turbulence residualControl as a regex"; exit 1; }

# $1 label, $2 residualControl body, $3 `of` (OpenFOAM's simpleFoam) or `control` -> the iteration it stopped at, in $STOPPED
stopAt() {
    local d="$W/$1"
    rm -rf "$d"; cp -r "$W/base" "$d"; rm -rf "$d"/[1-9]* "$d/run.log"
    RC="$2" python3 - "$d" <<'PY'
import os, re, sys
f = os.path.join(sys.argv[1], 'system/fvSolution')
s = open(f).read()
s, n = re.subn(r'residualControl\s*\{[^{}]*\}', 'residualControl { %s }' % os.environ['RC'], s)
if not n:
    raise SystemExit('the fixture has no residualControl block to rewrite')
open(f, 'w').write(s)
PY
    local app=("$BRAE" .)
    [ "${3:-}" = of ] && app=(simpleFoam)
    [ "${3:-}" = control ] && app=(env BRAE_CONTROL_SIMPLE_RESIDUAL_LOOKUP=1 "$BRAE" .)
    ( cd "$d" && timeout 900 "${app[@]}" > run.log 2>&1 ) || { echo "FAIL: ${app[0]##*/} crashed on $1"; tail -5 "$d/run.log"; exit 1; }
    STOPPED=$(grep -oE 'converged in [0-9]+ iterations' "$d/run.log" | tail -1 | grep -oE '[0-9]+')
    [ -n "$STOPPED" ] || STOPPED="endTime"
}

stopAt regex "p 1e-2; U 1e-3; \"(k|epsilon|omega|f|v2)\" $TURB;" ; N_REGEX=$STOPPED
stopAt exact "p 1e-2; U 1e-3; k $TURB; epsilon $TURB;"            ; N_EXACT=$STOPPED
stopAt none  "p 1e-2; U 1e-3;"                                    ; N_NONE=$STOPPED
WORD="p 1e-2; U.* 1e-3; k|epsilon $TURB;"
stopAt word  "$WORD"                                              ; N_WORD=$STOPPED
stopAt word_control "$WORD" control                               ; N_WORD_CONTROL=$STOPPED

echo "  stopped at:  regex $N_REGEX   exact $N_EXACT   without the turbulence criterion $N_NONE"
[ "$N_REGEX" = "$N_EXACT" ] \
    && say "a regex-keyed turbulence criterion stops where the exact-name one does" ok \
    || say "a regex-keyed turbulence criterion stops where the exact-name one does (regex $N_REGEX, exact $N_EXACT)" FAIL
# The criterion must BIND, or both arms above converged on p and U and the equality proves nothing.
[ "$N_NONE" != "$N_EXACT" ] \
    && say "control: dropping the turbulence criterion changes where the run stops" ok \
    || say "control: dropping the turbulence criterion changes where the run stops (both $N_NONE)" FAIL
[ "$N_WORD" = "$N_EXACT" ] \
    && say "residualControl names written as words stop where the exact names do" ok \
    || say "residualControl names written as words stop where the exact names do (word $N_WORD, exact $N_EXACT)" FAIL
[ "$N_WORD_CONTROL" != "$N_WORD" ] \
    && say "control: the names looked up as dictionary keys stop elsewhere ($N_WORD_CONTROL)" ok \
    || say "control: the names looked up as dictionary keys stop elsewhere (both $N_WORD)" FAIL
if command -v simpleFoam > /dev/null 2>&1
then
    stopAt of_exact "p 1e-2; U 1e-3; k $TURB; epsilon $TURB;" of ; O_EXACT=$STOPPED
    stopAt of_word  "$WORD" of                                    ; O_WORD=$STOPPED
    stopAt of_p     "p 1e-2;" of                                  ; O_P=$STOPPED
    echo "  OpenFOAM stopped at:  exact $O_EXACT   word $O_WORD   p alone $O_P"
    [ "$O_WORD" = "$O_EXACT" ] && [ "$O_WORD" != "$O_P" ] \
        && say "OpenFOAM: the words stop where the exact names do, not on p alone" ok \
        || say "OpenFOAM: the words stop where the exact names do, not on p alone" FAIL
else
    echo "  simpleFoam not on PATH: OpenFOAM's runs of the word form skipped"
fi
# ...and neither run may report the entry unread: that audit is what found this.
if grep -qiE "NOTICE.*unread.*residualControl" "$W/regex/run.log"; then
    say "control: the regex entry is not reported unread" FAIL
    grep -iE "NOTICE.*unread.*residualControl" "$W/regex/run.log" | head -2
else
    say "control: the regex entry is not reported unread" ok
fi

[ $fail = 0 ] && echo PASS || { echo FAIL; exit 1; }
