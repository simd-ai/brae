#!/usr/bin/env bash
# `useImplicit true` on a patch is refused by name by brae's simpleFoam and pimpleFoam drivers.
#
# WHAT IT HOLDS. fvPatchFieldBase::readDict reads `useImplicit` for every patch field (fvPatchFieldBase.C:109), and OpenFOAM then
# assembles that coupled patch into its field's matrix implicitly. basic/simpleFoam/implicitAMI sets it on p's two cyclicAMI
# patches. brae couples through the interface and read past the entry: on validation/implicitAMI, brae restarted from
# OpenFOAM's write was 1.2e-02 from OpenFOAM's own restart, and both started from the same p without the entry agreed to 1e-12
# (Arrhenius 6099438). interFoam's writer already refused it.
# ARMS:
#   S  simpleFoam on validation/implicitAMI as shipped: refused, naming useImplicit;
#   P  pimpleFoam on pimpleFoam/RAS/pitzDaily with `useImplicit true;` on p's outlet: refused, naming it.
# CONTROL, asserted to run: BRAE_CONTROL_USE_IMPLICIT_IGNORED=1 on S (the entry read past, as before).
# Labels: fast. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binaries.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SBIN="${BRAE_SIMPLE_BIN:-$ROOT/build/brae}"
PBIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
[ -x "$SBIN" ] && [ -x "$PBIN" ] || { echo "SKIP: brae or brae_pimpleFoam not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: OpenFOAM not found at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
source "$OFBASHRC" > /dev/null 2>&1
set -u
SRC=$ROOT/validation/implicitAMI
PD=$FOAM_TUTORIALS/incompressible/pimpleFoam/RAS/pitzDaily
[ -d "$SRC" ] && [ -d "$PD" ] || { echo "SKIP: fixtures not found"; exit 77; }
grep -q "useImplicit *true" "$SRC/0/p" || { echo "FAIL: implicitAMI's p no longer sets useImplicit; the premise moved"; exit 1; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT
fail=0
say()   # <text> <PASS|FAIL>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}
refused()   # <label> <case> <binary>
{
    if ( cd "$2" && timeout 300 "$3" -case . > log 2>&1 ); then
        say "$1: refused (it ran)" FAIL
    elif grep -q "sets \`useImplicit true\`" "$2/log"; then
        say "$1: refused by name" PASS
    else
        say "$1: refused by name (it stopped on: $(grep -v NOTICE "$2/log" | tail -1 | cut -c1-80))" FAIL
    fi
}

S=$W/S
mkdir -p "$S"
cp -r "$SRC/0" "$SRC/constant" "$SRC/system" "$S/"
sed -i 's/^\(endTime *\)[^;]*;/\1 2;/' "$S/system/controlDict"
refused "S: simpleFoam on implicitAMI as shipped" "$S" "$SBIN"
( cd "$S" && BRAE_CONTROL_USE_IMPLICIT_IGNORED=1 timeout 300 "$SBIN" -case . > log.control 2>&1 ) \
    && say "control USE_IMPLICIT_IGNORED: S runs (the entry read past, as before)" PASS \
    || say "control USE_IMPLICIT_IGNORED: S runs ($(grep -v NOTICE "$S/log.control" | tail -1 | cut -c1-80))" FAIL

P=$W/P
cp -r "$PD" "$P"
python3 - "$P/0/p" <<'EOF'
import re, sys
p = sys.argv[1]
s = open(p).read()
m = re.search(r'\n([ \t]*)outlet\s*\{', s)
assert m
j = s.index('{', m.start()) + 1
s = s[:j] + '\n        useImplicit     true;' + s[j:]
open(p, 'w').write(s)
EOF
( cd "$P" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh on pitzDaily"; exit 1; }
refused "P: pimpleFoam with useImplicit on p's outlet" "$P" "$PBIN"

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
