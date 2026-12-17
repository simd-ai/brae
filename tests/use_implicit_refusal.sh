#!/usr/bin/env bash
# `useImplicit true` on a patch is refused by name by brae's simpleFoam, pimpleFoam, rhoSimpleFoam and rhoCentralFoam
# drivers, but where the driver carries it (turbulentTemperatureRadCoupledMixed on T, rhoSimpleFoam and rhoCentralFoam)
# or OpenFOAM's answer does not depend on it (a field no matrix solves: a notice names the patch).
#
# WHAT IT HOLDS. fvPatchFieldBase::readDict reads `useImplicit` for every patch field (fvPatchFieldBase.C:109), and OpenFOAM then
# assembles that coupled patch into its field's matrix implicitly. basic/simpleFoam/implicitAMI sets it on p's two cyclicAMI
# patches. brae couples through the interface and read past the entry: on validation/implicitAMI, brae restarted from
# OpenFOAM's write was 1.2e-02 from OpenFOAM's own restart, and both started from the same p without the entry agreed to 1e-12
# (Arrhenius 6099438). interFoam's writer already refused it.
# ARMS:
#   S  simpleFoam on validation/implicitAMI as shipped: refused, naming useImplicit;
#   P  pimpleFoam on pimpleFoam/RAS/pitzDaily with `useImplicit true;` on p's outlet: refused, naming it.
# rhoSimpleFoam and rhoCentralFoam read the flag past on every field before unit VFUI. OpenFOAM reads it on the patches
# of a solved matrix's field (fvMatrix.C:321-352): a scalar's solve then leaves a plain patch out of the boundary
# diagonal and source (fvScalarMatrix.C:189-214), a vector's stops (fvMatrixSolve.C:116-120), and he takes T's flags
# (heThermo.C:86).
# Their arms run on the bc_rows plate fixtures (tests/bc_rows: fixtures rho and rcf), staged by row_gate.stage from the
# rows <solver>/compressible-turbulentTemperatureRadCoupledMixed-useImplicit, arm T_plate_useImplicit:
#   RS, RC  rhoSimpleFoam, rhoCentralFoam: that arm plus `useImplicit true` on T's fixedValue patch `top`: refused,
#           naming the patch and the key;
#   AS, AC  the arm as it is (useImplicit on both sides of the turbulentTemperatureRadCoupledMixed pair, which both
#           drivers carry, ThermalPatch::useImplicit): runs, no refusal. AC adds `useImplicit true` on p's outlet, which
#           rhoCentralFoam never solves (it assigns p = rho/psi, rhoCentralFoam.C:284-287): runs, a notice naming it.
# CONTROL, asserted to run: BRAE_CONTROL_USE_IMPLICIT_IGNORED=1 on S (the entry read past, as before), and on RS (the
# refusal is refuseUseImplicit's: with it off, RS runs as AS does).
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

# RS, AS, RC, AC: staged by OpenFOAM's own mesh utilities (blockMesh, createBaffles) through row_gate.stage, a few
# steps each
OFBASHRC="$OFBASHRC" PYTHONDONTWRITEBYTECODE=1 python3 - "$W" "$ROOT" <<'EOF' \
    || { echo "FAIL: staging the plate cases"; exit 1; }
import os
import sys
W, root = sys.argv[1:3]
sys.path.insert(0, os.path.join(root, 'tests', 'bc_rows'))
import fixtures   # noqa: E402
import row_gate   # noqa: E402
import rows       # noqa: E402
ROW = '/compressible-turbulentTemperatureRadCoupledMixed-useImplicit'
for solver, tag, steps in (('rhoSimpleFoam', 'S', 2), ('rhoCentralFoam', 'C', 5)):
    spec = rows.spec(solver + ROW)
    fx = fixtures.FIXTURES[spec['fixture']]
    base = fixtures.base_fields(fx)
    dt = fixtures.time_step(fx) if fx['transient'] else 1
    arm = [a for a in spec['arms'] if a['name'] == 'T_plate_useImplicit'][0]
    top = base['T']['patches']['top']
    assert top.startswith('type fixedValue;'), top
    refused = dict(arm, edits=list(arm['edits']) + [('T', 'top', top.replace(';', '; useImplicit true;', 1))])
    accepted = dict(arm)
    if solver == 'rhoCentralFoam':
        outlet = base['p']['patches']['outlet']
        on_p = ('p', 'outlet', outlet.replace(';', '; useImplicit true;', 1))
        accepted = dict(arm, edits=list(arm['edits']) + [on_p])
    for name, a in (('R' + tag, refused), ('A' + tag, accepted)):
        case, ok = row_gate.stage(W, name, fx, base, a, spec, steps, [steps], dt)
        if not ok:
            sys.exit('FAIL: OpenFOAM does not mesh ' + name)
EOF
grep -q "useImplicit *true" "$W/AC/0/p" \
    || { echo "FAIL: AC's p does not carry useImplicit where the arm put it"; exit 1; }
refused_patch()   # <label> <case> <field> <patch>
{
    if ( cd "$2" && timeout 300 "$SBIN" -case . > log 2>&1 ); then
        say "$1: refused (it ran)" FAIL
    elif grep -q "$3 patch '$4' (type \`fixedValue\`) sets \`useImplicit true\`" "$2/log"; then
        say "$1: refused, naming $3 patch '$4' and useImplicit" PASS
    else
        say "$1: refused by name (it stopped on: $(grep -v NOTICE "$2/log" | tail -1 | cut -c1-80))" FAIL
    fi
}
runs()   # <label> <case> [<log line it must print>]
{
    if ! ( cd "$2" && timeout 300 "$SBIN" -case . > log 2>&1 ); then
        say "$1: runs (it stopped on: $(grep -v NOTICE "$2/log" | tail -1 | cut -c1-80))" FAIL
    elif grep -q "useImplicit true\`, which OpenFOAM" "$2/log"; then
        say "$1: runs without a useImplicit refusal" FAIL
    elif [ -n "${3:-}" ] && ! grep -qF "$3" "$2/log"; then
        say "$1: runs and says: $3" FAIL
    else
        say "$1: runs${3:+ and says: $3}" PASS
    fi
}
refused_patch "RS: rhoSimpleFoam, T fixedValue 'top' with useImplicit" "$W/RS" T top
runs "AS: rhoSimpleFoam, turbulentTemperatureRadCoupledMixed with useImplicit" "$W/AS"
refused_patch "RC: rhoCentralFoam, T fixedValue 'top' with useImplicit" "$W/RC" T top
runs "AC: rhoCentralFoam, turbulentTemperatureRadCoupledMixed with useImplicit, p outlet with it" "$W/AC" \
    "brae NOTICE [equivalent] rhoCentralFoam: p patch 'outlet'"
( cd "$W/RS" && BRAE_CONTROL_USE_IMPLICIT_IGNORED=1 timeout 300 "$SBIN" -case . > log.control 2>&1 ) \
    && say "control USE_IMPLICIT_IGNORED: RS runs (the refusal is refuseUseImplicit's)" PASS \
    || say "control USE_IMPLICIT_IGNORED: RS runs ($(grep -v NOTICE "$W/RS/log.control" | tail -1 | cut -c1-80))" FAIL

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
