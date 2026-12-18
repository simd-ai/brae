#!/usr/bin/env bash
# What a field file's boundaryField gives each patch, and what it may hold, read as OpenFOAM reads it (pimpleFoam).
#
# WHAT IT HOLDS (the user's decision of 2026-12-18, the end-to-end tutorial verification's refusal-contract fixes):
#   1. OpenFOAM's three passes over a boundaryField (GeometricBoundaryField::readField, GeometricBoundaryField.C:206-308):
#      the patch's own name; else the last LITERAL keyword naming one of its groups -- its own constraint type among
#      them (polyPatch.C:100-103) -- which beats every pattern wherever it is written; else an EMPTY patch is given an
#      empty patch field whatever pattern would match it, and any other patch takes the last pattern matching its NAME
#      (dictionary::findDict), never one matching a group name. brae tried patterns on empty patches and on group names,
#      and let a later pattern beat a literal group.
#   2. A patch nothing covers stops OpenFOAM, "Cannot find patchField entry for <patch>" (:313-337), a symmetry or other
#      constraint patch included. brae made up an entry of the patch's constraint type and ran.
#   3. `T0` on a vector field is not totalTemperature's (a scalar condition, totalTemperatureFvPatchScalarField.C:81):
#      on velocityFilmShell it is the film temperature (liquidFilmModel.C:240). brae read it as a vector and stopped on
#      "TokenStream: expected '(' got '300'" before refusing the film condition by name.
#   4. pimpleFoam looks for `fixedMean` on the turbulence fields the model reads, as OpenFOAM opens only those: a
#      laminar case's 0/k was read and stopped brae.
#   5. A constraint patch's entry of another type stops OpenFOAM, "inconsistent patch and patchField types" (fvPatchField
#      New, fvPatchFieldNew.C:134-145), unless its `patchType` names the patch's type. brae ran the entry's condition.
# ARMS (pimpleFoam/RAS/pitzDaily unless named; "runs" = 2 steps, exit 0; OpenFOAM's own run is the oracle where named):
#   F   pimpleFoam/laminar/inclinedPlaneFilm as shipped: refused naming velocityFilmShell, no tokenizer error
#   F2  the same with `T0 300;;` (filmPanel0's stray ';'): the same refusal
#   M0  upperWall made a symmetry patch (pitzDaily's is not planar), every field with its entry: OpenFOAM and brae run (control)
#   M   the same, p without the entry: OpenFOAM stops on it, and brae refuses naming upperWall
#   M2  the same, p with setConstraintTypes' literal `symmetry` and the mesh's inGroups line deleted: both run
#   E   p's frontAndBack entry replaced by a pattern "front.*" of a type brae refuses: OpenFOAM and brae run
#   E0  outlet's entry replaced by the same kind of pattern "out.*": brae refuses (the pattern pass is live; control)
#   G   p's wall entries as a literal `wall` group before a pattern ".*Wall" brae refuses: both run
#   G2  the same with a pattern "wal." that matches only the GROUP name: both run
#   K   laminar, 0/k's outlet `fixedMean`: OpenFOAM and brae run
#   K0  RAS as shipped with the same 0/k: brae refuses naming fixedMean (the refusal is still reached; control)
#   I   upperWall a symmetry patch, p's entry `zeroGradient`: OpenFOAM stops on it, and brae refuses naming both types
#   I0  the same entry with `patchType symmetry;`: both run (control: the patchType escape is honoured)
# The release before these fixes fails F, F2, M, E, G, G2 and K; before the inconsistent-types refusal, I.
# Labels: fast. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: OpenFOAM not found at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
of_env() { source "$OFBASHRC" > /dev/null 2>&1; }
of_env
set -u
PD=$FOAM_TUTORIALS/incompressible/pimpleFoam/RAS/pitzDaily
IP=$FOAM_TUTORIALS/incompressible/pimpleFoam/laminar/inclinedPlaneFilm
[ -d "$PD" ] && [ -d "$IP" ] || { echo "SKIP: tutorials not found"; exit 77; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT
fail=0
say()   # <text> <PASS|FAIL>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}
last()   # <log>: the line a run stopped on
{
    grep -v NOTICE "$1" | tail -1 | cut -c1-90
}
brae_runs()   # <label> <case>
{
    if ( cd "$2" && timeout 600 "$BIN" -case "$2" > log.brae 2>&1 ) && grep -q '^Time = ' "$2/log.brae"
    then
        say "$1: brae runs" PASS
    else
        say "$1: brae runs (it stopped on: $(last "$2/log.brae"))" FAIL
    fi
}
brae_refuses()   # <label> <case> <text the refusal must carry>
{
    if ( cd "$2" && timeout 600 "$BIN" -case "$2" > log.brae 2>&1 )
    then
        say "$1: brae refuses (it ran)" FAIL
    elif grep -qF "$3" "$2/log.brae" && ! grep -q 'TokenStream' "$2/log.brae"
    then
        say "$1: brae refuses by name" PASS
    else
        say "$1: brae refuses by name (it stopped on: $(last "$2/log.brae"))" FAIL
    fi
}
of_runs()   # <label> <case>
{
    if ( cd "$2" && timeout 600 pimpleFoam > log.of 2>&1 )
    then
        say "$1: OpenFOAM runs (oracle)" PASS
    else
        say "$1: OpenFOAM runs (oracle; it stopped on: $(grep -A3 'FOAM FATAL' "$2/log.of" | tr '\n' ' ' | cut -c1-80))" FAIL
    fi
}
of_stops()   # <label> <case> <text OpenFOAM's error must carry>
{
    if ( cd "$2" && timeout 600 pimpleFoam > log.of 2>&1 )
    then
        say "$1: OpenFOAM stops (oracle; it ran)" FAIL
    elif grep -qF "$3" "$2/log.of"
    then
        say "$1: OpenFOAM stops on it (oracle)" PASS
    else
        say "$1: OpenFOAM stops on it (oracle; it stopped on: $(grep -A3 'FOAM FATAL' "$2/log.of" | tr '\n' ' ' | cut -c1-80))" FAIL
    fi
}
edit()   # <field file> <patch entries to drop, comma separated> <entries to add, '|' between lines>
{
    python3 - "$1" "$2" "$3" <<'EOF'
import re, sys
p, drop, add = sys.argv[1], [d for d in sys.argv[2].split(',') if d], sys.argv[3]
s = open(p).read()
for name in drop:
    s, n = re.subn(r'\n[ \t]*%s[ \t]*\n[ \t]*\{[^{}]*\}' % re.escape(name), '\n', s, count=1)
    assert n == 1, 'no entry %s in %s' % (name, p)
if add:
    i = s.rindex('}')
    s = s[:i] + ''.join('    %s\n' % l for l in add.split('|')) + s[i:]
open(p, 'w').write(s)
EOF
    [ $? = 0 ] || { echo "FAIL: editing $1"; exit 1; }
}
pitz()   # <dir> [upperWall's patch type]: the tutorial, run for two steps, meshed
{
    cp -r "$PD" "$1"
    sed -i 's/^endTime .*/endTime         0.0002;/' "$1/system/controlDict"
    if [ -n "${2:-}" ]
    then
        python3 - "$1/system/blockMeshDict" "$2" <<'EOF'
import re, sys
p, t = sys.argv[1], sys.argv[2]
s = open(p).read()
i = s.index('upperWall')
j = s.index('type', i)
k = s.index(';', j)
s = s[:j] + 'type %s' % t + s[k:]
open(p, 'w').write(s)
EOF
        for f in U k epsilon nut nuTilda p
        do
            edit "$1/0/$f" upperWall "upperWall|{|    type            $2;|}"
        done
    fi
    ( cd "$1" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh $1"; exit 1; }
}
FS='type            freeSurfacePressure;|    pa              uniform 0;|    value           uniform 0;'

# F, F2: velocityFilmShell's T0
cp -r "$IP" "$W/F"
grep -q 'velocityFilmShell' "$W/F/0/U" && grep -q '^ *T0  *300;$' "$W/F/0/U" \
    || { echo "FAIL: inclinedPlaneFilm's U no longer has velocityFilmShell with T0 300"; exit 1; }
( cd "$W/F" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh F"; exit 1; }
cp -r "$W/F" "$W/F2"
sed -i 's/^\( *T0  *300\);$/\1;;/' "$W/F2/0/U"
brae_refuses "F: inclinedPlaneFilm's velocityFilmShell" "$W/F" "velocityFilmShell"
brae_refuses "F2: the same with filmPanel0's 'T0 300;;'" "$W/F2" "velocityFilmShell"

# M0, M, M2: a symmetry patch's entry
pitz "$W/M0" symmetry
grep -q 'setConstraintTypes' "$W/M0/0/p" && { echo "FAIL: pitzDaily's p includes setConstraintTypes; M needs it absent"; exit 1; }
cp -r "$W/M0" "$W/M"
edit "$W/M/0/p" upperWall ''
cp -r "$W/M" "$W/M2"
edit "$W/M2/0/p" '' 'symmetry|{|    type            symmetry;|}'
python3 - "$W/M2/constant/polyMesh/boundary" <<'EOF'
import re, sys
p = sys.argv[1]
s = open(p).read()
s, n = re.subn(r'(\n[ \t]*upperWall\s*\{[^}]*?)\n[ \t]*inGroups[^;]*;', r'\1', s, count=1)
assert n == 1, 'no inGroups line on upperWall'
open(p, 'w').write(s)
EOF
[ $? = 0 ] || { echo "FAIL: deleting upperWall's inGroups"; exit 1; }
of_runs "M0: upperWall a symmetry patch, every entry written" "$W/M0"
brae_runs "M0: upperWall a symmetry patch, every entry written" "$W/M0"
of_stops "M: p without upperWall's entry" "$W/M" "Cannot find patchField entry for upperWall"
brae_refuses "M: p without upperWall's entry" "$W/M" "no boundaryField entry for patch upperWall"
of_runs "M2: p's literal symmetry group, the mesh's inGroups line deleted" "$W/M2"
brae_runs "M2: p's literal symmetry group, the mesh's inGroups line deleted" "$W/M2"

# E, E0: a pattern on an empty patch
pitz "$W/E"
cp -r "$W/E" "$W/E0"
edit "$W/E/0/p" frontAndBack "\"front.*\"|{|    $FS|}"
edit "$W/E0/0/p" outlet "\"out.*\"|{|    $FS|}"
of_runs "E: frontAndBack (empty) matched only by a pattern" "$W/E"
brae_runs "E: frontAndBack (empty) matched only by a pattern" "$W/E"
brae_refuses "E0: outlet matched by the same kind of pattern (control)" "$W/E0" "freeSurfacePressure"

# G, G2: a literal group against a pattern
pitz "$W/G"
grep -A4 '^ *upperWall' "$W/G/constant/polyMesh/boundary" | grep -q 'inGroups.*wall' \
    || { echo "FAIL: blockMesh no longer groups upperWall as wall"; exit 1; }
cp -r "$W/G" "$W/G2"
edit "$W/G/0/p" upperWall,lowerWall "wall|{|    type            zeroGradient;|}|\".*Wall\"|{|    $FS|}"
edit "$W/G2/0/p" upperWall,lowerWall "wall|{|    type            zeroGradient;|}|\"wal.\"|{|    $FS|}"
of_runs "G: a literal 'wall' group before the pattern \".*Wall\"" "$W/G"
brae_runs "G: a literal 'wall' group before the pattern \".*Wall\"" "$W/G"
of_runs "G2: the pattern \"wal.\" matches the group name only" "$W/G2"
brae_runs "G2: the pattern \"wal.\" matches the group name only" "$W/G2"

# K, K0: fixedMean on a turbulence field the model does not read
pitz "$W/K"
edit "$W/K/0/k" outlet 'outlet|{|    type            fixedMean;|    meanValue       0;|    value           uniform 0;|}'
cp -r "$W/K" "$W/K0"
sed -i 's/^simulationType .*/simulationType  laminar;/' "$W/K/constant/turbulenceProperties"
grep -q '^simulationType  laminar;' "$W/K/constant/turbulenceProperties" || { echo "FAIL: K not laminar"; exit 1; }
of_runs "K: laminar, 0/k's outlet fixedMean" "$W/K"
brae_runs "K: laminar, 0/k's outlet fixedMean" "$W/K"
brae_refuses "K0: RAS, the same 0/k (control)" "$W/K0" "fixedMean"

# I, I0: a constraint patch's entry of another type
cp -r "$W/M0" "$W/I"
rm -rf "$W/I"/[1-9]* "$W/I"/0.0*
edit "$W/I/0/p" upperWall 'upperWall|{|    type            zeroGradient;|}'
cp -r "$W/I" "$W/I0"
edit "$W/I0/0/p" upperWall 'upperWall|{|    type            zeroGradient;|    patchType       symmetry;|}'
of_stops "I: p's upperWall (symmetry) entry zeroGradient" "$W/I" "inconsistent patch and patchField types"
brae_refuses "I: p's upperWall (symmetry) entry zeroGradient" "$W/I" "inconsistent patch and patchField types for"
of_runs "I0: the same with patchType symmetry" "$W/I0"
brae_runs "I0: the same with patchType symmetry" "$W/I0"

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
