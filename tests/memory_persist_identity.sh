#!/usr/bin/env bash
# DeviceSimpleSolver's persistent buffers, the only path wherever the case takes them: the mesh's, the boundaries' and the
# constant arrays shared by content, dropped where nothing reads them, or made where they are read. Under the slab stress the
# run must write the default run's bytes, byte for byte, and a case a saving does not cover must run the code it replaced.
#   memory_persist_identity.sh <brae> <pitzDaily|pitzDailyT|rhoBox|refusals>
# Arms: default; on pitzDailyT default twice (the premise: the case repeats itself here); stress
# (BRAE_MEMX_ALLOC_SPLIT_STRESS=1: every block given back holds 0xff, extents move); reference (optional: BRAE_REFERENCE_BRAE,
# a brae built from an earlier tree, on the same stage; NOT RUN when it is unset).
# CONTROL, against the default arm, and the premise that the sharing runs on the case: BRAE_CONTROL_UPLOAD_SHARE_BY_SIZE=1 (an
# array views the first of its length, whatever its bytes) must stop or write other bytes.
# refusals: the cases a saving does not cover, each by its default arm, which its stress arm (and the reference, where one is
# given) must match: a moving mesh (movingCone), a coded condition (pitzDaily's inlet), Maxwell (planarPoiseuille), an
# orthogonal laplacian (pitzDaily). CONTROL BRAE_CONTROL_MESH_NO_DC_ANY=1 releases the deltaCoeffs on the orthogonal case,
# whose laplacian must stop by name: the premise that an uncovered case keeps what it reads. planarPoiseuille does not
# repeat itself to the bit on any build: its p and phi are round-off of a zero field (p 2.5e-15 at most, two runs of one
# binary 1e-22 apart; phi 4e-19, 8e-27 apart). It is held on U, U_0 and sigma to 1e-15 relative (two runs: 1e-23), with
# default twice as the premise and nu nudged by one part in 1e6 as the CONTROL that must fail the bound (sigma moves 2.2e-07
# in the three steps; a nudge of 1e-9 moved it only 6.4e-17, under the bound); p and phi are reported, not gated. A nu
# released while the stress reads it reads the stress arm's 0xff, a NaN, which no bound passes.
# Not claimed: that the bytes equal the path these savings replaced: that was checked when they became the only path
# (reference arm on an older build).
set -u
BRAE="${1:?brae binary (the front door)}"
KIND="${2:?pitzDaily, pitzDailyT, rhoBox or refusals}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
TUT=${BRAE_OF_TUTORIALS:-/usr/lib/openfoam/openfoam2412/tutorials}

[ -x "$BRAE" ] || { echo "SKIP: no brae at $BRAE"; exit 77; }
BRAE="$(cd "$(dirname "$BRAE")" && pwd)/$(basename "$BRAE")"
REF=${BRAE_REFERENCE_BRAE:-}
if [ -n "$REF" ]
then
    [ -x "$REF" ] || { echo "FAIL: BRAE_REFERENCE_BRAE=$REF is not an executable"; exit 1; }
    REF="$(cd "$(dirname "$REF")" && pwd)/$(basename "$REF")"
fi
# the stress arm sets its own variable; every other arm runs without it
unset BRAE_MEMX_ALLOC_SPLIT_STRESS
BIN=$BRAE
[ -f "$OFBASHRC" ] || { echo "SKIP: real OpenFOAM not available (its blockMesh stages the case)"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
set --
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v blockMesh > /dev/null 2>&1 || { echo "SKIP: blockMesh not on PATH"; exit 77; }

W=${BRAE_GATE_OUT:-$(mktemp -d)}
mkdir -p "$W"
[ -n "${BRAE_GATE_OUT:-}" ] || trap 'rm -rf "$W"' EXIT
export PYTHONDONTWRITEBYTECODE=1
fail=0
say() { printf '  %-110s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
# edit <controlDict> key value ...: the entries set, the function objects removed
edit()
{
    python3 - "$@" << 'PY'
import re, sys
c = sys.argv[1]; s = open(c).read()
s = re.sub(r'functions\s*\{.*\n\}', 'functions\n{\n}', s, flags=re.S)
kv = sys.argv[2:]
# 17 digits, the round trip of a double: at a tutorial's 6 a byte comparison hides any difference under 1e-06
if c.endswith('controlDict') and 'writePrecision' not in kv[::2]:
    kv += ['writePrecision', '17']
for key, value in zip(kv[::2], kv[1::2]):
    s, n = re.subn(r'(?m)^%s\s+[^;]*;' % key, '%-15s %s;' % (key, value), s)
    if n == 0:
        s += '\n%-15s %s;\n' % (key, value)
open(c, 'w').write(s)
PY
}
# refine <blockMeshDict> <k>: every block's cell counts times k (the third only where it is more than one)
refine()
{
    python3 - "$1" "$2" << 'PY'
import re, sys
p, k = sys.argv[1], int(sys.argv[2])
s = open(p).read()
def sub(m):
    n = [int(x) for x in m.group(2).split()]
    n = [n[0]*k, n[1]*k, n[2]*k if n[2] > 1 else 1]
    return m.group(1) + '(%d %d %d)' % tuple(n)
s, c = re.subn(r'(hex\s*\([^)]*\)\s*(?:\w+\s*)?)\(\s*(\d+\s+\d+\s+\d+)\s*\)', sub, s)
if c == 0:
    sys.exit('refine: no block in ' + p)
open(p, 'w').write(s)
PY
}
residuals_off()
{
    python3 - "$1" << 'PY'
import re, sys
p = sys.argv[1]; s = open(p).read()
open(p, 'w').write(re.sub(r'residualControl\s*\{[^}]*\}', 'residualControl\n    {\n    }', s, flags=re.S))
PY
}
# patch <field file> <patch> <body>: the patch's dictionary replaced
patch_entry()
{
    python3 - "$1" "$2" "$3" << 'PY'
import re, sys
p, name, body = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(p).read()
m = re.search(r'\n(\s*)%s\s*\n\s*\{' % re.escape(name), s)
if not m:
    sys.exit('patch_entry: no patch %s in %s' % (name, p))
i = s.index('{', m.start())
d = 0
for j in range(i, len(s)):
    d += {'{': 1, '}': -1}.get(s[j], 0)
    if d == 0:
        break
s = s[:i] + '{\n        ' + body + '\n    }' + s[j + 1:]
open(p, 'w').write(s)
PY
}
# arm <stage> <name> [NAME=VALUE ...]: a copy of the stage run through the front door; its exit code in <arm>/exit.txt
arm()
{
    local st=$1 a=$2
    shift 2
    rm -rf "${W:?}/$a"
    cp -r "$st" "$W/$a"
    rm -f "$W/$a"/constant/polyMesh/.brae_*
    ( cd "$W/$a" && env "$@" timeout 1500 "$BIN" -case . > log.brae 2> err.brae
      echo $? > exit.txt )
}
timedirs()
{
    find "$1" -maxdepth 1 -mindepth 1 -type d -regextype posix-extended -regex '.*/[0-9][0-9.eE+-]*' ! -name 0 -printf '%f\n' \
        | sort -g | tr '\n' ' '
}
# same <a> <b>: every file of every written time directory of a, byte for byte in b; prints "<files> <differing>"
same()
{
    local t=0 n=0 d f
    for d in $(timedirs "$W/$1")
    do
        for f in $(cd "$W/$1/$d" && find . -type f | LC_ALL=C sort)
        do
            t=$((t + 1))
            cmp -s "$W/$1/$d/$f" "$W/$2/$d/$f" || n=$((n + 1))
        done
    done
    [ "$(timedirs "$W/$1")" = "$(timedirs "$W/$2")" ] || n=$((n + 1))
    echo "$t $n"
}
ran() { [ "$(cat "$W/$1/exit.txt" 2> /dev/null)" = 0 ]; }
said() { grep -aq -- "$2" "$W/$1/log.brae" "$W/$1/err.brae"; }
stage_pitz()
{
    local S=$1 SRC=$2 k=$3
    [ -d "$SRC" ] || { echo "SKIP: no tutorial at $SRC"; exit 77; }
    rm -rf "$S"
    mkdir -p "$S"
    cp -r "$SRC/0" "$SRC/constant" "$SRC/system" "$S/"
    [ "$k" -gt 1 ] && { refine "$S/system/blockMeshDict" "$k" || { echo "FAIL: refine"; exit 1; }; }
    ( cd "$S" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh $SRC"; exit 1; }
}

if [ "$KIND" = refusals ]
then
    if [ -n "$REF" ]
    then
        echo "== reference: $REF"
    else
        echo "  NOT RUN  the reference arms: BRAE_REFERENCE_BRAE is unset (a brae built from an earlier tree)"
    fi
    # uncovered <stage> <arm> <what>: a case a saving does not cover runs the code the saving replaced there: its default arm
    # runs, and its stress arm, and the reference where one is given, write the default arm's bytes
    uncovered()
    {
        local st=$1 a=$2 what=$3 t n
        arm "$st" "$a"
        arm "$st" "$a-stress" BRAE_MEMX_ALLOC_SPLIT_STRESS=1
        ran "$a" && say "$what: the default arm runs" ok \
            || say "$what: the default arm runs ($(tail -n 1 "$W/$a/err.brae" | cut -c1-100))" FAIL
        read -r t n <<< "$(same "$a" "$a-stress")"
        [ "$t" -gt 0 ] && [ "$n" = 0 ] && say "$what: stress against default, $t written files, $n differ" ok \
            || say "$what: stress against default, $t written files, $n differ" FAIL
        if [ -n "$REF" ]
        then
            BIN=$REF
            arm "$st" "$a-ref"
            BIN=$BRAE
            read -r t n <<< "$(same "$a" "$a-ref")"
            what="$what: the reference against default, exit $(cat "$W/$a-ref/exit.txt"), $t written files, $n differ"
            ran "$a-ref" && [ "$t" -gt 0 ] && [ "$n" = 0 ] && say "$what" ok || say "$what" FAIL
        fi
    }
    S=$W/stage-cone
    rm -rf "$S"
    mkdir -p "$S"
    SRC="$TUT/incompressible/pimpleFoam/laminar/movingCone"
    [ -d "$SRC/system" ] || { echo "SKIP: no movingCone at $SRC"; exit 77; }
    cp -r "$SRC/0" "$SRC/constant" "$SRC/system" "$S/"
    ( cd "$S" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh movingCone"; exit 1; }
    dt=$(sed -n -E 's/^deltaT\s+([^;]*);.*/\1/p' "$S/system/controlDict" | head -n 1)
    edit "$S/system/controlDict" endTime "$(python3 -c "print(3 * $dt)")" writeControl timeStep writeInterval 3 purgeWrite 0
    uncovered "$S" cone "movingCone (a moving mesh: its refresh writes the boundary geometry, its correctPhi reads pcorr's)"

    S=$W/stage-coded
    stage_pitz "$S" "$TUT/incompressible/simpleFoam/pitzDaily" 1
    patch_entry "$S/0/U" inlet 'type codedFixedValue; value uniform (10 0 0); name inletShear;
        code
        #{
            const vector axis(0, 0, 1);
            operator==(10.0*this->patch().Cf() ^ axis);
        #};'
    edit "$S/system/controlDict" endTime 3 writeControl timeStep writeInterval 3 purgeWrite 0
    uncovered "$S" coded "pitzDaily, a coded inlet (its kernel reads the boundary face centres)"

    S=$W/stage-maxwell
    PP="$TUT/incompressible/pimpleFoam/laminar/planarPoiseuille/setups.orig"
    [ -d "$PP/Maxwell" ] || { echo "SKIP: no planarPoiseuille Maxwell at $PP"; exit 77; }
    rm -rf "$S"
    mkdir -p "$S"
    cp -aRL "$PP/common/." "$S/"
    cp -aRL "$PP/Maxwell/constant/." "$S/constant/" 2> /dev/null || true
    cp -aRL "$PP/Maxwell/system/." "$S/system/" 2> /dev/null || true
    [ -d "$PP/Maxwell/0.orig" ] && cp -aRL "$PP/Maxwell/0.orig/." "$S/0.orig/"
    cp -r "$S/0.orig" "$S/0"
    ( cd "$S" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh planarPoiseuille"; exit 1; }
    dt=$(sed -n -E 's/^deltaT\s+([^;]*);.*/\1/p' "$S/system/controlDict" | head -n 1)
    edit "$S/system/controlDict" endTime "$(python3 -c "print(3 * $dt)")" writeControl timeStep writeInterval 3 purgeWrite 0
    # near <a> <b>: U, U_0 and sigma of a's last written time against b's at 1e-15 relative (check_fields.py); prints
    # "<exit> <worst figure>"
    near()
    {
        local d
        d=$(timedirs "$W/$1" | awk '{print $NF}')
        [ -n "$d" ] && [ -d "$W/$2/$d" ] || { echo "1 no common time"; return; }
        python3 "$ROOT/tests/check_fields.py" fields "$W/$1/$d" "$W/$2/$d" 1e-15 U U_0 sigma > "$W/$2.near" 2>&1
        echo "$? $(tail -n 1 "$W/$2.near")"
    }
    # roundoff <a> <b>: p and phi's worst relative difference, reported
    roundoff()
    {
        local d
        d=$(timedirs "$W/$1" | awk '{print $NF}')
        python3 "$ROOT/tests/check_fields.py" fields "$W/$1/$d" "$W/$2/$d" 1 p phi 2>&1 | tail -n 1
    }
    what="planarPoiseuille, Maxwell (its stress reads nu as a field)"
    arm "$S" maxwell
    arm "$S" maxwell-2
    arm "$S" maxwell-stress BRAE_MEMX_ALLOC_SPLIT_STRESS=1
    C=$W/stage-maxwell-control
    rm -rf "$C"
    cp -r "$S" "$C"
    sed -i -E 's/^(nu[[:space:]]+)0\.1;/\10.1000001;/' "$C/constant/transportProperties"
    grep -Eq '^nu[[:space:]]+0\.1000001;' "$C/constant/transportProperties" \
        || { echo "FAIL: staging the Maxwell control (nu 0.1 not found)"; exit 1; }
    arm "$C" maxwell-control
    ran maxwell && say "$what: the default arm runs" ok \
        || say "$what: the default arm runs ($(tail -n 1 "$W/maxwell/err.brae" | cut -c1-100))" FAIL
    read -r rc fig <<< "$(near maxwell maxwell-2)"
    ran maxwell-2 && [ "$rc" = 0 ] && say "PREMISE  $what: default twice, U U_0 sigma ($fig)" ok \
        || say "PREMISE  $what: default twice, U U_0 sigma ($fig)" FAIL
    read -r t n <<< "$(same maxwell maxwell-2)"
    say "$what: default twice, $t written files, $n differ in bytes; p and phi $(roundoff maxwell maxwell-2)" reported
    read -r rc fig <<< "$(near maxwell maxwell-stress)"
    ran maxwell-stress && [ "$rc" = 0 ] && say "$what: stress against default, U U_0 sigma ($fig)" ok \
        || say "$what: stress against default, U U_0 sigma ($fig)" FAIL
    if [ -n "$REF" ]
    then
        BIN=$REF
        arm "$S" maxwell-ref
        BIN=$BRAE
        read -r rc fig <<< "$(near maxwell maxwell-ref)"
        ran maxwell-ref && [ "$rc" = 0 ] && say "$what: the reference against default, U U_0 sigma ($fig)" ok \
            || say "$what: the reference against default, exit $(cat "$W/maxwell-ref/exit.txt"), U U_0 sigma ($fig)" FAIL
    fi
    read -r rc fig <<< "$(near maxwell maxwell-control)"
    ran maxwell-control && [ "$rc" != 0 ] && say "CONTROL  $what: nu nudged by 1e-6 fails the bound ($fig)" ok \
        || say "CONTROL  $what: nu nudged by 1e-6 fails the bound ($fig)" FAIL

    S=$W/stage-orth
    stage_pitz "$S" "$TUT/incompressible/simpleFoam/pitzDaily" 1
    python3 - "$S/system/fvSchemes" << 'PY'
import re, sys
p = sys.argv[1]; s = open(p).read()
s = re.sub(r'laplacianSchemes\s*\{[^}]*\}', 'laplacianSchemes\n{\n    default         Gauss linear orthogonal;\n}', s, flags=re.S)
s = re.sub(r'snGradSchemes\s*\{[^}]*\}', 'snGradSchemes\n{\n    default         orthogonal;\n}', s, flags=re.S)
open(p, 'w').write(s)
PY
    edit "$S/system/controlDict" endTime 3 writeControl timeStep writeInterval 3 purgeWrite 0
    uncovered "$S" orth "pitzDaily, an orthogonal laplacian (it reads the plain deltaCoeffs)"
    arm "$S" orth-control BRAE_CONTROL_MESH_NO_DC_ANY=1
    ! ran orth-control && said orth-control "reads the device mesh's plain deltaCoeffs, which the solver released as unread" \
        && say "CONTROL  the deltaCoeffs released on the orthogonal case: its laplacian stops by name" ok \
        || say "CONTROL  the deltaCoeffs released on the orthogonal case: its laplacian stops by name" FAIL
    [ "$fail" = 0 ] && { echo "PASS: memory_persist_identity refusals"; exit 0; }
    echo "FAIL: memory_persist_identity refusals"
    exit 1
fi

S=$W/stage
case $KIND in
    pitzDaily|pitzDailyT)
        [ "$KIND" = pitzDaily ] && SRC="$TUT/incompressible/simpleFoam/pitzDaily" \
                                || SRC="$TUT/incompressible/pimpleFoam/RAS/pitzDaily"
        # the transient case at 2x and deltaT 5e-06, a tenth of the tutorial's step for the mesh: at 5x and 2e-05 it
        # diverged by its tenth step
        [ "$KIND" = pitzDailyT ] && k=2 || k=5
        stage_pitz "$S" "$SRC" $k
        if [ "$KIND" = pitzDaily ]
        then
            edit "$S/system/controlDict" endTime 20 writeControl timeStep writeInterval 20 purgeWrite 0
            residuals_off "$S/system/fvSolution"
        else
            edit "$S/system/controlDict" deltaT 5e-06 endTime 0.0001 adjustTimeStep no writeControl timeStep \
                 writeInterval 10 purgeWrite 0
        fi
        ;;
    rhoBox)
        SRC="$ROOT/validation/rhoBox"
        [ -d "$SRC" ] || { echo "SKIP: fixture $SRC missing"; exit 77; }
        rm -rf "$S"
        cp -r "$SRC" "$S"
        rm -rf "$S"/[1-9]* "$S"/log.*
        mkdir -p "$S/0" && cp "$S"/0.orig/* "$S/0/"
        refine "$S/system/blockMeshDict" 16 || { echo "FAIL: refine"; exit 1; }
        ( cd "$S" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }
        edit "$S/system/controlDict" endTime 40 writeControl timeStep writeInterval 40 purgeWrite 0
        residuals_off "$S/system/fvSolution"
        ;;
    *)
        echo "FAIL: no case $KIND"
        exit 1
        ;;
esac
cells=$(grep -a -m 1 -o 'nCells: *[0-9]*' "$S/constant/polyMesh/owner" | grep -o '[0-9]*$')
echo "== $KIND: $cells cells"

arm "$S" default
[ "$KIND" = pitzDailyT ] && arm "$S" default2
arm "$S" stress BRAE_MEMX_ALLOC_SPLIT_STRESS=1
arm "$S" control BRAE_CONTROL_UPLOAD_SHARE_BY_SIZE=1
if [ -n "$REF" ]
then
    echo "== reference: $REF"
    BIN=$REF
    arm "$S" ref
    BIN=$BRAE
fi
for a in default stress
do
    ran "$a" && say "arm $a runs" ok || say "arm $a runs ($(tail -n 1 "$W/$a/err.brae" | cut -c1-120))" FAIL
done
[ "$fail" = 0 ] || { echo "FAIL: memory_persist_identity $KIND"; exit 1; }

# the premise
if [ "$KIND" = pitzDailyT ]
then
    read -r t n <<< "$(same default default2)"
    [ "$t" -gt 0 ] && [ "$n" = 0 ] && say "PREMISE  the default arm twice: $t files, $n differ" ok \
        || say "PREMISE  the default arm twice: $t files, $n differ (not reproducible here: byte identity cannot be asked)" FAIL
fi

# the gate
read -r t n <<< "$(same default stress)"
[ "$t" -gt 0 ] && [ "$n" = 0 ] && say "stress against default: $t written files, $n differ" ok \
    || say "stress against default: $t written files, $n differ" FAIL
if [ -n "$REF" ]
then
    read -r t n <<< "$(same default ref)"
    what="the reference against default: exit $(cat "$W/ref/exit.txt"), $t written files, $n differ"
    ran ref && [ "$t" -gt 0 ] && [ "$n" = 0 ] && say "$what" ok || say "$what" FAIL
else
    echo "  NOT RUN  the reference arm: BRAE_REFERENCE_BRAE is unset (a brae built from an earlier tree)"
fi
if ran control
then
    read -r t n <<< "$(same default control)"
    [ "$n" != 0 ] && say "CONTROL  arrays shared by length alone: the run ends and $n of $t files differ" ok \
        || say "CONTROL  arrays shared by length alone: the run ends and $n of $t files differ" FAIL
else
    say "CONTROL  arrays shared by length alone: the run stops (exit $(cat "$W/control/exit.txt"))" ok
fi
[ "$fail" = 0 ] && { echo "PASS: memory_persist_identity $KIND"; exit 0; }
echo "FAIL: memory_persist_identity $KIND"
exit 1
