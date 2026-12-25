#!/usr/bin/env bash
# The persistent-buffer switches of the memory profile (DeviceSimpleSolver's mesh, boundaries and constant arrays) must write
# what the solver wrote without them, byte for byte, and refuse by name where a case is not covered.
#   memx_persist_identity.sh <brae> <pitzDaily|pitzDailyT|rhoBox|refusals>
# Identity arms: off (every switch of the package =0), on (the profile), control (BRAE_CONTROL_UPLOAD_SHARE_BY_SIZE=1: an
# array views the first of its length whatever its bytes; the run must stop or write other bytes).
# refusals: each switch forced on a case it does not cover stops by name, and the profile takes the default path there with
# its notice: a moving mesh (movingCone), a coded condition (pitzDaily's inlet), Maxwell (planarPoiseuille), an orthogonal
# laplacian (pitzDaily); CONTROL BRAE_CONTROL_MESH_NO_DC_ANY=1 releases the deltaCoeffs on the orthogonal case, whose
# laplacian must stop by name.
set -u
BRAE="${1:?brae binary (the front door)}"
KIND="${2:?pitzDaily, pitzDailyT, rhoBox or refusals}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
TUT=${BRAE_OF_TUTORIALS:-/usr/lib/openfoam/openfoam2412/tutorials}

[ -x "$BRAE" ] || { echo "SKIP: no brae at $BRAE"; exit 77; }
BRAE="$(cd "$(dirname "$BRAE")" && pwd)/$(basename "$BRAE")"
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
SWITCHES="BRAE_MEMX_FIELDS_BND_COMP0 BRAE_MEMX_MESH_INVNW_WALLCELL BRAE_MEMX_MESH_NO_DC BRAE_MEMX_MESH_NO_WALLW
BRAE_MEMX_FIELDS_CONST_DROP BRAE_MEMX_FIELDS_ONES_SHARED BRAE_MEMX_PERSIST_ALIAS BRAE_MEMX_PERSIST_PCORR
BRAE_MEMX_PERSIST_CODED_CF BRAE_MEMX_PERSIST_EXTRAP"
OFF=()
for s in $SWITCHES
do
    OFF+=("$s=0")
done
# edit <controlDict> key value ...: the entries set, the function objects removed
edit()
{
    python3 - "$@" << 'PY'
import re, sys
c = sys.argv[1]; s = open(c).read()
s = re.sub(r'functions\s*\{.*\n\}', 'functions\n{\n}', s, flags=re.S)
kv = sys.argv[2:]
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
    ( cd "$W/$a" && env "$@" timeout 1500 "$BRAE" -case . > log.brae 2> err.brae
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
    # forced <stage> <arm> <switch> <why>: the switch forced stops the run by name; the profile alone takes the default path
    # with its notice
    forced()
    {
        local st=$1 a=$2 sw=$3 why=$4
        arm "$st" "$a-forced" "$sw=1"
        ! ran "$a-forced" && said "$a-forced" "$sw=1: $why: refused" \
            && say "$sw forced on $a: stops, '$sw=1: $why: refused'" ok \
            || say "$sw forced on $a: stops, '$sw=1: $why: refused' (exit $(cat "$W/$a-forced/exit.txt"))" FAIL
        said "$a-profile" "NOTICE: $sw (memory profile single) not taken: $why; the default path" \
            && say "$sw from the profile on $a: the notice, the default path" ok \
            || say "$sw from the profile on $a: the notice, the default path" FAIL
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
    arm "$S" cone-profile
    ran cone-profile && say "movingCone under the profile runs" ok \
        || say "movingCone under the profile runs ($(tail -n 1 "$W/cone-profile/err.brae" | cut -c1-100))" FAIL
    forced "$S" cone BRAE_MEMX_PERSIST_ALIAS "a moving mesh, whose refresh writes the boundary geometry"
    forced "$S" cone BRAE_MEMX_PERSIST_PCORR "a moving mesh, whose correctPhi reads the pcorr boundary"

    S=$W/stage-coded
    stage_pitz "$S" "$TUT/incompressible/simpleFoam/pitzDaily" 1
    patch_entry "$S/0/U" inlet 'type codedFixedValue; value uniform (10 0 0); name inletShear;
        code
        #{
            const vector axis(0, 0, 1);
            operator==(10.0*this->patch().Cf() ^ axis);
        #};'
    edit "$S/system/controlDict" endTime 3 writeControl timeStep writeInterval 3 purgeWrite 0
    arm "$S" coded-profile
    forced "$S" coded BRAE_MEMX_PERSIST_CODED_CF "a coded condition, whose kernel reads the boundary face centres"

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
    arm "$S" maxwell-profile
    ran maxwell-profile && say "planarPoiseuille (Maxwell) under the profile runs" ok \
        || say "planarPoiseuille (Maxwell) under the profile runs ($(tail -n 1 "$W/maxwell-profile/err.brae" | cut -c1-100))" FAIL
    forced "$S" maxwell BRAE_MEMX_FIELDS_CONST_DROP "Maxwell, whose stress reads nu as a field"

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
    arm "$S" orth-profile
    ran orth-profile && say "pitzDaily with an orthogonal laplacian under the profile runs" ok \
        || say "pitzDaily with an orthogonal laplacian under the profile runs" FAIL
    forced "$S" orth BRAE_MEMX_MESH_NO_DC "a laplacian or snGrad of the case takes the orthogonal deltaCoeffs"
    arm "$S" orth-control BRAE_CONTROL_MESH_NO_DC_ANY=1
    ! ran orth-control && said orth-control "plain deltaCoeffs, which BRAE_MEMX_MESH_NO_DC released" \
        && say "CONTROL  the deltaCoeffs released on the orthogonal case: its laplacian stops by name" ok \
        || say "CONTROL  the deltaCoeffs released on the orthogonal case: its laplacian stops by name" FAIL
    [ "$fail" = 0 ] && { echo "PASS: memx_persist_identity refusals"; exit 0; }
    echo "FAIL: memx_persist_identity refusals"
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

arm "$S" off "${OFF[@]}"
[ "$KIND" = pitzDailyT ] && arm "$S" off2 "${OFF[@]}"
arm "$S" on BRAE_MEMX_VERBOSE=1
arm "$S" control BRAE_MEMX_VERBOSE=1 BRAE_CONTROL_UPLOAD_SHARE_BY_SIZE=1
for a in off on
do
    ran "$a" && say "arm $a runs" ok || say "arm $a runs ($(tail -n 1 "$W/$a/err.brae" | cut -c1-120))" FAIL
done
[ "$fail" = 0 ] || { echo "FAIL: memx_persist_identity $KIND"; exit 1; }

# the premises: each switch says where it acts on the profile's arm, and none on the off arm
nshare=$(grep -a -m 1 -o 'BRAE_MEMX_PERSIST_ALIAS (memory profile single): [0-9]* boundary arrays' "$W/on/log.brae" \
         | grep -o '[0-9]* boundary' | grep -o '[0-9]*')
[ "${nshare:-0}" -gt 0 ] && say "PREMISE  the boundaries share $nshare arrays by content" ok \
    || say "PREMISE  the boundaries share '${nshare:-}' arrays by content" FAIL
ACTS="BRAE_MEMX_MESH_NO_DC BRAE_MEMX_MESH_NO_WALLW BRAE_MEMX_FIELDS_CONST_DROP BRAE_MEMX_FIELDS_ONES_SHARED
BRAE_MEMX_PERSIST_PCORR BRAE_MEMX_PERSIST_CODED_CF BRAE_MEMX_PERSIST_EXTRAP"
if [ "$KIND" = rhoBox ]
then
    # rhoBox's laplacian is orthogonal: the plain deltaCoeffs are read, and the switch says so
    ACTS=${ACTS/BRAE_MEMX_MESH_NO_DC /}
    said on "NOTICE: BRAE_MEMX_MESH_NO_DC (memory profile single) not taken: a laplacian or snGrad of the case takes the orthogonal" \
        && say "PREMISE  BRAE_MEMX_MESH_NO_DC keeps the deltaCoeffs an orthogonal laplacian reads, with its notice" ok \
        || say "PREMISE  BRAE_MEMX_MESH_NO_DC keeps the deltaCoeffs an orthogonal laplacian reads, with its notice" FAIL
fi
for s in $ACTS
do
    if said on "brae: memx: $s (memory profile single):" && ! said off "$s"
    then
        say "PREMISE  $s acts on the profile's arm, not on the off arm" ok
    else
        say "PREMISE  $s acts on the profile's arm, not on the off arm" FAIL
    fi
done
if [ "$KIND" = pitzDailyT ]
then
    read -r t n <<< "$(same off off2)"
    [ "$t" -gt 0 ] && [ "$n" = 0 ] && say "PREMISE  the off arm twice: $t files, $n differ" ok \
        || say "PREMISE  the off arm twice: $t files, $n differ (not reproducible here: byte identity cannot be asked)" FAIL
fi

# the gate
read -r t n <<< "$(same off on)"
[ "$t" -gt 0 ] && [ "$n" = 0 ] && say "on against off: $t written files, $n differ" ok \
    || say "on against off: $t written files, $n differ" FAIL
if ran control
then
    read -r t n <<< "$(same off control)"
    [ "$n" != 0 ] && say "CONTROL  arrays shared by length alone: the run ends and $n of $t files differ" ok \
        || say "CONTROL  arrays shared by length alone: the run ends and $n of $t files differ" FAIL
else
    say "CONTROL  arrays shared by length alone: the run stops (exit $(cat "$W/control/exit.txt"))" ok
fi
[ "$fail" = 0 ] && { echo "PASS: memx_persist_identity $KIND"; exit 0; }
echo "FAIL: memx_persist_identity $KIND"
exit 1
