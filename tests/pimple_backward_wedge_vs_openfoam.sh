#!/usr/bin/env bash
# pimpleFoam under backward on a wedge mesh against OpenFOAM v2412: fvc::ddtCorr's two old levels, each with its own stored
# patch values, through a continuous run, an adjustable deltaT and restarts in both directions.
#
# WHAT IT HOLDS. backward's correction reads both old levels on the boundary as OpenFOAM stores them:
# dotInterpolate(Sf, coefft0*U.oldTime() - coefft00*U.oldTime().oldTime()) (backwardDdtScheme.C:766-771, fvcDdtPhiCorr).
# U_0_0 is U_0 aged by storeOldTime, its patch values those U_0 held (GeometricField.C:923-950); at a restart it is U_0 as
# read, each patch as its constructor left it (a wedge's evaluated from U_0's cells, wedgeFvPatchField.C). brae stored the
# old level's patch values (advanceTime) but re-blended the old-old level's cells through U's descriptor as it stands, whose
# wedge refValue is rebuilt from the NEW U: the two levels stopped cancelling on the wedge planes.
#
# THE CASE. incompressible/pimpleFoam/laminar/movingCone on a STATIC mesh (staticFvMesh; the cone a fixedValue (1 0 0), so
# the flow is driven), backward, laplacian and snGrad uncorrected, every solve tight (tolerance 1e-12, relTol 0), six steps
# at deltaT 5e-6 written every step at writePrecision 17 and timePrecision 18.
#
# ARMS, every entry of U p phi on its own scale (tests/pimple_entry_compare.py) within the arm's bound
#   P  premises: OpenFOAM restarted from its third step equals its continuous run at steps 4-6, and writes U_0 there
#   C  brae continuous against OpenFOAM continuous, steps 1-6
#   A  adjustTimeStep yes (maxCo 0.2): brae against OpenFOAM, each write paired by its index; their deltaT the same
#   R  brae restarted from its own third step against OpenFOAM continuous, steps 4-6
#   O  brae from OpenFOAM's third step against OpenFOAM continuous, steps 4-6
#   B  OpenFOAM from brae's third step against OpenFOAM continuous, steps 4-6
# CONTROLS, each a run that completes and must go red on the check it guards (more than 100 times its bound):
#   BRAE_CONTROL_DDTCORR_OLDOLD_BOUNDARY_REDERIVED=1  C: the old-old level's patch values re-blended, the old level's stored
#   BRAE_CONTROL_DDTCORR_OLD_BOUNDARY_REDERIVED=1     C: both re-blended
#   BRAE_CONTROL_RESTART_OLD2_BOUNDARY_COPY=1         O: at the first restarted step the old-old patch values a copy of the
#                                                     old ones, not U_0's as read
# BRAE_BW_BOUND=report prints every arm's figure and judges none (how the bounds below were measured).
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_BW_BOUND:-report}
PREMISE=1e-14
FIELDS="U p phi"
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
ST="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}/incompressible/pimpleFoam/laminar/movingCone"
[ -d "$ST/system" ] || { echo "SKIP: no movingCone tutorial at $ST"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_BW_KEEP:-$(mktemp -d)}
[ -n "${BRAE_BW_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
le() { python3 -c "import sys; sys.exit(0 if float('$1') <= float('$2') else 1)"; }
gt() { python3 -c "import sys; sys.exit(0 if float('$1') > float('$2') else 1)"; }
ofrun() { ( cd "$1" && pimpleFoam > "log.$2" 2>&1 ) || { echo "FAIL: OpenFOAM in $1 ($2)"; tail -5 "$1/log.$2"; exit 1; }; }
brrun()
{
    local d=$1 tag=$2
    shift 2
    ( cd "$d" && env "$@" timeout 1200 "$BIN" -case . > "log.$tag" 2>&1 ) \
        || { echo "FAIL: brae in $d ($tag)"; grep -v NOTICE "$d/log.$tag" | tail -5; exit 1; }
}
tlist() { (cd "$1" && ls -d [0-9]* 2> /dev/null | grep -vx 0 | sort -g | awk -v a="$2" -v b="$3" '$1 + 0 > a + 0 && $1 + 0 < b + 0' \
          | paste -sd,); }
worst() { python3 "$CMP" "$@" | awk '/^MAX/{print $2, $3, $4, $5}'; }
judge()   # <label> <bound> <reference case> <case> <times>
{
    local w
    w=$(worst "$3" "$4" "$5" $FIELDS)
    [ -n "$w" ] || { say "$1: nothing compared" FAIL; return; }
    if [ "$BOUND" = report ]; then say "$1 (worst $w)" INFO; return; fi
    le "${w%% *}" "$2" && say "$1 within $2 (worst $w)" PASS || say "$1 within $2 (worst $w)" FAIL
}
red()   # <label> <bound> <reference case> <case> <times>: a control must move its arm past 100 x the bound
{
    local w
    w=$(worst "$3" "$4" "$5" $FIELDS)
    if [ "$BOUND" = report ]; then say "$1 (worst $w)" INFO; return; fi
    gt "${w%% *}" "$(python3 -c "print(100*float('$2'))")" && say "$1 red: worst $w, above 100 x $2" PASS \
        || say "$1 red: worst ${w:-none}, not above 100 x $2" FAIL
}
startFrom()   # <source case> <time> <dest>
{
    rm -rf "$3"
    mkdir -p "$3"
    cp -r "$W/base/constant" "$W/base/system" "$1/$2" "$3/"
    sed -i -E 's/^(startFrom[[:space:]]+)[^;]*;/\1latestTime;/' "$3/system/controlDict"
}

# ---- staging -----------------------------------------------------------------------------------------------------------
mkdir -p "$W/base"
cp -r "$ST/0" "$ST/constant" "$ST/system" "$W/base/"
python3 - "$W/base" <<'EOF' || { echo "FAIL: staging"; exit 1; }
import re, sys
d = sys.argv[1]

def sub(path, pat, rep):
    s = open(path).read()
    s2, n = re.subn(pat, rep, s, flags=re.M)
    assert n == 1, (path, pat)
    open(path, 'w').write(s2)

p = d + '/system/controlDict'
c = open(p).read()
i = c.find('\nfunctions')
if i >= 0:
    j = c.index('{', i)
    depth = 0
    k = j
    while True:
        depth += {'{': 1, '}': -1}.get(c[k], 0)
        k += 1
        if depth == 0:
            break
    c = c[:i] + '\n' + c[k:]
for key, v in (('deltaT', '5e-06'), ('endTime', '3e-05'), ('writeControl', 'timeStep'), ('writeInterval', '1'),
               ('writeFormat', 'ascii'), ('writePrecision', '17'), ('timePrecision', '18')):
    c, n = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', c)
    assert n == 1, key
open(p, 'w').write(c)
sub(d + '/system/fvSchemes', r'(laplacianSchemes\s*\{\s*default\s+)Gauss linear corrected;', r'\1Gauss linear uncorrected;')
sub(d + '/system/fvSchemes', r'(snGradSchemes\s*\{\s*default\s+)corrected;', r'\1uncorrected;')
sub(d + '/system/fvSchemes', r'(ddtSchemes\s*\{\s*default\s+)\w+;', r'\g<1>backward;')
p = d + '/system/fvSolution'
s = open(p).read()
s = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', s)
s = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', s)
open(p, 'w').write(s)
open(d + '/constant/dynamicMeshDict', 'w').write(
    'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      dynamicMeshDict;\n}\n\n'
    'dynamicFvMesh   staticFvMesh;\n')
sub(d + '/0/U', r'type\s+movingWallVelocity;\s*value\s+\$internalField;',
    'type            fixedValue;\n        value           uniform (1 0 0);')
EOF
( cd "$W/base" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }
grep -q -E '^[[:space:]]*type[[:space:]]+wedge;' "$W/base/constant/polyMesh/boundary" || { echo "FAIL: the mesh has no wedge patch"; exit 1; }

# ---- OpenFOAM: continuous, its own restart from the third step, adjustable deltaT ----------------------------------------
cp -r "$W/base" "$W/of"
ofrun "$W/of" cont
T=$(tlist "$W/of" 0 1)
T3=$(echo "$T" | cut -d, -f3)
L=$(echo "$T" | cut -d, -f4-)
[ "$(echo "$T" | tr ',' '\n' | wc -l)" = 6 ] || { echo "FAIL: OpenFOAM wrote $T, not six steps"; exit 1; }
startFrom "$W/of" "$T3" "$W/of_r"
ofrun "$W/of_r" rest
w=$(worst "$W/of" "$W/of_r" "$L" $FIELDS)
le "${w%% *}" "$PREMISE" && [ -f "$W/of/$T3/U_0" ] && say "P: OpenFOAM's restart from $T3 equals its run (worst $w); it writes U_0 there" PASS \
    || say "P: OpenFOAM's restart from $T3 (worst $w; U_0 written: $([ -f "$W/of/$T3/U_0" ] && echo yes || echo no))" FAIL
cp -r "$W/base" "$W/of_a"
for kv in "adjustTimeStep yes" "maxCo 0.2" "maxDeltaT 1" "endTime 5e-05"; do
    k=${kv%% *}; v=${kv#* }
    if grep -q -E "^$k[[:space:]]" "$W/of_a/system/controlDict"
    then sed -i -E "s/^$k[[:space:]][^;]*;/$k $v;/" "$W/of_a/system/controlDict"
    else printf '%-16s%s;\n' "$k" "$v" >> "$W/of_a/system/controlDict"
    fi
done
ofrun "$W/of_a" cont

# ---- brae ---------------------------------------------------------------------------------------------------------------
cp -r "$W/base" "$W/b"
brrun "$W/b" cont
judge "C: brae continuous against OpenFOAM, steps 1-6" "${BRAE_BW_BOUND_C:-1}" "$W/of" "$W/b" "$T"
startFrom "$W/b" "$T3" "$W/b_r"
brrun "$W/b_r" rest
judge "R: brae from its own step 3 against OpenFOAM continuous, steps 4-6" "${BRAE_BW_BOUND_R:-1}" "$W/of" "$W/b_r" "$L"
startFrom "$W/of" "$T3" "$W/b_o"
brrun "$W/b_o" rest
judge "O: brae from OpenFOAM's step 3 against OpenFOAM continuous, steps 4-6" "${BRAE_BW_BOUND_R:-1}" "$W/of" "$W/b_o" "$L"
startFrom "$W/b" "$T3" "$W/of_b"
ofrun "$W/of_b" rest
judge "B: OpenFOAM from brae's step 3 against OpenFOAM continuous, steps 4-6" "${BRAE_BW_BOUND_R:-1}" "$W/of" "$W/of_b" "$L"
# A: adjustable deltaT, each write paired with OpenFOAM's by its index (a deltaT one ulp apart would name it otherwise)
cp -r "$W/base" "$W/b_a"
cp "$W/of_a/system/controlDict" "$W/b_a/system/controlDict"
brrun "$W/b_a" cont
TA=$(tlist "$W/of_a" 0 1)
TB=$(tlist "$W/b_a" 0 1)
dts=$(python3 -c "
a = [float(x) for x in '$TA'.split(',')]; b = [float(x) for x in '$TB'.split(',')]
print(len(a), len(b), '%.3e' % max(abs(x - y)/x for x, y in zip(a, b)) if len(a) == len(b) and a else 'inf')")
mkdir -p "$W/b_ap"
cp -r "$W/b_a/constant" "$W/b_ap/"
paste -d' ' <(echo "$TA" | tr ',' '\n') <(echo "$TB" | tr ',' '\n') | while read -r ta tb; do cp -r "$W/b_a/$tb" "$W/b_ap/$ta"; done
read -r na nb dtr <<< "$dts"
[ "$na" = "$nb" ] && [ "$na" -ge 4 ] && le "$dtr" 1e-12 && say "A: the same $na writes as OpenFOAM's under adjustTimeStep, times within $dtr" PASS \
    || say "A: writes OpenFOAM $na, brae $nb, times within $dtr" FAIL
judge "A: adjustTimeStep, brae against OpenFOAM at every write (deltaT varies)" "${BRAE_BW_BOUND_C:-1}" "$W/of_a" "$W/b_ap" "$TA"

# ---- controls ---------------------------------------------------------------------------------------------------------------
cp -r "$W/base" "$W/c_oo"
brrun "$W/c_oo" cont BRAE_CONTROL_DDTCORR_OLDOLD_BOUNDARY_REDERIVED=1
red "control OLDOLD_BOUNDARY_REDERIVED on C" "${BRAE_BW_BOUND_C:-1}" "$W/of" "$W/c_oo" "$T"
cp -r "$W/base" "$W/c_o"
brrun "$W/c_o" cont BRAE_CONTROL_DDTCORR_OLD_BOUNDARY_REDERIVED=1
red "control OLD_BOUNDARY_REDERIVED on C" "${BRAE_BW_BOUND_C:-1}" "$W/of" "$W/c_o" "$T"
startFrom "$W/of" "$T3" "$W/c_rc"
brrun "$W/c_rc" rest BRAE_CONTROL_RESTART_OLD2_BOUNDARY_COPY=1
red "control RESTART_OLD2_BOUNDARY_COPY on O" "${BRAE_BW_BOUND_R:-1}" "$W/of" "$W/c_rc" "$L"

echo "pimple_backward_wedge_vs_openfoam: $([ $fail = 0 ] && echo PASS || echo FAIL) (work in $W)"
exit $fail
