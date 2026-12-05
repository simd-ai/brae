#!/usr/bin/env bash
# pimpleFoam's phi_0 on a moving mesh, against OpenFOAM v2412: when it is written, and what it holds.
#
# WHAT IT HOLDS. pimpleFoam never asks phi.oldTime() on a dynamic mesh: fvc::ddtCorr(U, phi, Uf) takes the Uf form there
# (fvcDdt.C:217-228), under every scheme, so OpenFOAM's writes hold no phi_0. When the start holds one, phi's constructor reads
# it AUTO_WRITE with an old level of its own (createPhi.H READ_IF_PRESENT; GeometricField.C:120, 130-166), storeOldTime keeps it
# written (GeometricField.C:923-940), and storeOldTimes fills it at phi's first change of each step, `phi = mesh.Sf() & Uf()`
# after mesh.update() (pimpleFoam.C:150-160): every later write holds phi_0, the flux the previous step left, under every
# scheme. Nothing reads it, so it moves no field. brae wrote phi_0 on a moving mesh under backward with ddtCorr (the static
# mesh's rule), from Sf & Uf_0, and under Euler not at all.
#
# THE CASE. incompressible/pimpleFoam/laminar/movingCone as shipped (velocityComponentLaplacian), laplacian and snGrad
# uncorrected, every solve tight (tolerance 1e-12, relTol 0), deltaT 5e-6 to 3e-5, written every step at writePrecision 17,
# under Euler (E), backward (B) and CrankNicolson 0.9 (C); Bi is B with updateControl timeStep, updateInterval 2 (steps
# without a move, on which pimpleFoam still runs its changing-mesh block). THE SEED of a scheme: OpenFOAM's step-2 write of
# it with phi_0 added, OpenFOAM's own step-1 phi: what OpenFOAM's write holds when its start held phi_0 (premise P1).
#
# ARMS, per scheme:
#   P0  premise: OpenFOAM's run from 0 writes no phi_0
#   P1  premise: OpenFOAM from the seed writes phi_0 at every later write, its own phi of the write before, exactly
#   P2  premise: OpenFOAM from the seed against OpenFOAM from the same write without phi_0: every field identical
#   S   brae from 0: phi_0 where OpenFOAM's run from 0 has it (nowhere), every write
#   B   OpenFOAM from brae's step-2 write: phi_0 where OpenFOAM from its own has it (nowhere)
#   R   brae from the seed: phi_0 where OpenFOAM from the seed has it (every write); its values and U p phi Uf within BOUND
# Bi: P1 and R. Other differences between two file sets are printed, not judged.
# CONTROLS, each a run that completes and must go red:
#   BRAE_CONTROL_MOVING_PHI0_STATIC_RULE=1   S under backward: phi_0 written as before (the static mesh's rule)
#   BRAE_CONTROL_MOVING_PHI0_UNCARRIED=1     S under Euler: phi_0 kept and written although the start has none
#   BRAE_CONTROL_MOVING_PHI0_FACE_FLUX=1     R under backward: phi_0 from Sf & Uf_0, past 10 x BOUND
# BRAE_P0_BOUND=report prints every figure and judges none (how the bound is measured).
# MEASURED (Arrhenius 6209101, GH200), arm R, the worst entry: phi_0 E 2.9e-13, B 4.1e-13, C 1.9e-12, Bi 3.4e-10 (Bi's phi_0
# is its previous phi, which sits there); U p phi Uf E 8.4e-11, B 1.4e-10, C 6.8e-10, Bi 3.4e-10. BOUND 7e-9, ten times the
# worst. The control FACE_FLUX 3.8e-1. Before (develop 9ad656fc): R E wrote no phi_0, R B/C/Bi phi_0 3.8e-1/3.9e-1/4.4e-1, S B
# and B B wrote phi_0 where OpenFOAM writes none.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_P0_BOUND:-7e-9}
FIELDS="U p phi Uf"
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
W=${BRAE_P0_KEEP:-$(mktemp -d)}
[ -n "${BRAE_P0_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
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
tlist() { (cd "$1" && ls -d [0-9]* 2> /dev/null | grep -vx 0 | sort -g | paste -sd,); }
nth() { echo "$1" | cut -d, -f"$2"; }
after() { echo "$1" | cut -d, -f"$(( $2 + 1 ))"-; }   # <list> <n>: the times after the n-th
# "<rel> <time> <field> <entry>", the worst entry of <fields> at <times>, a patch's on the larger of its own and its field's
# internal scale; inf when an entry is on one side only or nothing was compared
worst()   # <reference case> <case> <times> <fields>
{
    python3 "$CMP" "$1" "$2" "$3" $4 | python3 -c "
import sys
lines = [l for l in sys.stdin if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
worst = (float('inf'), '-', '-', '-') if len(rows) != len(lines) or not rows else (0.0, '-', '-', '-')
if len(rows) != len(lines):
    bad = [l for l in lines if ' rel ' not in l][0].split()
    worst = (float('inf'), bad[0], bad[1], ' '.join(bad[2:]))
for r in rows:
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[2] != 'internal':
        sc = max(sc, internal.get((r[0], r[1]), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    if rel > worst[0]:
        worst = (rel, r[0], r[1], r[2])
print('%.3e %s %s %s' % worst)"
}
judge()   # <label> <bound> <reference case> <case> <times> <fields>
{
    local w
    w=$(worst "$3" "$4" "$5" "$6")
    if [ "$2" = report ]; then say "$1 (worst $w)" INFO; return; fi
    le "${w%% *}" "$2" && say "$1 within $2 (worst $w)" PASS || say "$1 within $2 (worst $w)" FAIL
}
# whether each of <case>'s writes after its first <skip> holds phi_0: "1,0,..." in time order
flags() { local t out=""; for t in $(tlist "$1" | tr ',' ' ' | cut -d' ' -f"$(( $2 + 1 ))"-); do [ -f "$1/$t/phi_0" ] && out="$out,1" || out="$out,0"; done; echo "${out#,}"; }
# phi_0 where the reference has it, write by write (paired by their order, so a time named one ulp apart is the same write; a
# different number of writes fails); any other difference between the two file sets printed
sameat()   # <label> <reference case> <case> <skip>
{
    local a b ta tb i d
    a=$(flags "$2" "$4")
    b=$(flags "$3" "$4")
    [ -n "$a" ] && [ "$a" = "$b" ] && say "$1: phi_0 at writes [$a] in both" PASS || say "$1: phi_0 at writes [$b], OpenFOAM [$a]" FAIL
    ta=$(tlist "$2" | tr ',' ' ' | cut -d' ' -f"$(( $4 + 1 ))"-)
    tb=$(tlist "$3" | tr ',' ' ' | cut -d' ' -f"$(( $4 + 1 ))"-)
    i=0
    for t in $ta; do
        i=$((i + 1))
        u=$(echo "$tb" | cut -d' ' -f$i)
        [ -n "$u" ] || continue
        d=$(diff <(ls "$2/$t" | grep -vx phi_0) <(ls "$3/$u" | grep -vx phi_0) | grep '^[<>]' | paste -sd' ')
        [ -n "$d" ] && say "   $1, write $i, other files ('<' OpenFOAM only, '>' the other only): $d" INFO
    done
    return 0
}
# a control red through the file set
setred()   # <label> <reference case> <case> <skip>
{
    local a b
    a=$(flags "$2" "$4")
    b=$(flags "$3" "$4")
    [ "$a" != "$b" ] && say "$1 red: phi_0 at writes [$b], OpenFOAM [$a]" PASS || say "$1 red: phi_0 at writes [$a] in both" FAIL
}
startFrom()   # <source case> <time> <dest>
{
    rm -rf "$3"
    mkdir -p "$3"
    cp -r "$1/constant" "$1/system" "$1/$2" "$3/"
    sed -i -E 's/^(startFrom[[:space:]]+)[^;]*;/\1latestTime;/' "$3/system/controlDict"
}
seed()   # <OpenFOAM run from 0> <dest>: its step-2 write, with phi_0 = its step-1 phi
{
    local t1 t2
    t1=$(nth "$(tlist "$1")" 1)
    t2=$(nth "$(tlist "$1")" 2)
    startFrom "$1" "$t2" "$2"
    [ ! -f "$2/$t2/phi_0" ] || { echo "FAIL: OpenFOAM's own write $t2 already holds phi_0"; exit 1; }
    sed -E -e 's/^([[:space:]]*object[[:space:]]+)phi;/\1phi_0;/' -e "s/^([[:space:]]*location[[:space:]]+).*;/\\1\"$t2\";/" \
        "$1/$t1/phi" > "$2/$t2/phi_0"
    grep -q -E '^[[:space:]]*object[[:space:]]+phi_0;' "$2/$t2/phi_0" || { echo "FAIL: the seed's phi_0 header"; exit 1; }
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
p = d + '/system/fvSolution'
s = open(p).read()
s = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', s)
s = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', s)
open(p, 'w').write(s)
EOF
( cd "$W/base" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }
grep -q -E 'velocityComponentLaplacian' "$W/base/constant/dynamicMeshDict" || { echo "FAIL: the case does not move"; exit 1; }
for x in E B C Bi; do
    rm -rf "$W/base_$x"
    cp -r "$W/base" "$W/base_$x"
    case $x in
        E) s=Euler ;;
        B|Bi) s=backward ;;
        C) s="CrankNicolson 0.9" ;;
    esac
    sed -i -E "s/^([[:space:]]*default[[:space:]]+)Euler;/\\1$s;/" "$W/base_$x/system/fvSchemes"
    grep -q -E "^[[:space:]]*default[[:space:]]+$s;" "$W/base_$x/system/fvSchemes" || { echo "FAIL: $s not set"; exit 1; }
done
printf '\nupdateControl   timeStep;\nupdateInterval  2;\n' >> "$W/base_Bi/constant/dynamicMeshDict"
echo "movingCone staged: Euler, backward, CrankNicolson 0.9, and backward with updateInterval 2 (OpenFOAM $(command -v pimpleFoam))"

# ---- the arms ----------------------------------------------------------------------------------------------------------
for x in E B C Bi; do
    echo "-- $x: $(grep -E '^[[:space:]]*default' "$W/base_$x/system/fvSchemes" | sed -n 1p | tr -s ' ')"
    cp -r "$W/base_$x" "$W/of_$x"
    ofrun "$W/of_$x" of
    TL=$(tlist "$W/of_$x")
    T2=$(nth "$TL" 2)
    LATER=$(after "$TL" 2)
    [ "$(flags "$W/of_$x" 0 | tr -d '0,')" = "" ] && say "P0 $x: OpenFOAM's run from 0 writes no phi_0 ($(flags "$W/of_$x" 0))" PASS \
        || say "P0 $x: OpenFOAM's run from 0 writes phi_0 ($(flags "$W/of_$x" 0))" FAIL
    seed "$W/of_$x" "$W/s_$x"
    cp -r "$W/s_$x" "$W/os_$x"
    ofrun "$W/os_$x" of
    [ "$(tlist "$W/os_$x")" = "$T2,$LATER" ] || { echo "FAIL: OpenFOAM from the seed wrote $(tlist "$W/os_$x")"; exit 1; }
    p1=$(python3 - "$W/os_$x" "$T2,$LATER" <<'EOF'
import re, sys
d, ts = sys.argv[1], sys.argv[2].split(',')
def rd(p):
    s = open(p).read()
    return re.sub(r'(?s)^.*?\n(?=(dimensions|internalField))', '', s).replace('phi_0', 'phi')
bad = [t for a, t in zip(ts, ts[1:]) if rd('%s/%s/phi' % (d, a)) != rd('%s/%s/phi_0' % (d, t))]
print('ok' if not bad else 'differs at ' + ' '.join(bad))
EOF
)
    [ "$p1" = ok ] && say "P1 $x: OpenFOAM from the seed writes phi_0 at every later write, its phi of the write before" PASS \
        || say "P1 $x: OpenFOAM from the seed: phi_0 against its phi of the write before $p1" FAIL
    cp -r "$W/s_$x" "$W/bs_$x"
    brrun "$W/bs_$x" brae
    grep -q 'phi_0 read from' "$W/bs_$x/log.brae" && say "R $x: brae says it read the seed's phi_0" PASS \
        || say "R $x: brae says nothing of the seed's phi_0" FAIL
    sameat "R $x" "$W/os_$x" "$W/bs_$x" 1
    judge "R $x: phi_0 against OpenFOAM's" "$BOUND" "$W/os_$x" "$W/bs_$x" "$LATER" phi_0
    judge "R $x: $FIELDS against OpenFOAM's" "$BOUND" "$W/os_$x" "$W/bs_$x" "$LATER" "$FIELDS"
    [ "$x" = Bi ] && continue
    # P2: the start's phi_0 moves none of OpenFOAM's fields
    startFrom "$W/of_$x" "$T2" "$W/or_$x"
    ofrun "$W/or_$x" of
    w=$(worst "$W/or_$x" "$W/os_$x" "$LATER" "$FIELDS")
    [ "${w%% *}" = 0.000e+00 ] && say "P2 $x: OpenFOAM from the seed and from its own write, $FIELDS identical" PASS \
        || say "P2 $x: OpenFOAM's fields move with the start's phi_0 (worst $w)" FAIL
    cp -r "$W/base_$x" "$W/b_$x"
    brrun "$W/b_$x" brae
    sameat "S $x" "$W/of_$x" "$W/b_$x" 0
    TB2=$(nth "$(tlist "$W/b_$x")" 2)
    startFrom "$W/b_$x" "$TB2" "$W/ob_$x"
    ofrun "$W/ob_$x" of
    sameat "B $x" "$W/or_$x" "$W/ob_$x" 1
done

# ---- controls ----------------------------------------------------------------------------------------------------------
TL=$(tlist "$W/of_B")
cp -r "$W/base_B" "$W/c_static"
brrun "$W/c_static" brae BRAE_CONTROL_MOVING_PHI0_STATIC_RULE=1
setred "control BRAE_CONTROL_MOVING_PHI0_STATIC_RULE, S B" "$W/of_B" "$W/c_static" 0
cp -r "$W/base_E" "$W/c_uncarried"
brrun "$W/c_uncarried" brae BRAE_CONTROL_MOVING_PHI0_UNCARRIED=1
setred "control BRAE_CONTROL_MOVING_PHI0_UNCARRIED, S E" "$W/of_E" "$W/c_uncarried" 0
LATER=$(after "$TL" 2)
cp -r "$W/s_B" "$W/c_face"
brrun "$W/c_face" brae BRAE_CONTROL_MOVING_PHI0_FACE_FLUX=1
w=$(worst "$W/os_B" "$W/c_face" "$LATER" phi_0)
if [ "$BOUND" = report ]; then
    say "control BRAE_CONTROL_MOVING_PHI0_FACE_FLUX, R B: phi_0 (worst $w)" INFO
else
    gt "${w%% *}" "$(python3 -c "print(10*float('$BOUND'))")" \
        && say "control BRAE_CONTROL_MOVING_PHI0_FACE_FLUX, R B red: phi_0 worst $w, above 10 x $BOUND" PASS \
        || say "control BRAE_CONTROL_MOVING_PHI0_FACE_FLUX, R B red: phi_0 worst $w, not above 10 x $BOUND" FAIL
fi
for c in c_static:STATIC_RULE c_uncarried:UNCARRIED c_face:FACE_FLUX; do
    grep -q "CONTROL BRAE_CONTROL_MOVING_PHI0_${c#*:}" "$W/${c%%:*}/log.brae" \
        && say "control BRAE_CONTROL_MOVING_PHI0_${c#*:} announced itself" PASS \
        || say "control BRAE_CONTROL_MOVING_PHI0_${c#*:} did not announce itself" FAIL
done

[ "$fail" = 0 ] && echo "pimple_moving_phi0_vs_openfoam: PASS" || echo "pimple_moving_phi0_vs_openfoam: FAIL"
exit "$fail"
