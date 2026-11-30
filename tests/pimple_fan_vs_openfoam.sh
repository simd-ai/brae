#!/usr/bin/env bash
# pimpleFoam's `fan` on p (fanFvPatchField<scalar>, a jump cyclic) on incompressible/pimpleFoam/RAS/TJunctionFan, step by
# step against OpenFOAM v2412.
#
# WHAT IT HOLDS. OpenFOAM computes the fan's jump in p's updateCoeffs, inside the constructor of every pressure
# corrector's fvm::laplacian(rAtU, p) (fvMatrix.C:396, fanFvPatchField.C:182-193): on the owner side only, from `phi` as it
# stands there -- the previous corrector's flux -- through the jump curve (fanFvPatchFields.C:45-161): per face from its
# own normal velocity (mode velocity), from the area-averaged one (uniformVelocity) or from the patch's flow rate
# (volumeFlowRate), outflow only (max(phi, 0)). Every p crossing of the pair then reads the cell across LESS the jump
# (jumpCyclicFvPatchField.C:95-129, and its updateInterfaceMatrix on the solution field only): the pressure system, the
# corrector's flux, grad(p). The momentum predictor's grad(p) and a SIMPLEC corrector's snGrad(p) come before that
# constructor and read the previous jump. The fan's dictionary constructor never reads the file's `jump`
# (needValue = false down to fixedJump, fixedJumpFvPatchField.C:84-101), so every run, a restart too, starts from zero.
# brae refused `fan` by name.
#   The same case found a defect of every cyclic pair on pimpleFoam's device path: fvc::ddtCorr's coefficient is the
# internal faces' own on a cyclic (fvcDdtPhiCoeff zeroes it on a fixesValue U and on a cyclicAMI only, ddtScheme.C:175-184),
# and brae applied the correction across an AMI only. With p a plain cyclic, U was 5.4e-02 from OpenFOAM's at step 2, and
# within 2.1e-10 with `ddtCorr no` in both codes (Arrhenius 5893993); the fan arms were off by as much.
#
# THE CASE. The tutorial meshed as its Allrun does (blockMesh, topoSet, createBaffles -overwrite), then a fixed deltaT
# 0.001 to 0.003, every step written at writePrecision 17, every linear solve tight (tolerance 1e-12, relTol 0, maxIter
# 5000), laminar, and div(phi,U) Gauss linear: as tests/pimple_tjunction_boundary_vs_openfoam.sh's F1, whose fanPressure
# inlet this case shares, under limitedLinearV the case amplifies a solver's stopping point to 1e-05 (OpenFOAM against
# itself, PCG for GAMG on p). brae's pressure solve is its AMG-PCG, OpenFOAM's GAMG.
#   J1  the tutorial's fan: jumpTable polynomial 1((100 0)), mode velocity -- 100 Pa on every face
#   J2  mode velocity, jumpTable polynomial 2((100 0) (-5 1)): each face's jump from its own flux
#   J3  mode volumeFlowRate, jumpTable table ((0 100) (0.001 60)): one jump from the patch's flow rate (a `table` curve)
#   J4  mode uniformVelocity, jumpTable polynomial 2((100 0) (-1 2)): one jump from the area-averaged velocity
#   J5  J2 with `consistent yes`: the SIMPLEC terms read the previous corrector's jump
#   RS  both codes restarted from OpenFOAM's J2 write at 0.001, whose `jump` is not zero: the fan starts from zero again
#   RW  OpenFOAM restarted from BRAE's J2 write at 0.001, against OpenFOAM restarted from its own (RS): brae's fan entries
#       (`jump`, `value`, `jumpTable`, `mode`) are what OpenFOAM reads back
#   C0  J1 with p a plain cyclic on the pair: ddtCorr across a cyclic, no fan
#   C0b C0 under `backward`: brae refuses ddtCorr across a cyclic by name (the pair's second old flux is not carried)
#
# CHECKS, each entry of p and U (the internal field, every patch's value, the fan owner's `jump`) at 0.001, 0.002, 0.003 on
# its own scale (tests/pimple_entry_compare.py): rel <= BOUND. Premises:
#   J1  OpenFOAM's master `jump` is 0 in 0/p and the curve's 100 at 0.001
#   J3, J4  (each must exceed the bound) brae staged with mode velocity against OpenFOAM's mode: the arm can tell the modes apart
#   RS  OpenFOAM restarted at 0.001 against its own run through, at 0.002: a restart is not the run through
# Controls, each must make its entry exceed the bound:
#   BRAE_CONTROL_FAN_JUMP_IGNORED=1        J1, p internal at 0.001 (no jump: the plain cyclic)
#   BRAE_CONTROL_FAN_JUMP_FROM_PHIHBYA=1   J2, the master's jump at 0.001 (from phiHbyA, not the previous corrector's phi)
#   BRAE_CONTROL_FAN_JUMP_AT_TOP=1         J5, U internal at 0.001 (the SIMPLEC terms read the new jump)
#   BRAE_CONTROL_FAN_FILE_JUMP=1           RS, U internal at 0.002 (the restart from the file's jump)
#   BRAE_CONTROL_CYCLIC_DDTCORR_OMITTED=1  C0, U internal at 0.002 (no ddtCorr across the cyclic)
# MEASURED (Arrhenius, one GH200, OpenFOAM v2412 serial, 2026-11-29, job 5894033): worst entry over steps 1-3 J1 3.8e-10,
# J2 9.0e-11, J3 8.1e-11, J4 1.5e-10, J5 8.4e-11, C0 2.1e-10, RS 7.0e-11, RW 7.2e-11 (the master's p value, |p| ~ 1, at step 1
# in every fan arm; the jump itself within 2.9e-12), so BOUND 1e-8 is 26x above. Premises: J3 3.5e-01, J4 4.9e-03, RS 7.9e-02.
# Controls: FAN_JUMP_IGNORED 6.5e-01, FAN_JUMP_FROM_PHIHBYA 7.1e-02, FAN_JUMP_AT_TOP 6.5e-04, FAN_FILE_JUMP 7.3e-02,
# CYCLIC_DDTCORR_OMITTED 5.4e-02. develop 7707e2e4 refuses every fan arm by name, is 8.3e-02 off on C0 and runs C0b. 25 s.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_FAN_BOUND:-1e-8}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TUT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}/incompressible/pimpleFoam/RAS/TJunctionFan"
[ -d "$TUT/system" ] || { echo "SKIP: no pimpleFoam/RAS/TJunctionFan tutorial at $TUT"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_FAN_KEEP:-$(mktemp -d)}
[ -n "${BRAE_FAN_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-96s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
CB=$BOUND
[ "$CB" = report ] && CB=1e-8
over() { python3 -c "import sys; sys.exit(0 if '$1' and float('$1') > float('$CB') else 1)"; }

setkey()
{
    sed -i -E "s/^$2[[:space:]][^;]*;/$2 $3;/" "$1/system/controlDict"
    grep -q -E "^$2 $3;" "$1/system/controlDict" || { echo "FAIL: could not set $2 $3"; exit 1; }
}
tight()
{
    python3 - "$1/system/fvSolution" <<'EOF'
import re, sys
p = sys.argv[1]
s = open(p).read()
i = s.index('solvers')
j = s.index('PIMPLE')
blk = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', s[i:j])
blk = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', blk)
blk = re.sub(r'(\bsolver\s+[^;]+;)', r'\g<1>\n        maxIter         5000;', blk)
open(p, 'w').write(s[:i] + blk + s[j:])
EOF
}
# fan <case> <jumpTable entry> <mode>: the owner's fan entry restaged (createBaffles wrote both sides into 0/p)
fan()
{
    python3 - "$1/0/p" "$2" "$3" <<'EOF'
import re, sys
p, table, mode = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(p).read()
i = s.index('\n    cyclicFaces_master')
j = s.index('\n    }', i)
blk = s[i:j]
blk2, n = re.subn(r'\n(\s*)jumpTable\s[^;]*;', lambda m: '\n' + m.group(1) + 'jumpTable       ' + table + ';', blk)
assert n == 1, n
blk2 = re.sub(r'\n\s*mode\s[^;]*;', '', blk2)
blk2 += '\n        mode            ' + mode + ';'
s = s[:i] + blk2 + s[j:]
k = s.index('\n    cyclicFaces_slave')
l = s.index('\n    }', k)
sl = re.sub(r'\n\s*mode\s[^;]*;', '', s[k:l]) + '\n        mode            ' + mode + ';'
s = s[:k] + sl + s[l:]
open(p, 'w').write(s)
EOF
}

mkdir -p "$W/base"
cp -r "$TUT/0.orig" "$W/base/0"
cp -r "$TUT/constant" "$TUT/system" "$W/base/"
for k in "adjustTimeStep +yes" "deltaT +0.001;"; do
    grep -qE "^$k" "$W/base/system/controlDict" || { echo "FAIL: the tutorial no longer has \`$k\` -- the gate's premise moved"; exit 1; }
done
grep -q 'type            fan;' "$W/base/system/createBafflesDict" \
    && grep -q 'jumpTable       polynomial 1((100 0));' "$W/base/system/createBafflesDict" \
    || { echo "FAIL: the tutorial's fan moved -- the gate's premise moved"; exit 1; }
for t in blockMesh topoSet "createBaffles -overwrite"; do
    ( cd "$W/base" && $t > "log.${t%% *}" 2>&1 ) || { echo "FAIL: $t"; tail -5 "$W/base/log.${t%% *}"; exit 1; }
done
grep -q 'type            fan;' "$W/base/0/p" || { echo "FAIL: createBaffles wrote no fan into 0/p"; exit 1; }
setkey "$W/base" adjustTimeStep no
setkey "$W/base" endTime 0.003
setkey "$W/base" writeControl timeStep
setkey "$W/base" writeInterval 1
setkey "$W/base" writePrecision 17
tight "$W/base"
sed -i -E 's/^simulationType[[:space:]]+RAS;/simulationType laminar;/' "$W/base/constant/turbulenceProperties"
grep -q '^simulationType laminar;' "$W/base/constant/turbulenceProperties" || { echo "FAIL: the case is not laminar"; exit 1; }
python3 - "$W/base/system/fvSchemes" <<'EOF'
import re, sys
p = sys.argv[1]
f = open(p).read()
f2, n = re.subn(r'(\n\s*div\(phi,U\)\s+)[^;]+;', r'\1Gauss linear;', f)
assert n == 1
open(p, 'w').write(f2)
EOF
stage() { mkdir -p "$1"; cp -r "$W/base/0" "$W/base/constant" "$W/base/system" "$1/"; }
stage "$W/J1"
stage "$W/J2"
fan "$W/J2" "polynomial 2((100 0) (-5 1))" velocity
stage "$W/J3"
fan "$W/J3" "table ((0 100) (0.001 60))" volumeFlowRate
stage "$W/J4"
fan "$W/J4" "polynomial 2((100 0) (-1 2))" uniformVelocity
stage "$W/J5"
fan "$W/J5" "polynomial 2((100 0) (-5 1))" velocity
python3 - "$W/J5/system/fvSolution" <<'EOF'
import sys
p = sys.argv[1]
s = open(p).read()
i = s.index('PIMPLE')
j = s.index('{', i)
s = s[:j + 1] + '\n    consistent      yes;' + s[j + 1:]
open(p, 'w').write(s)
EOF
stage "$W/C0"
python3 - "$W/C0/0/p" <<'EOF'
import sys
p = sys.argv[1]
s = open(p).read()
for name in ('cyclicFaces_master', 'cyclicFaces_slave'):
    i = s.index('\n    ' + name)
    j = s.index('\n    }', i)
    s = s[:i] + '\n    ' + name + '\n    {\n        type            cyclic;' + s[j:]
open(p, 'w').write(s)
EOF
grep -q 'type            fan;' "$W/C0/0/p" && { echo "FAIL: C0 still holds a fan"; exit 1; }
stage "$W/C0b"
cp "$W/C0/0/p" "$W/C0b/0/p"
python3 - "$W/C0b/system/fvSchemes" <<'EOF'
import re, sys
p = sys.argv[1]
f = open(p).read()
i = f.index('ddtSchemes')
j = f.index('}', i)
blk, n = re.subn(r'(\bdefault\s+)Euler;', r'\1backward;', f[i:j])
assert n == 1
open(p, 'w').write(f[:i] + blk + f[j:])
EOF
ofrun() { ( cd "$1" && nice -n 10 pimpleFoam > log 2>&1 ); }
brrun() { local d=$1; shift; ( cd "$d" && env "$@" "$BIN" -case . > log 2>&1 ); }
judge()   # <label> <reference> <other> <times>
{
    python3 "$CMP" "$2" "$3" "$4" p U > "$W/$1.cmp"
    sed 's/^/      /' "$W/$1.cmp"
    local m
    m=$(awk '/^MAX/{print $2}' "$W/$1.cmp")
    if [ "$BOUND" = report ]; then
        say "$1: worst entry of p,U at $4, rel $m (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$m') <= float('$BOUND') else 1)" \
            && say "$1: every entry of p,U at $4 within $BOUND (worst $m)" PASS \
            || say "$1: every entry of p,U at $4 within $BOUND (worst $m)" FAIL
    fi
}
entry() { python3 "$CMP" "$1" "$2" "$3" "$4" | awk -v e="$5" '$3 == e {print $10}'; }
TIMES=0.001,0.002,0.003

for a in J1 J2 J3 J4 J5 C0; do
    cp -r "$W/$a" "$W/$a-of"
    cp -r "$W/$a" "$W/$a-br"
    ofrun "$W/$a-of" || { echo "FAIL: OpenFOAM $a"; tail -5 "$W/$a-of/log"; exit 1; }
    brrun "$W/$a-br" || { say "$a: brae runs" FAIL; tail -5 "$W/$a-br/log" | sed 's/^/      /'; continue; }
    judge "$a" "$W/$a-of" "$W/$a-br" "$TIMES"
done

# Premise J1: OpenFOAM's fan computed its jump -- 0/p's master `jump` is 0, OpenFOAM's 0.001 holds the curve's 100
if grep -q 'jump            uniform 0;' "$W/J1/0/p" && grep -q 'jump            uniform 100;' "$W/J1-of/0.001/p"; then
    say "premise J1: OpenFOAM's master jump goes from 0/p's 0 to the curve's 100 by 0.001" PASS
else
    say "premise J1: OpenFOAM's master jump goes from 0/p's 0 to the curve's 100 by 0.001" FAIL
fi

# Premises J3, J4: brae staged with mode velocity is off OpenFOAM's own mode
for a in J3 J4; do
    rm -rf "$W/$a-vel"
    cp -r "$W/$a" "$W/$a-vel"
    sed -i -E 's/^(\s*mode\s+)[a-zA-Z]+;/\1velocity;/' "$W/$a-vel/0/p"
    brrun "$W/$a-vel" || { say "premise $a: brae under mode velocity runs" FAIL; continue; }
    r=$(entry "$W/$a-of" "$W/$a-vel" 0.001 p cyclicFaces_master.jump)
    over "$r" && say "premise $a: mode velocity's jump is off OpenFOAM's at 0.001 (rel $r)" PASS \
              || say "premise $a: mode velocity's jump is off OpenFOAM's at 0.001 (rel ${r:-none})" FAIL
done

# C0b: backward across a cyclic is refused by name, before anything is written
rm -rf "$W/C0b-br"
cp -r "$W/C0b" "$W/C0b-br"
if brrun "$W/C0b-br"; then
    say "C0b: brae refuses ddtCorr under backward across a cyclic" FAIL
elif grep -q "PIMPLE/ddtCorr under \`backward\` across a cyclic pair" "$W/C0b-br/log" && [ ! -d "$W/C0b-br/0.001" ]; then
    say "C0b: brae refuses ddtCorr under backward across a cyclic, writing nothing" PASS
else
    say "C0b: brae refuses ddtCorr under backward across a cyclic, writing nothing" FAIL
    grep -v NOTICE "$W/C0b-br/log" | tail -3 | sed 's/^/      /'
fi

# RS: both codes from OpenFOAM's J2 write at 0.001
restaged()   # <dir> <source case>: the source's 0.001 alone, started from it
{
    rm -rf "$1"
    mkdir -p "$1"
    cp -r "$2/constant" "$2/system" "$2/0.001" "$1/"
    setkey "$1" startFrom latestTime
}
restaged "$W/RS-of" "$W/J2-of"
restaged "$W/RS-br" "$W/J2-of"
grep -q 'jump            uniform 0;' "$W/RS-of/0.001/p" && { echo "FAIL: OpenFOAM's 0.001 holds a zero jump -- RS cannot witness"; exit 1; }
ofrun "$W/RS-of" || { echo "FAIL: OpenFOAM RS"; tail -5 "$W/RS-of/log"; exit 1; }
if brrun "$W/RS-br"; then
    judge RS "$W/RS-of" "$W/RS-br" 0.002,0.003
else
    say "RS: brae restarts from OpenFOAM's write" FAIL
    tail -5 "$W/RS-br/log" | sed 's/^/      /'
fi
r=$(entry "$W/J2-of" "$W/RS-of" 0.002 U internal)
over "$r" && say "premise RS: OpenFOAM's restart is off its run through at 0.002 (U internal, rel $r)" PASS \
          || say "premise RS: OpenFOAM's restart is off its run through at 0.002 (U internal, rel ${r:-none})" FAIL

# RW: OpenFOAM from brae's J2 write at 0.001, against OpenFOAM from its own
if [ -d "$W/J2-br/0.001" ]; then
    restaged "$W/RW-of" "$W/J2-br"
    if ofrun "$W/RW-of"; then
        judge RW "$W/RS-of" "$W/RW-of" 0.002,0.003
    else
        say "RW: OpenFOAM restarts from brae's write" FAIL
        grep -m3 -i -A3 'fatal' "$W/RW-of/log" | sed 's/^/      /'
    fi
else
    say "RW: brae wrote J2's 0.001" FAIL
fi

control()   # <name> <arm> <time> <field> <entry> [<source of the arm's case>]
{
    local name=$1 arm=$2 t=$3 f=$4 e=$5 src=${6:-$W/$2}
    rm -rf "$W/$arm-$name"
    cp -r "$src" "$W/$arm-$name"
    brrun "$W/$arm-$name" "BRAE_CONTROL_$name=1" || { say "control $name: brae ran" FAIL; return; }
    local r
    r=$(entry "$W/$arm-of" "$W/$arm-$name" "$t" "$f" "$e")
    over "$r" && say "control $name: $arm $f $e at $t goes red (rel $r)" PASS \
              || say "control $name: $arm $f $e at $t goes red (rel ${r:-none})" FAIL
}
control FAN_JUMP_IGNORED J1 0.001 p internal
control FAN_JUMP_FROM_PHIHBYA J2 0.001 p cyclicFaces_master.jump
control FAN_JUMP_AT_TOP J5 0.001 U internal
restaged "$W/RS-src" "$W/J2-of"
control FAN_FILE_JUMP RS 0.002 U internal "$W/RS-src"
control CYCLIC_DDTCORR_OMITTED C0 0.002 U internal

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
