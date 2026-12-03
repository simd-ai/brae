#!/usr/bin/env bash
# simpleFoam's written cyclicAMI patches against OpenFOAM v2412: the fields' patch values and phi's face fluxes, and restarts
# from those writes in both directions, on validation/pipeCyclicAMI (realizableKE, a rotational cyclicAMI pair).
#
# WHAT IT HOLDS. cyclicAMIFvPatchField::write writes the patch's `value`, the patch evaluated on the field's cells, w*own +
# (1 - w)*T(interpolated neighbour); phi's cyclicAMI patch writes its face fluxes. brae's simpleFoam wrote each field's template
# (the start file's `value`) and phi without the AMI faces, so a restart from it, brae's or OpenFOAM's, began from a flux rebuilt
# from U on those faces. p is field-relaxed in simpleFoam, and its written patch is still the evaluate of its written cells:
# GeometricField::relax is operator==(prevIter() + alpha*(*this - prevIter())), whose operators end in
# correctLocalBoundaryConditions -- with localConsistency on, v2412's default, a coupled patch is re-evaluated (E0 checks it).
# THE ORACLE for the patch values is OpenFOAM's own evaluate of the written cells: each AMI patch's `value` stripped, the fields
# read by postProcess (cyclicAMIFvPatchField's dictionary constructor evaluates a patch read without one,
# cyclicAMIFvPatchField.C:90-107) and written back by writeObjects.
# THE FIXTURE: validation/pipeCyclicAMI, its coded swirl inlet staged as the fixedValue it evaluates to (the list OpenFOAM wrote
# at 100: the code depends on the face centres alone, and a coded condition would need a compiler at the oracle), residualControl
# removed, every solve tight (tolerance 1e-12, relTol 0), five iterations, ASCII at writePrecision 17.
# ARMS, each entry on the larger of its own and its field's internal scale:
#   E0  the oracle's own check: OpenFOAM's written AMI entries of U, p, k, epsilon, nut against its evaluate of its own cells;
#   E1  brae's written AMI entries against OpenFOAM's evaluate of brae's written cells;
#   I   OpenFOAM restarted from brae's write runs (it refused brae's phi before: no value on the cyclicAMI patch);
# and on validation/implicitAMI (laminar, U and p, SIMPLEC across a cyclicAMI pair; its p's `useImplicit` staged off in both
# codes, as brae refuses it by name), where the AMI's state is all a restart
# restores (pipeCyclicAMI's realizableKE restart is off by itself, a separate defect):
#   R1  brae restarted from its own write, one iteration, against its continuous run;
#   R2  brae restarted from OpenFOAM's write, one iteration, against OpenFOAM restarted from it;
#   R3  OpenFOAM restarted from brae's write, one iteration, against brae restarted from it (R1's run).
# CONTROLS, asserted red: BRAE_CONTROL_AMI_TEMPLATE_VALUES=1 on E1 (the template written); BRAE_CONTROL_SIMPLE_AMI_PHI_UNWRITTEN=1
# on I (OpenFOAM refuses the write) and on R1 (phi written without its AMI faces; the restart rebuilds them from U).
# BOUNDS, a decade above the worst measured (Arrhenius 6097862): E 3e-15 (2.5e-16, epsilon on side2), R1 1e-14 (0: the restart
# is bit-identical), R3 2e-11 (1.8e-12, phi). Controls: E1 1.03 (k), R1 0.25 (phi), I refused by OpenFOAM ("Required entry
# 'value' : missing for patch side1"). R2: measured with useImplicit off, see the arm. BRAE_SAW_REPORT=1 reports every number without judging it.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
SRC="$ROOT/validation/pipeCyclicAMI"
REPORT=${BRAE_SAW_REPORT:-}
B_E=3e-15
B_R1=1e-14
B_R=2e-11
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: OpenFOAM not found at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
source "$OFBASHRC" > /dev/null 2>&1
set -u
command -v simpleFoam > /dev/null 2>&1 || { echo "SKIP: simpleFoam not on the PATH"; exit 77; }
[ -f "$SRC/100/U" ] || { echo "FAIL: $SRC/100/U (the inlet's evaluated swirl) is missing"; exit 1; }
grep -q 'cyclicAMI' "$SRC/constant/polyMesh/boundary" || { echo "FAIL: $SRC has no cyclicAMI patch; this gate would test nothing"; exit 1; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT
FIELDS="U p k epsilon nut"
fail=0
say()   # <text> <PASS|FAIL|INFO>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}

stage()   # <dir> <endTime>
{
    mkdir -p "$1"
    cp -r "$SRC/0" "$SRC/constant" "$SRC/system" "$1/"
    [ -n "${USE_IMPLICIT_OFF:-}" ] && sed -i '/useImplicit/d' "$1"/0/*
    python3 - "$1" "$2" "$SRC/100/U" <<'EOF'
import os, re, sys
d, end, ref = sys.argv[1], sys.argv[2], sys.argv[3]

def block_end(s, i):
    op = s[i]
    cl = '}' if op == '{' else ')'
    depth = 0
    k = i
    while True:
        depth += {op: 1, cl: -1}.get(s[k], 0)
        k += 1
        if depth == 0:
            return k

def patch_block(s, name):
    m = re.search(r'\n([ \t]*)%s\s*\{' % name, s)
    assert m, name
    j = s.index('{', m.start())
    return m.start(), block_end(s, j)

# the inlet: the coded swirl's evaluated value, as a fixedValue (pipeCyclicAMI only)
coded = 'codedFixedValue' in open(d + '/0/U').read()
r = open(ref).read() if coded and os.path.exists(ref) else None
if r is not None:
    a, b = patch_block(r, 'inlet')
    blk = r[a:b]
    i = blk.index('value')
    val = blk[i:blk.index(';', blk.index(')', blk.index('(', i))) + 1]
    p = d + '/0/U'
    s = open(p).read()
    a, b = patch_block(s, 'inlet')
    s = s[:a] + '\n    inlet\n    {\n        type            fixedValue;\n        ' + val + '\n    }' + s[b:]
    open(p, 'w').write(s)

p = d + '/system/controlDict'
c = open(p).read()
i = c.find('\nfunctions')
if i >= 0:
    c = c[:i] + '\n' + c[block_end(c, c.index('{', i)):]
for key, v in (('endTime', end), ('writeControl', 'timeStep'), ('writeInterval', '1'), ('writeFormat', 'ascii'),
               ('writePrecision', '17')):
    c, n = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', c)
    assert n == 1, key
open(p, 'w').write(c)

p = d + '/system/fvSolution'
s = open(p).read()
s = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', s)
s = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', s)
i = s.find('residualControl')
if i >= 0:
    s = s[:i] + s[block_end(s, s.index('{', i)):]
open(p, 'w').write(s)
EOF
    [ $? = 0 ] || { echo "FAIL: staging $1"; exit 1; }
}

strip_ami()   # <time dir>: every cyclicAMI patch's `value` removed from the fields, so OpenFOAM evaluates it on read
{
    python3 - "$1" $FIELDS <<'EOF'
import re, sys
t, fields = sys.argv[1], sys.argv[2:]
for f in fields:
    p = t + '/' + f
    s = open(p).read()
    out = []
    k = 0
    for m in re.finditer(r'\btype\s+cyclicAMI\s*;', s):
        j = s.rfind('{', 0, m.start())
        e = s.index('}', m.end())
        blk = s[j:e]
        v = re.search(r'\n\s*value\s', blk)
        if not v:
            continue
        vs = j + v.start()
        q = s.index('value', vs)
        if s.find('(', q, e) >= 0 and s.find(';', q) > s.find('(', q):
            depth = 0
            x = s.index('(', q)
            while True:
                depth += {'(': 1, ')': -1}.get(s[x], 0)
                x += 1
                if depth == 0:
                    break
            ve = s.index(';', x) + 1
        else:
            ve = s.index(';', q) + 1
        out.append((vs, ve))
    for a, b in reversed(out):
        s = s[:a] + s[b:]
    open(p, 'w').write(s)
EOF
}

oracle()   # <case> <time>: OpenFOAM's evaluate of the written cells, in <case>-eval/<time>
{
    local e=$1-eval
    rm -rf "$e"
    mkdir -p "$e"
    cp -r "$1/constant" "$1/system" "$1/$2" "$e/"
    strip_ami "$e/$2"
    python3 - "$e/system/controlDict" $FIELDS <<'EOF'
import sys
p, fields = sys.argv[1], sys.argv[2:]
c = open(p).read()
c += '\nlibs (turbulenceModels incompressibleTurbulenceModels);\n'
c += 'functions\n{\n    braeEvaluate\n    {\n        type writeObjects;\n        libs (utilityFunctionObjects);\n'
c += '        objects (%s);\n        writeOption anyWrite;\n    }\n}\n' % ' '.join(fields)
open(p, 'w').write(c)
EOF
    ( cd "$e" && postProcess -time "$2" -fields "($FIELDS)" > log.postProcess 2>&1 ) || { echo "FAIL: postProcess on $e"; tail -5 "$e/log.postProcess"; exit 1; }
}

# worst over rows of a comparison: "<rel> <time> <field> <entry>", each entry on the larger of its own and its field's scale;
# with $AMI_ONLY set, the AMI patches' entries only
worst()   # <cmp file>
{
    python3 - "$1" "${AMI_ONLY:-}" <<'EOF'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
ami = sys.argv[2]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
worst = (float('inf'), '-', '-', '-') if len(rows) != len(lines) or not rows else (0.0, '-', '-', '-')
seen = 0
for r in rows:
    if ami and r[2] not in ('side1', 'side2'):
        continue
    seen += 1
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[2] != 'internal':
        sc = max(sc, internal.get((r[0], r[1]), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    if rel > worst[0]:
        worst = (rel, r[0], r[1], r[2])
if ami and seen == 0:
    worst = (float('inf'), '-', 'no-AMI-entry', '-')
print('%.3e %s %s %s' % worst)
EOF
}

judge()   # <label> <"rel time field entry"> <bound> <hold|red>
{
    local label=$1 b=$3 want=$4
    set -- $2
    local rel=$1 where="$3 $4 at $2"
    if [ -n "$REPORT" ] || [ "$want" = info ]; then
        say "$label: worst rel $rel ($where) (report only)" INFO
    elif [ "$want" = hold ]; then
        python3 -c "import sys; sys.exit(0 if float('$rel') <= float('$b') else 1)" \
            && say "$label within $b (worst $rel, $where)" PASS || say "$label within $b (worst $rel, $where)" FAIL
    else
        python3 -c "import sys; sys.exit(0 if float('$rel') > float('$b') else 1)" \
            && say "control $label goes red (worst $rel, $where)" PASS || say "control $label goes red (worst $rel, $where)" FAIL
    fi
}

brae()   # <case> [env...]
{
    local c=$1
    shift
    ( cd "$c" && env "$@" timeout 1200 "$BIN" -case . > log 2>&1 ) || { echo "FAIL: brae on $c: $(grep -v NOTICE "$c/log" | tail -1)"; exit 1; }
}

restartFrom()   # <source case> <time> <dest>: the staged case to 6, started from <source>/<time>
{
    rm -rf "$3"
    stage "$3" 6
    rm -rf "$3/0"
    cp -r "$1/$2" "$3/"
    rm -rf "$3/$2/uniform"
    sed -i 's/^\(startFrom *\)[^;]*;/\1latestTime;/' "$3/system/controlDict"
}

# ---- OpenFOAM, five iterations, and its oracle check
stage "$W/of" 5
( cd "$W/of" && simpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM"; tail -5 "$W/of/log"; exit 1; }
grep -q 'nonuniform' <(sed -n '/side1/,/}/p' "$W/of/5/U") || { echo "FAIL: OpenFOAM's 5/U writes no evaluated side1 value; the premise moved"; exit 1; }
oracle "$W/of" 5
python3 "$CMP" "$W/of" "$W/of-eval" 5 $FIELDS > "$W/E0.cmp"
AMI_ONLY=1 judge "E0: OpenFOAM's written AMI entries against its evaluate of its own cells" "$(AMI_ONLY=1 worst "$W/E0.cmp")" "$B_E" hold

# ---- brae, five iterations: its written AMI entries against OpenFOAM's evaluate of them
for v in br tpl phi; do
    stage "$W/$v" 5
    case $v in
        br)  brae "$W/$v" ;;
        tpl) brae "$W/$v" BRAE_CONTROL_AMI_TEMPLATE_VALUES=1 ;;
        phi) brae "$W/$v" BRAE_CONTROL_SIMPLE_AMI_PHI_UNWRITTEN=1 ;;
    esac
done
oracle "$W/br" 5
python3 "$CMP" "$W/br-eval" "$W/br" 5 $FIELDS > "$W/E1.cmp"
AMI_ONLY=1 judge "E1: brae's written AMI entries against OpenFOAM's evaluate of its cells" "$(AMI_ONLY=1 worst "$W/E1.cmp")" "$B_E" hold
oracle "$W/tpl" 5
python3 "$CMP" "$W/tpl-eval" "$W/tpl" 5 $FIELDS > "$W/E1t.cmp"
AMI_ONLY=1 judge "AMI_TEMPLATE_VALUES: E1" "$(AMI_ONLY=1 worst "$W/E1t.cmp")" "$B_E" red

# ---- I: OpenFOAM restarts from brae's write (pipeCyclicAMI). It could not before: a cyclicAMI phi entry without its value
# is refused on read (fvsPatchField::readValueEntry), so the control's must stop there
for v in br phi; do
    restartFrom "$W/$v" 5 "$W/ofb-$v"
    if ( cd "$W/ofb-$v" && simpleFoam > log 2>&1 ); then
        if [ $v = br ]; then
            say "I: OpenFOAM restarted from brae's write runs" PASS
        else
            say "control SIMPLE_AMI_PHI_UNWRITTEN: I goes red (OpenFOAM restarted from the write without the AMI flux ran)" FAIL
        fi
    elif [ $v = phi ]; then
        say "control SIMPLE_AMI_PHI_UNWRITTEN: I goes red (OpenFOAM refuses brae's phi: $(grep -a -m1 -i 'value' "$W/ofb-$v/log" | cut -c1-60))" PASS
    else
        say "I: OpenFOAM restarted from brae's write runs ($(grep -a -m1 -A2 'FATAL' "$W/ofb-$v/log" | tr '\n' ' ' | cut -c1-90))" FAIL
    fi
done

# ---- the restarts on a laminar AMI case, validation/implicitAMI (U and p, SIMPLEC across a cyclicAMI pair): the AMI's state is
# all a restart restores there. On pipeCyclicAMI a realizableKE restart of brae's is off by itself (k 8e-2 after one iteration,
# the AMI flux restored or not), a separate defect that would hide what these arms hold.
SRC="$ROOT/validation/implicitAMI"
FIELDS="U p"
USE_IMPLICIT_OFF=1
stage "$W/L-of" 5
( cd "$W/L-of" && simpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM on implicitAMI"; tail -5 "$W/L-of/log"; exit 1; }
for v in br phi; do
    stage "$W/L-$v" 5
    case $v in
        br)  brae "$W/L-$v" ;;
        phi) brae "$W/L-$v" BRAE_CONTROL_SIMPLE_AMI_PHI_UNWRITTEN=1 ;;
    esac
done
stage "$W/L-brc" 6
brae "$W/L-brc"
# R1: brae restarted from its own write against its continuous run; for the control, the cells and the uncoupled patches
# only, since its write lacks the AMI entries the comparer would count as missing
for v in br phi; do
    restartFrom "$W/L-$v" 5 "$W/L-$v-r"
    brae "$W/L-$v-r" $([ $v = phi ] && echo BRAE_CONTROL_SIMPLE_AMI_PHI_UNWRITTEN=1)
    python3 "$CMP" "$W/L-brc" "$W/L-$v-r" 6 $FIELDS phi > "$W/L-R1-$v.cmp"
done
judge "R1: brae restarted from its own write against its continuous run, one iteration on" "$(worst "$W/L-R1-br.cmp")" "$B_R1" hold
grep -v "written by the reference only" "$W/L-R1-phi.cmp" | grep -v " AMI[12] " | grep -v "^MAX" > "$W/L-R1-phi-cells.cmp"
judge "SIMPLE_AMI_PHI_UNWRITTEN: R1 (the cells and uncoupled patches)" "$(worst "$W/L-R1-phi-cells.cmp")" "$B_R1" red
# R2: brae restarted from OpenFOAM's write against OpenFOAM restarted from it
restartFrom "$W/L-of" 5 "$W/L-of-r"
( cd "$W/L-of-r" && simpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM restarted from its own implicitAMI write"; tail -5 "$W/L-of-r/log"; exit 1; }
restartFrom "$W/L-of" 5 "$W/L-bfo"
brae "$W/L-bfo"
python3 "$CMP" "$W/L-of-r" "$W/L-bfo" 6 $FIELDS phi > "$W/L-R2.cmp"
# implicitAMI's p sets `useImplicit true`, which OpenFOAM assembles implicitly and brae refuses by name: staged off in both codes
# (USE_IMPLICIT_OFF). With it, OpenFOAM restarted from its own write (which carries it) was 1.2e-02 from brae restarted from it.
judge "R2: brae restarted from OpenFOAM's write against OpenFOAM restarted from it, one iteration on" "$(worst "$W/L-R2.cmp")" "$B_R" hold
# R3: OpenFOAM restarted from brae's write against brae restarted from it
restartFrom "$W/L-br" 5 "$W/L-ofb"
( cd "$W/L-ofb" && simpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM restarted from brae's implicitAMI write"; tail -5 "$W/L-ofb/log"; exit 1; }
python3 "$CMP" "$W/L-ofb" "$W/L-br-r" 6 $FIELDS phi > "$W/L-R3.cmp"
judge "R3: OpenFOAM restarted from brae's write against brae restarted from it, one iteration on" "$(worst "$W/L-R3.cmp")" "$B_R" hold

if [ -n "$REPORT" ]; then
    for f in E0 E1 L-R1-br L-R1-phi-cells L-R2 L-R3; do
        echo "  -- $f worst entries"
        grep -v '^MAX' "$W/$f.cmp" | sort -k10 -g -r 2>/dev/null | head -4 | cut -c1-140 | sed 's/^/     /'
    done
fi
[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
