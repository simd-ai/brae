#!/usr/bin/env bash
# brae_pimpleFoam refuses CrankNicolson under a solid body's motion by name, and runs backward there and both on a
# laplacian-moved mesh.
#
# WHAT IT HOLDS. backward's and CrankNicolson's moving-mesh forms are ported and judged against OpenFOAM on a
# velocityComponentLaplacian mesh by tests/pimple_backward_moving_vs_openfoam.sh, and backward's under a solid body's motion by
# tests/pimple_solid_body_ddt_vs_openfoam.sh; CrankNicolson's under a solid body's motion no gate holds yet.
#   B   ddtSchemes backward on movingCone (velocityComponentLaplacian): runs and solves something
#   C   ddtSchemes CrankNicolson 0.9 on movingCone: runs and solves something
#   S   backward on the same case with a STATIC mesh (staticFvMesh, the cone driven at (1 0 0)): runs -- the refusal is the
#       moving mesh's, and backward and CrankNicolson on a static mesh are gated elsewhere
#   SB  backward under a solid body's motion (oscillatingLinearMotion): runs and solves something (refused by name until
#       tests/pimple_solid_body_ddt_vs_openfoam.sh held it)
#   SC  CrankNicolson 0.9 under the same motion: refused by name as not validated, for the same reason
#   E   Euler on the moving case: runs, within 4e-6 of OpenFOAM (a pair: the refusals are the schemes', not the motion's)
#   CONTROL BRAE_CONTROL_MOVING_DDT_ALLOWED=1: SC runs. (Before CrankNicolson's moving-mesh forms, the control's run of
#       C was 8.8 from OpenFOAM at step 2, Arrhenius 6148418; with them 7.2e-10, Arrhenius 6203747.)
# THE FIXTURE: pimple_mesh_update_interval_vs_openfoam's movingCone, updateControl always, three steps written at each.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
REPORT=${BRAE_MDR_REPORT:-}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: OpenFOAM not found at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set +u
source "$OFBASHRC" > /dev/null 2>&1
set -u
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on the PATH"; exit 77; }
ST=$FOAM_TUTORIALS/incompressible/pimpleFoam/laminar/movingCone
[ -d "$ST" ] || { echo "SKIP: no movingCone tutorial"; exit 77; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT
FIELDS="U p phi Uf meshPhi"
fail=0
say()   # <text> <PASS|FAIL|INFO>
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1
    return 0
}

C=$W/c
cp -r "$ST" "$C"
python3 - "$C" <<'EOF'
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
for key, v in (('endTime', '1.5e-05'), ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17'),
               ('timePrecision', '8')):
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
[ $? = 0 ] || { echo "FAIL: staging"; exit 1; }
( cd "$C" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; exit 1; }

restartFrom()   # <source case> <time> <dest>: the staged case started from <source>/<time>
{
    rm -rf "$3"
    mkdir -p "$3"
    cp -r "$C/constant" "$C/system" "$1/$2" "$3/"
    sed -i 's/^\(startFrom *\)[^;]*;/\1latestTime;/' "$3/system/controlDict"
}

of()   # <case>
{
    ( cd "$1" && pimpleFoam > log 2>&1 ) || { echo "FAIL: OpenFOAM on $1"; tail -5 "$1/log"; exit 1; }
}

brae()   # <case> [env...]: 0 when it ran
{
    local c=$1
    shift
    ( cd "$c" && env "$@" timeout 1200 "$BIN" -case . > log 2>&1 )
}

# "<rel> <time> <field> <entry>": the entries of <fields> at <times>, each on the larger of its own and its field's internal
# scale, and the points over a step's displacement
worst()   # <reference case> <case> <times> <fields...>
{
    local a=$1 b=$2 t=$3
    shift 3
    python3 "$CMP" "$a" "$b" "$t" "$@" > "$b.cmp" 2>&1
    python3 - "$b.cmp" "$a" "$b" "$t" <<'EOF'
import re, sys
cmp, a, b, times = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(',')
# a file neither run wrote (meshPhi before the mesh has moved) is not a difference
lines = [l for l in open(cmp) if l.strip() and not l.startswith('MAX') and 'missing: reference False other False' not in l]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
worst = (float('inf'), '-', '-', '-') if len(rows) != len(lines) or not rows else (0.0, '-', '-', '-')
for r in rows:
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[2] != 'internal':
        sc = max(sc, internal.get((r[0], r[1]), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    if rel > worst[0]:
        worst = (rel, r[0], r[1], r[2])

def pts(p):
    s = open(p).read()
    s = s[s.index('}', s.index('FoamFile')):]
    return [tuple(map(float, x.split())) for x in re.findall(r'\(([-0-9.eE+ ]+)\)', s)]

import os
for t in times:
    # a step that did not move the mesh may carry no points (OpenFOAM writes them at the first write after a move, and its
    # restart not before its first move; brae at every write of a moving mesh): compared where both have them
    if not os.path.exists(a + '/' + t + '/polyMesh/points') or not os.path.exists(b + '/' + t + '/polyMesh/points'):
        continue
    try:
        x, y = pts(a + '/' + t + '/polyMesh/points'), pts(b + '/' + t + '/polyMesh/points')
        if len(x) != len(y):
            raise ValueError('sizes')
        rel = max(max(abs(p[c] - q[c]) for c in range(3)) for p, q in zip(x, y)) / 5e-6
    except Exception:
        rel = float('inf')
    if rel > worst[0]:
        worst = (rel, t, 'points', 'polyMesh')
print('%.3e %s %s %s' % worst)
EOF
}

judge()   # <label> <"rel time field entry"> <bound> <hold|red|info>
{
    local label=$1 b=$3 want=$4
    set -- $2
    local rel=$1 where="$3 $4 at $2"
    if [ -n "$REPORT" ] || [ "$want" = info ]; then
        say "$label: worst rel $rel ($where)" INFO
    elif [ "$want" = hold ]; then
        python3 -c "import sys; sys.exit(0 if float('$rel') <= float('$b') else 1)" \
            && say "$label within $b (worst $rel, $where)" PASS || say "$label within $b (worst $rel, $where)" FAIL
    else
        python3 -c "import sys; sys.exit(0 if float('$rel') > float('$b') else 1)" \
            && say "control $label goes red (worst $rel, $where)" PASS || say "control $label goes red (worst $rel, $where)" FAIL
    fi
}


# ---- helpers for the arms ---------------------------------------------------------------------------------------------
# variant <dir> <dynamicMeshDict lines> [python edits of the staged case]
variant()
{
    rm -rf "$1"
    cp -r "$C" "$1"
    printf '\n%s\n' "$2" >> "$1/constant/dynamicMeshDict"
    if [ -n "${3:-}" ]; then
        python3 - "$1" "$3" <<'EOF' || { echo "FAIL: editing $1"; exit 1; }
import re, sys
d, edits = sys.argv[1], sys.argv[2]
def kv(path, key, value):
    s = open(path).read()
    s2, n = re.subn(r'(?m)^(\s*)%s\s[^;]*;' % key, lambda m: m.group(1) + key.ljust(15) + ' ' + value + ';', s)
    if n == 0:
        if key in ('nOuterCorrectors', 'moveMeshOuterCorrectors'):
            s2, n = re.subn(r'(PIMPLE\s*\{)', r'\1\n    %s %s;' % (key.ljust(15), value), s)
        else:
            s2 = s.rstrip('\n') + '\n' + key.ljust(15) + ' ' + value + ';\n'
            n = 1
    assert n >= 1, (path, key)
    open(path, 'w').write(s2)
for e in edits.split(';'):
    e = e.strip()
    if not e:
        continue
    f, k, v = e.split(':', 2)
    if f == 'ddt':
        p = d + '/system/fvSchemes'
        s = open(p).read()
        s2, n = re.subn(r'(ddtSchemes\s*\{\s*default\s+)\w+;', r'\g<1>' + v + ';', s)
        assert n == 1
        open(p, 'w').write(s2)
    else:
        kv(d + '/system/' + f, k, v)
EOF
    fi
}
restartOwn()   # <source run> <time> <dest>: the run's own case started from its own write
{
    rm -rf "$3"
    mkdir -p "$3"
    cp -r "$1/constant" "$1/system" "$1/$2" "$3/"
    rm -rf "$3"/constant/polyMesh/points.orig 2> /dev/null
    sed -i 's/^\(startFrom *\)[^;]*;/\1latestTime;/' "$3/system/controlDict"
}
times()   # <case>: its written times after the start, ascending, comma-separated
{
    ( cd "$1" && ls -d [0-9]* 2> /dev/null | python3 -c "import sys; t=sorted((float(x), x.strip()) for x in sys.stdin); print(','.join(n for v, n in t if v > 0))" )
}
# moves <case> <start time name>: the written times whose points differ from the step before's (the last written, else the
# start's polyMesh/points, else constant's)
moves()
{
    python3 - "$1" "$2" <<'EOF'
import os, re, sys
d, start = sys.argv[1], sys.argv[2]
def pts(p):
    s = open(p).read()
    s = s[s.index('}', s.index('FoamFile')):]
    return [tuple(map(float, x.split())) for x in re.findall(r'\(([-0-9.eE+ ]+)\)', s)]
names = sorted((float(x), x) for x in os.listdir(d) if re.match(r'^[0-9.eE+-]+$', x))
prev = None
for cand in (d + '/' + start + '/polyMesh/points', d + '/constant/polyMesh/points'):
    if os.path.exists(cand):
        prev = pts(cand)
        break
out = []
for v, n in names:
    if v <= float(start):
        continue
    p = d + '/' + n + '/polyMesh/points'
    if not os.path.exists(p):
        continue
    cur = pts(p)
    if len(cur) != len(prev) or max(max(abs(a[i] - b[i]) for i in range(3)) for a, b in zip(cur, prev)) > 1e-13:
        out.append(n)
    prev = cur
print(' '.join(out) if out else '-')
EOF
}
# arm <label> <OpenFOAM case> <brae case> <start time name> <expected OpenFOAM moves>
arm()
{
    local label=$1 o=$2 b=$3 st=$4 want=$5
    local mo mb
    mo=$(moves "$o" "$st")
    mb=$(moves "$b" "$st")
    if [ "$mo" = "$want" ]; then say "$label premise: OpenFOAM moves the mesh on $mo" PASS; else say "$label premise: OpenFOAM moves on $mo, expected $want" FAIL; fi
    if [ -n "$REPORT" ]; then say "$label: brae moves on $mb" INFO
    elif [ "$mb" = "$mo" ]; then say "$label: brae moves the mesh on the same steps ($mb)" PASS
    else say "$label: brae moves on $mb, OpenFOAM on $mo" FAIL; fi
    judge "$label: brae against OpenFOAM, every written step" "$(worst "$o" "$b" "$(times "$o")" $FIELDS)" "$B" hold
}
ctlred()   # <label> <OpenFOAM case> <brae control case> <start time name>
{
    local mo mb
    mo=$(moves "$2" "$4")
    mb=$(moves "$3" "$4")
    local w
    w=$(worst "$2" "$3" "$(times "$2")" $FIELDS)
    if [ -n "$REPORT" ]; then say "control $1: moves on $mb (OpenFOAM $mo), worst $(echo "$w" | cut -d' ' -f1)" INFO; return; fi
    if [ "$mb" != "$mo" ] || python3 -c "import sys; sys.exit(0 if float('${w%% *}') > float('$B') else 1)"; then
        say "control $1 goes red (moves on $mb against $mo; worst ${w%% *})" PASS
    else
        say "control $1 goes red (moves on $mb against $mo; worst ${w%% *})" FAIL
    fi
}
both()   # <dir>: OpenFOAM on <dir>_of, brae on <dir>_b (each a copy of <dir>)
{
    rm -rf "$1_of" "$1_b"
    cp -r "$1" "$1_of"
    cp -r "$1" "$1_b"
    of "$1_of"
    brae "$1_b" || { echo "FAIL: brae on $1_b: $(grep -v NOTICE "$1_b/log" | tail -1)"; exit 1; }
}
RT='updateControl   runTime;
updateInterval  1.3e-05;'


refused()   # <label> <case> <text>
{
    if ( cd "$2" && timeout 600 "$BIN" -case . > log 2>&1 ); then
        say "$1: refused (it ran)" FAIL
    elif grep -qF -- "$3" "$2/log"; then
        say "$1: refused by name" PASS
    else
        say "$1: refused by name (it stopped on: $(grep -v NOTICE "$2/log" | tail -1 | cut -c1-80))" FAIL
    fi
}
variant "$W/B" 'updateControl   always;' "ddt:default:backward"
if ( cd "$W/B" && timeout 600 "$BIN" -case . > log 2>&1 ) \
    && python3 -c "import re,sys; sys.exit(0 if any(float(x) > 0 for x in re.findall(r'\bUx ([0-9.eE+-]+)', open('$W/B/log').read())) else 1)"; then
    say "B: ddtSchemes backward on the moving mesh runs (and solves something)" PASS
else
    say "B: ddtSchemes backward on the moving mesh runs ($(grep -v NOTICE "$W/B/log" | tail -1 | cut -c1-80))" FAIL
fi
variant "$W/C" 'updateControl   always;' "ddt:default:CrankNicolson 0.9"
if ( cd "$W/C" && timeout 600 "$BIN" -case . > log 2>&1 ) \
    && python3 -c "import re,sys; sys.exit(0 if any(float(x) > 0 for x in re.findall(r'\bUx ([0-9.eE+-]+)', open('$W/C/log').read())) else 1)"; then
    say "C: ddtSchemes CrankNicolson 0.9 on the moving mesh runs (and solves something)" PASS
else
    say "C: ddtSchemes CrankNicolson 0.9 on the moving mesh runs ($(grep -v NOTICE "$W/C/log" | tail -1 | cut -c1-80))" FAIL
fi
# S: the same case on a STATIC mesh (staticFvMesh, the cone a fixedValue (1 0 0) so the flow is driven) under backward: runs.
# The refusal is the moving mesh's, not the scheme's.
rm -rf "$W/S"
cp -r "$C" "$W/S"
python3 - "$W/S" <<'EOF' || { echo "FAIL: staging S"; exit 1; }
import re, sys
d = sys.argv[1]
open(d + '/constant/dynamicMeshDict', 'w').write(
    'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      dynamicMeshDict;\n}\n\n'
    'dynamicFvMesh   staticFvMesh;\n')
p = d + '/0/U'
s = open(p).read()
s2, n = re.subn(r'type\s+movingWallVelocity;\s*value\s+\$internalField;', 'type            fixedValue;\n        value           uniform (1 0 0);', s)
assert n == 1
open(p, 'w').write(s2)
p = d + '/system/fvSchemes'
s = open(p).read()
s2, n = re.subn(r'(ddtSchemes\s*\{\s*default\s+)\w+;', r'\g<1>backward;', s)
assert n == 1
open(p, 'w').write(s2)
EOF
if ( cd "$W/S" && timeout 600 "$BIN" -case . > log 2>&1 ) \
    && python3 -c "import re,sys; sys.exit(0 if any(float(x) > 0 for x in re.findall(r'\bUx ([0-9.eE+-]+)', open('$W/S/log').read())) else 1)"; then
    say "S: backward on the same case with a static mesh runs (and solves something)" PASS
else
    say "S: backward on the same case with a static mesh runs ($(grep -v NOTICE "$W/S/log" | tail -1 | cut -c1-80))" FAIL
fi
# SB: a solid body's motion (the whole mesh as one cellZone, oscillatingLinearMotion) under backward: runs. Its volumes do not
# change, but backward's mesh flux differs from Euler's wherever the motion is not steady; tests/pimple_solid_body_ddt_vs_openfoam.sh
# holds it against OpenFOAM.
rm -rf "$W/SB"
cp -r "$C" "$W/SB"
python3 - "$W/SB" <<'EOF' || { echo "FAIL: staging SB"; exit 1; }
import re, sys
d = sys.argv[1]
open(d + '/constant/dynamicMeshDict', 'w').write(
    'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      dynamicMeshDict;\n}\n\n'
    'dynamicFvMesh   dynamicMotionSolverFvMesh;\nmotionSolverLibs (fvMotionSolvers);\nmotionSolver    solidBody;\n'
    'solidBodyCoeffs\n{\n    cellZone        all;\n    solidBodyMotionFunction oscillatingLinearMotion;\n'
    '    oscillatingLinearMotionCoeffs\n    {\n        amplitude       (1e-4 0 0);\n        omega           100;\n    }\n}\n')
open(d + '/system/topoSetDict', 'w').write(
    'FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      topoSetDict;\n}\n\n'
    'actions\n(\n    {\n        name    all;\n        type    cellZoneSet;\n        action  new;\n'
    '        source  boxToCell;\n        box     (-1 -1 -1) (1 1 1);\n    }\n);\n')
p = d + '/system/fvSchemes'
s = open(p).read()
s2, n = re.subn(r'(ddtSchemes\s*\{\s*default\s+)\w+;', r'\g<1>backward;', s)
assert n == 1
open(p, 'w').write(s2)
EOF
( cd "$W/SB" && topoSet > log.topoSet 2>&1 ) || { echo "FAIL: topoSet SB"; exit 1; }
if ( cd "$W/SB" && timeout 600 "$BIN" -case . > log 2>&1 ) \
    && python3 -c "import re,sys; sys.exit(0 if any(float(x) > 0 for x in re.findall(r'\bUx ([0-9.eE+-]+)', open('$W/SB/log').read())) else 1)"; then
    say "SB: backward under a solid body's motion runs (and solves something)" PASS
else
    say "SB: backward under a solid body's motion runs ($(grep -v NOTICE "$W/SB/log" | tail -1 | cut -c1-80))" FAIL
fi
# SC: the same motion under CrankNicolson 0.9
rm -rf "$W/SC"
cp -r "$W/SB" "$W/SC"
rm -f "$W/SC/log"
python3 - "$W/SC" <<'EOF' || { echo "FAIL: staging SC"; exit 1; }
import re, sys
p = sys.argv[1] + '/system/fvSchemes'
s = open(p).read()
s2, n = re.subn(r'(ddtSchemes\s*\{\s*default\s+)\w+;', r'\g<1>CrankNicolson 0.9;', s)
assert n == 1
open(p, 'w').write(s2)
EOF
refused "SC: CrankNicolson 0.9 under a solid body's motion" "$W/SC" "CrankNicolson under a solid body's motion is not validated"
# the control: the refusal lifted, SC runs
for name in SC; do
    rm -rf "$W/${name}_ctl"
    cp -r "$W/$name" "$W/${name}_ctl"
    rm -f "$W/${name}_ctl/log"
    if ( cd "$W/${name}_ctl" && BRAE_CONTROL_MOVING_DDT_ALLOWED=1 timeout 600 "$BIN" -case . > log 2>&1 ); then
        say "control MOVING_DDT_ALLOWED: $name runs" PASS
    else
        say "control MOVING_DDT_ALLOWED: $name runs ($(grep -v NOTICE "$W/${name}_ctl/log" | tail -1 | cut -c1-80))" FAIL
    fi
done
variant "$W/E" 'updateControl   always;'
both "$W/E"
judge "E: Euler on the moving mesh runs, against OpenFOAM's Euler, steps 1-3" "$(worst "$W/E_of" "$W/E_b" "$(times "$W/E_of")" $FIELDS)" 4e-6 hold

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
