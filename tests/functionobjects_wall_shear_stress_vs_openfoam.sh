#!/usr/bin/env bash
# functionObjects::wallShearStress (src/functionObjects/wall_shear_stress_fo.cuh) against OpenFOAM v2412 ON THE SAME FIELDS: brae
# runs the objects; OpenFOAM's <solver> -postProcess -time <t> then runs the same objects on the fields brae wrote at <t>. Any
# difference is the object's, not the solver's.
#
# CASES (written at the last step, ascii at 17 digits, OpenFOAM's sweep order):
#   sst   validation/pitzDailySST, simpleFoam, kOmegaSST, grad(U) cellLimited Gauss linear 1: 3 iterations
#   ke    validation/pitzDaily, simpleFoam, kEpsilon, nutkWallFunction walls: 3 iterations
#   cav   validation/cav3d_cf, simpleFoam, laminar, 3-D, a moving lid (a wall with a velocity of its own): 3 iterations
#   pim   incompressible/pimpleFoam/RAS/pitzDaily (blockMesh), pimpleFoam, kEpsilon: 5 steps of 1e-4 s
# OBJECTS on each case, written at the solver's write (writeControl writeTime):
#   wA    every wall (no patches entry), its .dat file at writePrecision 16
#   wB    useNamePrefix yes (the field wB:wallShearStress), patches naming one wall and, on the 2-D cases, the inlet (not a wall:
#         left out and said, as OpenFOAM warns)
#   wP    useNamePrefix yes, patches a regular expression that names one wall and is also the name of the walls' group, `wall`:
#         OpenFOAM takes the wall it names alone, groups being tried only for an entry that names no patch
#         (polyBoundaryMesh.C:1067-1105), so the other wall stays zero
# BOUND   every value within 1e-12 of the largest magnitude on its patch (the forces gate's bound, the same boundary fields); the
#         patches brae and OpenFOAM leave zero exactly zero; the .dat min and max within 1e-12 of the row's scale
# CHECKS
#   field   each object's field at the written time: every patch's type and values, and the file's text byte for byte OpenFOAM's
#           from its FoamFile line on with every number replaced by one token (uniform or nonuniform, a short list on one line,
#           the entries, the sizes' places)
#   dat     the .dat file's header lines byte for byte, its row a patch: the name, min and max
#   noeff   the run's own fields byte for byte a run without the objects (measuring moves nothing)
# CONTROLS (must be red, sst):
#   BRAE_CONTROL_FORCES_GRAD_CELL   the wall gradient without gaussGrad's boundary correction (the boundary fields forces shares)
#   BRAE_CONTROL_WSS_NU_ONLY        nu alone in devReff, the turbulent viscosity left out
#   BRAE_CONTROL_PATCHSET_PER_PATCH each patch tried on its own, by its name or its groups (wP takes every wall)
# PREMISE: OpenFOAM's wP field is not its wA field (every wall), so wP can tell one wall from all
# LIFECYCLE (sst, 3 iterations, the solver writing at 3; OpenFOAM's own run gives the times): wC with the default controls (every
#   step): the field in every time directory OpenFOAM writes it in, and rows at the same times
# REFUSAL (sst): region fluid: named NOT run, no field and no file
# Labels: slow. Honours OFBASHRC and BRAE_OF_TUTORIALS; exits 77 without OpenFOAM, a GPU or the binaries.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BRAE="${BRAE_BIN:-$ROOT/build/brae}"
PIMPLE="${BRAE_PIMPLE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
[ -x "$BRAE" ]                         || { echo "SKIP: no brae at $BRAE"; exit 77; }
[ -x "$PIMPLE" ]                       || { echo "SKIP: no brae_pimpleFoam at $PIMPLE"; exit 77; }
[ -f "$OFBASHRC" ]                     || { echo "SKIP: real OpenFOAM not available"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
for d in pitzDailySST pitzDaily cav3d_cf
do
    [ -f "$ROOT/validation/$d/constant/polyMesh/points" ] || { echo "SKIP: fixture validation/$d missing"; exit 77; }
done
set --
set +u
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v simpleFoam > /dev/null 2>&1 || { echo "SKIP: simpleFoam not on PATH"; exit 77; }
TUT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}/incompressible/pimpleFoam/RAS/pitzDaily"
[ -d "$TUT/system" ] || { echo "SKIP: no pimpleFoam/RAS/pitzDaily tutorial at $TUT"; exit 77; }
W=$(mktemp -d)
[ -n "${KEEP_W:-}" ] && { W="$KEEP_W"; rm -rf "${W:?}"; mkdir -p "$W"; } || trap 'rm -rf "$W"' EXIT
fail=0
say()
{
    printf '  %-110s %s\n' "$1" "$2"
    [ "$2" = FAIL ] && fail=1 || true
}
cat > "$W/wss.py" << 'PY'
import os, re, sys

NUM = re.compile(r'(?<![\w.])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?(?![\w.])')
FLT = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')
ONE = {'sst': ('lowerWall', 'inlet'), 'ke': ('upperWall', 'inlet'), 'cav': ('"moving.*"', None), 'pim': ('lowerWall', 'inlet')}
AMB = {'sst': '"(lowerWall|wall)"', 'ke': '"(upperWall|wall)"', 'cav': '"(movingWall|wall)"', 'pim': '"(lowerWall|wall)"'}


def objects(case, kind):
    if kind == 'lifecycle':
        return '    wC\n    {\n        type            wallShearStress;\n        libs            (fieldFunctionObjects);\n    }\n'
    if kind == 'refusal':
        return ('    wR\n    {\n        type            wallShearStress;\n        libs            (fieldFunctionObjects);\n'
                '        region          fluid;\n    }\n')
    wall, other = ONE[case]
    pats = wall + (' ' + other if other else '')
    return ('    wA\n    {\n        type            wallShearStress;\n        libs            (fieldFunctionObjects);\n'
            '        writeControl    writeTime;\n        writePrecision  16;\n    }\n'
            '    wB\n    {\n        type            wallShearStress;\n        libs            (fieldFunctionObjects);\n'
            '        writeControl    writeTime;\n        useNamePrefix   yes;\n        patches         (%s);\n    }\n'
            '    wP\n    {\n        type            wallShearStress;\n        libs            (fieldFunctionObjects);\n'
            '        writeControl    writeTime;\n        useNamePrefix   yes;\n        patches         (%s);\n    }\n' % (pats, AMB[case]))


def setkeys(p, keys):
    s = open(p).read()
    for k, v in keys:
        if re.search(r'(?m)^\s*%s\s' % k, s):
            s = re.sub(r'(?m)^(\s*%s\s+)[^;]*;' % k, lambda m: m.group(1) + v + ';', s)
        else:
            s = s.rstrip() + '\n%s %s;\n' % (k, v)
    open(p, 'w').write(s)


def stage(src, dst, case, kind):
    os.system('rm -rf "%s" && mkdir -p "%s" && cp -r "%s/0" "%s/constant" "%s/system" "%s/"' % (dst, dst, src, src, src, dst))
    pm = dst + '/constant/polyMesh'
    if os.path.isdir(pm):
        for f in os.listdir(pm):
            if f.startswith('.brae_'):
                os.remove(pm + '/' + f)
    p = dst + '/system/controlDict'
    s = open(p).read()
    s = re.sub(r'\nfunctions\s*\{.*?\n\}\n', '\n', s, flags=re.S)
    open(p, 'w').write(s)
    if case == 'pim':
        keys = [('startFrom', 'latestTime'), ('endTime', '0.0005'), ('deltaT', '0.0001'), ('adjustTimeStep', 'no'),
                ('writeControl', 'timeStep'), ('writeInterval', '5')]
    else:
        keys = [('startFrom', 'latestTime'), ('endTime', '3'), ('writeControl', 'timeStep'), ('writeInterval', '3')]
    setkeys(p, keys + [('writeFormat', 'ascii'), ('writePrecision', '17'), ('writeCompression', 'off'), ('purgeWrite', '0')])
    if kind != 'none':
        s = open(p).read().rstrip() + '\n\nfunctions\n{\n' + objects(case, kind) + '}\n'
        open(p, 'w').write(s)
    if case == 'sst':
        p = dst + '/system/fvSchemes'
        s = open(p).read()
        s = re.sub(r'(gradSchemes\s*\{[^}]*?default\s+Gauss linear;)', r'\1\n    grad(U)         cellLimited Gauss linear 1;', s, count=1)
        open(p, 'w').write(s)


def field(path):
    """the patches' (type, values) and the text from FoamFile on with every number one token"""
    text = open(path).read()
    body = text[text.index('FoamFile'):]
    skeleton = NUM.sub('#', body)
    bf = body[body.index('boundaryField'):]
    out = {}
    for m in re.finditer(r'\n    (\S+)\n    \{\n(.*?)\n    \}', bf, flags=re.S):
        block = m.group(2)
        t = re.search(r'type\s+(\S+);', block).group(1)
        vals = None
        v = re.search(r'value\s+(.*?);', block, flags=re.S)
        if v:
            s = v.group(1).strip()
            if s.startswith('uniform'):
                f = [float(x) for x in FLT.findall(s[len('uniform'):])]
                vals = [tuple(f[0:3])]
            else:
                s = s[len('nonuniform'):].replace('List<vector>', '', 1)
                f = FLT.findall(s)
                n = int(f[0])
                f = [float(x) for x in f[1:]]
                vals = [tuple(f[3 * i:3 * i + 3]) for i in range(n)]
                if len(f) != 3 * n:
                    vals = 'size %d with %d numbers' % (n, len(f))
        out[m.group(1)] = (t, vals)
    internal = re.search(r'internalField\s+(.*?);', body, flags=re.S).group(1)
    return out, skeleton, internal


def cmp_field(pb, po, bound):
    if not os.path.exists(pb):
        return 0.0, 0, ['brae wrote no %s' % pb]
    if not os.path.exists(po):
        return 0.0, 0, ['OpenFOAM wrote no %s' % po]
    fb, sb, ib = field(pb)
    fo, so, io = field(po)
    bad, worst, n = [], 0.0, 0
    if ib != io:
        bad.append('internalField brae %r OpenFOAM %r' % (ib[:40], io[:40]))
    if list(fb) != list(fo):
        bad.append('patches brae %s OpenFOAM %s' % (list(fb), list(fo)))
    for p in fo:
        if p not in fb:
            continue
        (tb, vb), (to, vo) = fb[p], fo[p]
        if tb != to:
            bad.append('%s type brae %s OpenFOAM %s' % (p, tb, to))
        if (vb is None) != (vo is None) or isinstance(vb, str) or isinstance(vo, str):
            bad.append('%s value brae %s OpenFOAM %s' % (p, vb if vb is None or isinstance(vb, str) else len(vb),
                                                        vo if vo is None or isinstance(vo, str) else len(vo)))
            continue
        if vo is None:
            continue
        if len(vb) == 1 and len(vo) > 1:
            vb = vb * len(vo)
        if len(vo) == 1 and len(vb) > 1:
            vo = vo * len(vb)
        if len(vb) != len(vo):
            bad.append('%s %d values brae, %d OpenFOAM' % (p, len(vb), len(vo)))
            continue
        scale = max([abs(c) for v in vo for c in v] or [0.0])
        e = max([abs(a - b) for x, y in zip(vb, vo) for a, b in zip(x, y)] or [0.0])
        n += 3 * len(vo)
        if scale == 0.0:
            if e != 0.0:
                bad.append('%s: OpenFOAM zero, brae %.2e' % (p, e))
            continue
        worst = max(worst, e / scale)
        if e / scale > bound:
            bad.append('%s: %.2e of the patch scale' % (p, e / scale))
    if sb != so:
        lb, lo = sb.split('\n'), so.split('\n')
        k = next((i for i, (x, y) in enumerate(zip(lb, lo)) if x != y), min(len(lb), len(lo)))
        bad.append('text line %d: brae %r OpenFOAM %r' % (k, lb[k][:60] if k < len(lb) else None, lo[k][:60] if k < len(lo) else None))
    return worst, n, bad


def dat(path):
    head, rows = [], {}
    for l in open(path):
        if l.startswith('#'):
            head.append(l.rstrip('\n'))
            continue
        w = l.rstrip('\n').split('\t')
        if len(w) == 4:
            rows[(w[0].strip(), w[1])] = [float(x) for x in FLT.findall(w[2] + ' ' + w[3])]
    return head, rows


def cmp_dat(pb, po, t, bound):
    if not os.path.exists(pb) or not os.path.exists(po):
        return 0.0, 0, ['.dat: brae %s, OpenFOAM %s' % (os.path.exists(pb), os.path.exists(po))]
    hb, rb = dat(pb)
    ho, ro = dat(po)
    bad, worst, n = [], 0.0, 0
    if hb != ho:
        bad.append('.dat header brae %r OpenFOAM %r' % (hb, ho))
    kb = sorted(k for k in rb if k[0] == t)
    ko = sorted(k for k in ro if k[0] == t)
    if kb != ko:
        bad.append('.dat rows at %s: brae %s OpenFOAM %s' % (t, kb, ko))
    for k in ko:
        if k not in rb:
            continue
        a, b = rb[k], ro[k]
        scale = max(abs(y) for y in b) or 1.0
        e = max(abs(x - y) for x, y in zip(a, b)) / scale
        worst = max(worst, e)
        n += len(b)
        if e > bound or len(a) != len(b):
            bad.append('.dat %s: %.2e of the row scale' % (k[1], e))
    return worst, n, bad


def written(case, name):
    """the time directories holding <name>, and the .dat rows' times of postProcessing/<obj>/<start>"""
    ts = sorted((d for d in os.listdir(case) if re.match(r'^[-+0-9.eE]+$', d) and os.path.exists('%s/%s/%s' % (case, d, name))), key=float)
    return ts


what = sys.argv[1]
if what == 'stage':
    stage(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
elif what == 'field':
    worst, n, bad = cmp_field(sys.argv[2], sys.argv[3], float(sys.argv[4]))
    print('%.3e %d %s' % (worst, n, ' | '.join(bad[:3])))
elif what == 'values':
    # two fields' values alone, patch by patch: the largest difference relative to the larger field's largest magnitude
    fa, fb = field(sys.argv[2])[0], field(sys.argv[3])[0]
    vals = [c for f in (fa, fb) for t, v in f.values() if isinstance(v, list) for x in v for c in x]
    scale = max([abs(c) for c in vals] or [0.0]) or 1.0
    e = 0.0
    for p in fa:
        va, vb = fa[p][1], fb.get(p, (None, None))[1]
        if not isinstance(va, list) or not isinstance(vb, list):
            continue
        if len(va) == 1 and len(vb) > 1:
            va = va * len(vb)
        if len(vb) == 1 and len(va) > 1:
            vb = vb * len(va)
        e = max([e] + [abs(a - b) for x, y in zip(va, vb) for a, b in zip(x, y)])
    print('%.3e' % (e / scale))
elif what == 'dat':
    worst, n, bad = cmp_dat(sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]))
    print('%.3e %d %s' % (worst, n, ' | '.join(bad[:3])))
elif what == 'written':
    print(' '.join(written(sys.argv[2], sys.argv[3])))
elif what == 'rows':
    print(' '.join(sorted(set(k[0] for k in dat(sys.argv[2])[1]), key=float)))
PY
PYW="python3 -I -B $W/wss.py"
BOUND=1e-12
run_brae()   # run_brae <dir> [env...]: simpleFoam's cases by brae, pim's by brae_pimpleFoam
{
    local d=$1
    shift
    local bin=$BRAE
    case $d in */pim|*/pim-plain) bin=$PIMPLE ;; esac
    ( cd "$d" && env BRAE_SIMPLE_CASE_SOLVER=1 "$@" "$bin" -case . > log 2>&1; echo $? > rc )
}
oracle()   # oracle <brae dir> <OpenFOAM dir> <solver> <time>: OpenFOAM's objects on brae's fields at <time>
{
    rm -rf "$2"
    cp -r "$1" "$2"
    rm -rf "$2/postProcessing" "$2/$4/wallShearStress" "$2/$4/wB:wallShearStress"
    ( cd "$2" && "$3" -postProcess -time "$4" > log.post 2>&1; echo $? > rc.post )
}
mesh_pim()   # the pimpleFoam tutorial's mesh, by OpenFOAM's blockMesh
{
    rm -rf "$W/pim-src"
    cp -r "$TUT" "$W/pim-src"
    ( cd "$W/pim-src" && blockMesh > log.blockMesh 2>&1 ) || return 1
}
echo "== the same fields: brae's objects at the write, OpenFOAM's on brae's written fields"
mesh_pim || say "pim: OpenFOAM's blockMesh ran" FAIL
for c in sst ke cav pim
do
    case $c in
        sst) src=$ROOT/validation/pitzDailySST; solver=simpleFoam; t=3 ;;
        ke) src=$ROOT/validation/pitzDaily; solver=simpleFoam; t=3 ;;
        cav) src=$ROOT/validation/cav3d_cf; solver=simpleFoam; t=3 ;;
        pim) src=$W/pim-src; solver=pimpleFoam; t=0.0005 ;;
    esac
    [ -d "$src/constant/polyMesh" ] || { say "$c: no mesh at $src" FAIL; continue; }
    $PYW stage "$src" "$W/$c" $c objects
    $PYW stage "$src" "$W/$c-plain" $c none
    run_brae "$W/$c"
    run_brae "$W/$c-plain"
    [ "$(cat "$W/$c/rc")" = 0 ] || { say "$c: brae ran" FAIL; tail -n 3 "$W/$c/log"; continue; }
    oracle "$W/$c" "$W/$c-of" $solver $t
    [ "$(cat "$W/$c-of/rc.post")" = 0 ] || { say "$c: OpenFOAM's postProcess ran" FAIL; grep -m3 -A3 "FOAM FATAL" "$W/$c-of/log.post"; continue; }
    for f in wallShearStress wB:wallShearStress wP:wallShearStress
    do
        read -r worst n rest <<< "$($PYW field "$W/$c/$t/$f" "$W/$c-of/$t/$f" $BOUND)"
        if [ -z "$rest" ] && [ "$n" -gt 0 ]
        then
            say "$c: field $f at $t, $n values: worst $worst of the patch scale (bound $BOUND), types and text OpenFOAM's" ok
        else
            say "$c: field $f at $t, $n values, worst $worst: $rest" FAIL
        fi
    done
    read -r worst n rest <<< "$($PYW dat "$W/$c/postProcessing/wA/0/wallShearStress.dat" "$W/$c-of/postProcessing/wA/$t/wallShearStress.dat" $t $BOUND)"
    [ -z "$rest" ] && [ "$n" -gt 0 ] && say "$c: wA's .dat at $t, $n numbers: worst $worst of the row scale, header OpenFOAM's" ok \
        || say "$c: wA's .dat at $t, $n numbers, worst $worst: $rest" FAIL
    # premise: the walls carry a stress to compare (the largest value on a wall is not zero), and wB said its non-wall patch
    nz=$(grep -c -E '^\((-?[1-9]|-?0\.0*[1-9])' "$W/$c-of/$t/wallShearStress")
    [ "$nz" -gt 0 ] && say "$c: premise: OpenFOAM's field has $nz face values with a nonzero first component" ok \
        || say "$c: premise: OpenFOAM's field has no nonzero value: nothing to compare" FAIL
    e=$($PYW values "$W/$c-of/$t/wP:wallShearStress" "$W/$c-of/$t/wallShearStress")
    python3 -c "import sys; sys.exit(0 if float('$e') > 1e-6 else 1)" 2>/dev/null \
        && say "$c: premise: OpenFOAM's wP (one wall) is not its wA (every wall), $e of the field's scale apart" ok \
        || say "$c: premise: OpenFOAM's wP is its wA ($e): wP cannot tell one wall from all" FAIL
    if [ $c != cav ]
    then
        grep -F "functions/wB/patches" "$W/$c/log" | grep -qF "inlet" && grep -q "Requested wall shear stress on" "$W/$c-of/log.post" \
            && say "$c: wB's inlet left out and said, as OpenFOAM warns" ok || say "$c: wB's inlet not said, or OpenFOAM did not warn" FAIL
    fi
    noeff=ok
    for f in $(cd "$W/$c-plain/$t" && ls)
    do
        # the fields; uniform/ (the time's state, functionObjectProperties with the objects) is not the solution
        [ -f "$W/$c-plain/$t/$f" ] || continue
        cmp -s "$W/$c/$t/$f" "$W/$c-plain/$t/$f" || noeff="$f differs"
    done
    [ "$noeff" = ok ] && say "$c: the run's own fields at $t byte for byte a run without the objects" ok || say "$c: no effect: $noeff" FAIL
done
echo "== controls (must be red): sst"
for ctl in BRAE_CONTROL_FORCES_GRAD_CELL BRAE_CONTROL_WSS_NU_ONLY
do
    rm -rf "$W/ctl"
    cp -r "$W/sst" "$W/ctl"
    rm -rf "$W/ctl/postProcessing" "$W/ctl/1" "$W/ctl/2" "$W/ctl/3"
    run_brae "$W/ctl" "$ctl=1"
    grep -q "CONTROL $ctl" "$W/ctl/log" || say "control $ctl: injected (its line in the log)" FAIL
    read -r worst n rest <<< "$($PYW field "$W/ctl/3/wallShearStress" "$W/sst-of/3/wallShearStress" $BOUND)"
    [ -n "$rest" ] && say "control $ctl: red, worst $worst of the patch scale" ok || say "control $ctl: NOT red (worst $worst): the gate cannot see it" FAIL
done
ctl=BRAE_CONTROL_PATCHSET_PER_PATCH
rm -rf "$W/ctl"
cp -r "$W/sst" "$W/ctl"
rm -rf "$W/ctl/postProcessing" "$W/ctl/1" "$W/ctl/2" "$W/ctl/3"
run_brae "$W/ctl" "$ctl=1"
grep -q "CONTROL $ctl" "$W/ctl/log" || say "control $ctl: injected (its line in the log)" FAIL
read -r worst n rest <<< "$($PYW field "$W/ctl/3/wP:wallShearStress" "$W/sst-of/3/wP:wallShearStress" $BOUND)"
[ -n "$rest" ] && say "control $ctl: red on wP, worst $worst of the patch scale" ok || say "control $ctl: NOT red on wP (worst $worst): the gate cannot see it" FAIL
echo "== lifecycle: the default controls (every step), brae's writes at OpenFOAM's times (sst, 3 iterations, written at 3)"
$PYW stage "$ROOT/validation/pitzDailySST" "$W/life" sst lifecycle
cp -r "$W/life" "$W/life-of"
run_brae "$W/life"
( cd "$W/life-of" && simpleFoam > log 2>&1; echo $? > rc )
if [ "$(cat "$W/life/rc")" = 0 ] && [ "$(cat "$W/life-of/rc")" = 0 ]
then
    fb=$($PYW written "$W/life" wallShearStress)
    fo=$($PYW written "$W/life-of" wallShearStress)
    rb=$($PYW rows "$W/life/postProcessing/wC/0/wallShearStress.dat")
    ro=$($PYW rows "$W/life-of/postProcessing/wC/0/wallShearStress.dat")
    [ "$fb" = "$fo" ] && [ -n "$fo" ] && say "lifecycle: the field in [$fb], as OpenFOAM's run writes it" ok || say "lifecycle: the field in brae [$fb], OpenFOAM [$fo]" FAIL
    [ "$rb" = "$ro" ] && [ -n "$ro" ] && say "lifecycle: .dat rows at [$rb], as OpenFOAM's" ok || say "lifecycle: .dat rows brae [$rb], OpenFOAM [$ro]" FAIL
    read -r worst n rest <<< "$($PYW field "$W/life/2/wallShearStress" "$W/life-of/2/wallShearStress" 1e300)"
    [ -z "$rest" ] && say "lifecycle: the field written at 2 (no solver write there) has OpenFOAM's layout" ok || say "lifecycle: at 2: $rest" FAIL
else
    say "lifecycle: brae exit $(cat "$W/life/rc"), OpenFOAM exit $(cat "$W/life-of/rc")" FAIL
fi
echo "== refusal (sst)"
$PYW stage "$ROOT/validation/pitzDailySST" "$W/ref" sst refusal
run_brae "$W/ref"
[ "$(cat "$W/ref/rc")" = 0 ] && say "refusal: the run goes on past the object it does not run" ok || say "refusal: the run stopped (exit $(cat "$W/ref/rc"))" FAIL
if grep -F "functions/wR" "$W/ref/log" | grep -F "NOT run" | grep -qF "region fluid" && [ ! -d "$W/ref/postProcessing/wR" ] && [ ! -e "$W/ref/3/wallShearStress" ]
then
    say "refusal: region fluid named NOT run, no field, no file" ok
else
    say "refusal: region fluid not named NOT run, or something was written" FAIL
fi
[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
