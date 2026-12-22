#!/bin/bash
# brae's Function1 evaluator (function1_new.cuh, Function1Of in function1.cuh) against OpenFOAM's own Function1<Type>::New,
# value() and integrate() on every form makeFunction1s.C registers, scalar and vector, each with keys away from their
# defaults (tests/function1_forms/function1Dict). OpenFOAM's side is tools/evalFunction1/evalFunction1.H run inside a coded
# function object (`postProcess -time 0` on a one-cell mesh, the dynamic code compiled by OpenFOAM itself); brae's is
# test_function1_forms on the same dictionary.
#   GATE     every value and integral, each function's numbers relative to that function's own largest |number|, within
#            1e-14 (a few ulp: the two codes' compilers may fuse a multiply-add differently); every entry, value or
#            integral OpenFOAM stops on (an out-of-order table, an inline table beside a Coeffs dictionary, outOfBounds
#            error outside the table, integrate() of a sine, a ramp of a vector, none, functionObjectValue) refused by
#            brae too, and nothing else refused.
#   EXACT    the linear scalar tables' values bit for bit, and every scalar table built as the boundary readers'
#            Function1::table equal to the shared parser's to the bit (test_function1_forms); its control is the old
#            form v0 + (v1 - v0)*f (BRAE_CONTROL_FUNCTION1_TABLE_LERP=1), which must be named different
#   CONTROL  one key of every function changed (its `// perturb:` line): brae on that dictionary must leave OpenFOAM's
#            numbers for EVERY such function -- the key is read, not defaulted.
#   WRITE    the functions read from a file (the dictionary's `writes`: a table with a file, tableFile, csvFile), written
#            as a restart writes them, equal to OpenFOAM's Function1<Type>::writeData text byte for byte; written
#            inline as if they had no file (BRAE_CONTROL_FUNCTION1_WRITE_INLINE=1) they must differ. Read back, brae's
#            text gives OpenFOAM its own numbers and brae its own, to the bit, and each writes it again the same; the
#            control dictionary's text read back must move brae's numbers.
# What it does not claim: the boundary conditions that hold a Function1 (the bc_rows gates do), coded Function1 (its own
# test, coded_function1), functionObjectValue/Trigger (refused by name on both sides here only by accident of OpenFOAM
# having no registry: brae refuses them by name).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BUILD:-$ROOT/build}/test_function1_forms"
OFBASHRC=${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}
[ -x "$BIN" ]      || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: real OpenFOAM not available"; exit 77; }
W=${KEEP_W:-$(mktemp -d)}
[ -n "${KEEP_W:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
set --
set +u
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
for t in blockMesh postProcess; do
    command -v "$t" > /dev/null 2>&1 || { echo "SKIP: $t not on PATH"; exit 77; }
done

C="$W/case"
rm -rf "$C"
mkdir -p "$C/system" "$C/constant" "$C/0"
cp "$ROOT/tests/function1_forms/function1Dict" "$C/function1Dict"
cp "$ROOT/tests/function1_forms/f1table.dat" "$ROOT/tests/function1_forms/f1.csv" \
   "$ROOT/tests/function1_forms/f1merge.csv" "$C/constant/"
head='FoamFile { version 2.0; format ascii; class dictionary; object'
{
    echo "$head controlDict; }"
    echo "application postProcess; startFrom startTime; startTime 0; stopAt endTime; endTime 1; deltaT 1;"
    echo "writeControl timeStep; writeInterval 1; writeFormat ascii; writePrecision 17; timePrecision 6;"
    echo "runTimeModifiable false;"
    cat << DICT
functions
{
    evalFunction1
    {
        type            coded;
        libs            (utilityFunctionObjects);
        name            evalFunction1;
        codeOptions
        #{
            -I$ROOT/tools/evalFunction1
        #};
        codeInclude
        #{
            #include "evalFunction1.H"
            #include "IFstream.H"
            #include "OFstream.H"
        #};
        codeExecute
        #{
            static bool done = false;
            if (!done)
            {
                done = true;
                IFstream is(mesh().time().path()/"function1Dict");
                const dictionary top(is);
                OFstream os(mesh().time().path()/"of.txt");
                evalFunction1s(top, os);
                OFstream ws(mesh().time().path()/"of_write.txt");
                writeFunction1s(top, ws);
            }
            return true;
        #};
    }
}
DICT
} > "$C/system/controlDict"
{
    echo "$head fvSchemes; }"
    echo "ddtSchemes { default Euler; } gradSchemes { default Gauss linear; } divSchemes { default none; }"
    echo "laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; }"
    echo "snGradSchemes { default corrected; }"
} > "$C/system/fvSchemes"
{
    echo "$head fvSolution; }"
    echo "solvers {} PIMPLE {}"
} > "$C/system/fvSolution"
{
    echo "$head blockMeshDict; }"
    echo "vertices ((0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 1) (1 0 1) (1 1 1) (0 1 1));"
    echo "blocks (hex (0 1 2 3 4 5 6 7) (1 1 1) simpleGrading (1 1 1));"
    echo "boundary (walls { type wall; faces ((0 3 2 1) (4 5 6 7) (0 1 5 4) (2 3 7 6) (0 4 7 3) (1 2 6 5)); });"
} > "$C/system/blockMeshDict"

( cd "$C" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh"; tail -20 "$C/log.blockMesh"; exit 1; }
( cd "$C" && postProcess -time 0 > log.postProcess 2>&1 ) \
    || { echo "FAIL: postProcess"; tail -30 "$C/log.postProcess"; exit 1; }
[ -s "$C/of.txt" ] || { echo "FAIL: OpenFOAM wrote no results"; tail -30 "$C/log.postProcess"; exit 1; }
[ -s "$C/of_write.txt" ] || { echo "FAIL: OpenFOAM wrote no writeData"; tail -30 "$C/log.postProcess"; exit 1; }

"$BIN" "$C/function1Dict" "$C" "$C/brae.txt" "$C/brae_write.txt" 2> "$C/brae.err" \
    || { echo "FAIL: test_function1_forms"; tail "$C/brae.err"; exit 1; }
echo "  ok    fast path: every scalar table read as Function1::table gives the shared parser's bits"
# CONTROL of that identity: Function1::table in the form it had, v0 + (v1 - v0)*(t - t0)/(t1 - t0)
# (BRAE_CONTROL_FUNCTION1_TABLE_LERP=1). It must name a difference, or the fixture cannot tell the two forms apart.
BRAE_CONTROL_FUNCTION1_TABLE_LERP=1 "$BIN" "$C/function1Dict" "$C" "$C/brae_lerp.txt" 2> "$C/brae_lerp.err"
lerpRc=$?
nLerp=$(grep -c "^fast path .* at " "$C/brae_lerp.err")
if [ "$lerpRc" -ne 3 ] || [ "$nLerp" -lt 1 ]
then
    echo "FAIL: control BRAE_CONTROL_FUNCTION1_TABLE_LERP: exit $lerpRc, $nLerp differences named"
    tail -5 "$C/brae_lerp.err"
    exit 1
fi
echo "  ok    control fast path in the old form: $nLerp values differ ($(grep -m1 "^fast path .* at " "$C/brae_lerp.err"))"
# CONTROL of the out-of-order refusal (test_function1_forms exits 4 when Function1::table runs such a table): sorted as
# it was (BRAE_CONTROL_FUNCTION1_TABLE_SORT=1), it must run it
BRAE_CONTROL_FUNCTION1_TABLE_SORT=1 "$BIN" "$C/function1Dict" "$C" "$C/brae_sort.txt" 2> "$C/brae_sort.err"
sortRc=$?
if [ "$sortRc" -ne 4 ] || ! grep -q "ran an out-of-order table" "$C/brae_sort.err"
then
    echo "FAIL: control BRAE_CONTROL_FUNCTION1_TABLE_SORT: exit $sortRc"
    tail -5 "$C/brae_sort.err"
    exit 1
fi
echo "  ok    out-of-order table: Function1::table stops as TableBase.C:110-137 does; sorted (control) it runs: $(grep -m1 "ran an out-of-order" "$C/brae_sort.err")"

# the control dictionary: on every `// perturb: <old> -> <new>` line, the first <old> before the comment becomes <new>
python3 - "$C/function1Dict" "$C/function1Dict.control" << 'PY' || exit 1
import re, sys
src, dst = sys.argv[1], sys.argv[2]
out = []
names = []
current = None
for line in open(src):
    m = re.match(r'^    (\w+)\s*$', line)
    if m:
        current = m.group(1)
    p = line.find('// perturb:')
    if p >= 0 and current is not None:
        spec = line[p + len('// perturb:'):].strip()
        names.append((current, spec))
        if spec != 'none':
            old, new = [s.strip() for s in spec.split('->')]
            head = line[:p]
            if old not in head:
                sys.exit('control: %s: `%s` not on its line' % (current, old))
            line = head.replace(old, new, 1) + line[p:]
    out.append(line)
open(dst, 'w').write(''.join(out))
open(dst + '.names', 'w').write('\n'.join('%s %s' % (n, 'none' if s == 'none' else 'key') for n, s in names) + '\n')
PY
"$BIN" "$C/function1Dict.control" "$C" "$C/brae_control.txt" "$C/brae_control_write.txt" 2> "$C/brae_control.err" \
    || { echo "FAIL: test_function1_forms (control)"; tail "$C/brae_control.err"; exit 1; }

# WRITE: the functions the dictionary's `writes` names (the ones read from a file), as a restart writes them
# (Function1Of::write; OpenFOAM's Function1<Type>::writeData: Table.C:103-124, TableFile.C:75-89, CSV.C:243-272), byte
# for byte against OpenFOAM's text, then read back by both codes.
# CONTROL of the text: every table written inline as if it had no file name (BRAE_CONTROL_FUNCTION1_WRITE_INLINE=1);
# each written function must then differ from OpenFOAM's text.
BRAE_CONTROL_FUNCTION1_WRITE_INLINE=1 "$BIN" "$C/function1Dict" "$C" "$C/brae_inline.txt" "$C/brae_write_inline.txt" \
    2> "$C/brae_inline.err" || { echo "FAIL: test_function1_forms (write control)"; tail "$C/brae_inline.err"; exit 1; }
python3 - "$C" << 'WRITEPY' || exit 1
import re, sys
C = sys.argv[1]

def blocks(path):
    out = {}
    order = []
    cur = None
    for line in open(path).read().split('\n'):
        if cur is None:
            m = re.match(r'^F1W (\S+)$', line)
            if m:
                cur = m.group(1)
                order.append(cur)
                out[cur] = []
            continue
        if line == 'F1W end':
            out[cur] = '\n'.join(out[cur]) + '\n'
            cur = None
            continue
        out[cur].append(line)
    return out, order

of, names = blocks(C + '/of_write.txt')
br, _ = blocks(C + '/brae_write.txt')
inl, _ = blocks(C + '/brae_write_inline.txt')
ctl, _ = blocks(C + '/brae_control_write.txt')
fails = []
if not names:
    fails.append('OpenFOAM wrote no function')
for n in names:
    if 'construct error' in of[n]:
        fails.append('write %s: OpenFOAM stops on it' % n)
        continue
    same = br.get(n) == of[n]
    print('  %-5s write %-20s %s' % ('ok' if same else 'FAIL', n, 'byte for byte' if same else 'differs'))
    if not same:
        fails.append('write %s:\n--- OpenFOAM\n%s--- brae\n%s' % (n, of[n], br.get(n)))
    if inl.get(n) == of[n]:
        fails.append('control write %s: written inline it still matches OpenFOAM\'s text' % n)
    else:
        print('  ok    control write %-12s inline differs from OpenFOAM\'s text' % n)

# the written text read back: each written function's entry replaced by brae's text (its key is `f`)
src = open(C + '/function1Dict').read()
head = src[:src.index('\nfunctions') + 1]

def reread(textOf, path):
    body = []
    for n in names:
        m = re.search(r'^    %s\s*\n    \{\s*\n\s*valueType\s+(\w+);' % re.escape(n), src, re.M)
        if not m:
            sys.exit('FAIL: no valueType for %s' % n)
        text = textOf.get(n) or ''
        lines = ''.join('        ' + l + '\n' for l in text.rstrip('\n').split('\n'))
        body.append('    %s\n    {\n        valueType %s;\n%s    }\n' % (n, m.group(1), lines))
    open(path, 'w').write(head + 'functions\n{\n' + ''.join(body) + '}\n')

reread(br, C + '/function1Dict.reread')
reread(ctl, C + '/function1Dict.reread.control')
if fails:
    for f in fails:
        print('FAIL:', f)
    sys.exit(1)
WRITEPY
R="$W/reread"
rm -rf "$R"
cp -r "$C" "$R"
cp "$C/function1Dict.reread" "$R/function1Dict"
rm -f "$R/of.txt" "$R/of_write.txt"
( cd "$R" && postProcess -time 0 > log.postProcess.reread 2>&1 ) \
    || { echo "FAIL: postProcess (re-read)"; tail -30 "$R/log.postProcess.reread"; exit 1; }
"$BIN" "$C/function1Dict.reread" "$C" "$C/brae_reread.txt" "$C/brae_reread_write.txt" 2> "$C/brae_reread.err" \
    || { echo "FAIL: test_function1_forms (re-read)"; tail "$C/brae_reread.err"; exit 1; }
"$BIN" "$C/function1Dict.reread.control" "$C" "$C/brae_reread_control.txt" 2> "$C/brae_reread_control.err" \
    || { echo "FAIL: test_function1_forms (re-read control)"; tail "$C/brae_reread_control.err"; exit 1; }
# RE-READ: brae's text read back by OpenFOAM gives OpenFOAM's own values and integrals, read back by brae gives brae's,
# both to the bit, and each code writes it again as the same text. CONTROL: the text brae writes from the control
# dictionary (one key of each function changed) read back must move brae's numbers: the read-back sees the written keys.
python3 - "$C" "$R" << 'REREADPY' || exit 1
import sys
C, R = sys.argv[1], sys.argv[2]

def load(path, name):
    res = {}
    for line in open(path):
        t = line.split()
        if len(t) < 3 or t[0] != 'F1' or t[1] != name:
            continue
        nk = 0 if t[2] == 'construct' else (1 if t[2] == 'value' else 2)
        res[tuple(t[2:3 + nk])] = t[3 + nk:]
    return res

names = [l.split()[1] for l in open(C + '/of_write.txt') if l.startswith('F1W ') and l.strip() != 'F1W end']
fails = []
for tag, a, b in (('OpenFOAM', C + '/of.txt', R + '/of.txt'), ('brae', C + '/brae.txt', C + '/brae_reread.txt')):
    for n in names:
        x = load(a, n)
        y = load(b, n)
        same = bool(x) and x == y
        print('  %-5s re-read by %-9s %-20s %d results %s'
              % ('ok' if same else 'FAIL', tag, n, len(x), 'to the bit' if same else 'differ'))
        if not same:
            diff = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))[:3]
            fails.append('re-read by %s %s: %s' % (tag, n, [(k, x.get(k), y.get(k)) for k in diff]))
first = open(C + '/brae_write.txt').read()
for tag, path in (('brae', C + '/brae_reread_write.txt'), ('OpenFOAM', R + '/of_write.txt')):
    same = open(path).read() == first
    print('  %-5s written again by %-9s the same text' % ('ok' if same else 'FAIL', tag))
    if not same:
        fails.append('%s writes the read-back functions differently' % tag)
for n in names:
    moved = load(C + '/brae.txt', n) != load(C + '/brae_reread_control.txt', n)
    print('  %-5s control re-read %-20s %s' % ('ok' if moved else 'FAIL', n, 'moved' if moved else 'did not move'))
    if not moved:
        fails.append('control re-read %s: the changed key, written and read back, did not move brae' % n)
if fails:
    for f in fails:
        print('FAIL:', f)
    sys.exit(1)
REREADPY

python3 - "$C" << 'PY'
import math, sys
C = sys.argv[1]
BOUND = 1e-14

def load(path):
    res = {}
    for line in open(path):
        t = line.split()
        if not t or t[0] != 'F1':
            continue
        name, kind = t[1], t[2]
        if kind == 'construct':
            res[(name, 'construct')] = 'error'
            continue
        nk = 1 if kind == 'value' else 2
        key = (name, kind) + tuple(t[3:3 + nk])
        rest = t[3 + nk:]
        res[key] = 'error' if rest == ['error'] else [float(x) for x in rest]
    return res

of = load(C + '/of.txt')
br = load(C + '/brae.txt')
ctl = load(C + '/brae_control.txt')
marks = dict(l.split() for l in open(C + '/function1Dict.control.names') if l.strip())
fails = []
names = sorted(set(k[0] for k in of))
# a form brae refuses by name at construction (functionObjectValue: out of scope) where OpenFOAM constructs it and
# refuses every value(): both refuse, at different calls. Held to OpenFOAM refusing all of its results (below).
for n in names:
    if marks.get(n) == 'none' and br.get((n, 'construct')) == 'error' \
            and all(v == 'error' for k, v in of.items() if k[0] == n):
        for k in [k for k in of if k[0] == n]:
            br[k] = 'error'
        if (n, 'construct') not in of:
            del br[(n, 'construct')]
if set(of) != set(br):
    fails.append('result sets differ: only OpenFOAM %s, only brae %s'
                 % (sorted(set(of) - set(br))[:5], sorted(set(br) - set(of))[:5]))

def scaleOf(res, name):
    s = 0.0
    for k, v in res.items():
        if k[0] == name and v != 'error':
            for x in v:
                if math.isfinite(x):
                    s = max(s, abs(x))
    return s if s > 0 else 1.0

def gap(a, b, name, res):
    s = scaleOf(res, name)
    worst = 0.0
    for k, va in a.items():
        if k[0] != name or k not in b:
            continue
        vb = b[k]
        if (va == 'error') != (vb == 'error'):
            return math.inf
        if va == 'error':
            continue
        for x, y in zip(va, vb):
            if math.isnan(x) or math.isnan(y):
                if not (math.isnan(x) and math.isnan(y)):
                    return math.inf
                continue
            if math.isinf(x) or math.isinf(y):
                if x != y:
                    return math.inf
                continue
            worst = max(worst, abs(x - y)/s)
    return worst

# EXACT: the linear scalar tables' values bit for bit (%.17g round-trips a double). TableBase::value sums w0*v0 and then
# w1*v1 in one fused multiply-add in OpenFOAM's binary (tableInline at 0.3: 2.2000000000000002 fused, 2.1999999999999997
# unfused); tableInlineDecimals is where the readers' old form v0 + (v1 - v0)*f differs from it. Not the spline tables,
# the vector tables or any integral: their arithmetic is held to BOUND only.
# (tableInlinePlusCoeffs is not here: OpenFOAM stops on that entry, an inline table beside a Coeffs dictionary)
EXACT = ['tableInline', 'tableInlineDecimals', 'tableSized', 'tableErrorBounds', 'tableDict', 'tableFileDict',
         'tableFileType', 'csvScalar']
for n in EXACT:
    ks = [k for k in of if k[0] == n and k[1] == 'value' and of[k] != 'error']
    if not ks:
        fails.append('exact %s: OpenFOAM printed no value' % n)
        continue
    diff = [k for k in ks if br.get(k) != of[k]]
    print('  %-5s exact %-22s %d of %d values bit for bit' % ('ok' if not diff else 'FAIL', n, len(ks) - len(diff), len(ks)))
    if diff:
        fails.append('exact %s: at %s brae %s, OpenFOAM %s' % (n, diff[0][2], br.get(diff[0]), of[diff[0]]))

nErr = sum(1 for v in of.values() if v == 'error')
nNum = sum(1 for v in of.values() if v != 'error')
print('  OpenFOAM: %d functions, %d numeric results, %d refusals' % (len(names), nNum, nErr))
for n in names:
    g = gap(of, br, n, of)
    errs = sum(1 for k, v in of.items() if k[0] == n and v == 'error')
    status = 'ok' if g <= BOUND else 'FAIL'
    print('  %-5s %-28s gate %.3e  (OpenFOAM refuses %d of its results)' % (status, n, g, errs))
    if g > BOUND:
        bad = [k for k in of if k[0] == n and k in br and (of[k] == 'error') != (br[k] == 'error')]
        fails.append('%s: gate %.3e%s' % (n, g, (' (refusal differs at %s)' % (bad[:3],)) if bad else ''))
for n in names:
    if n not in marks:
        fails.append('%s has no perturb line' % n)
        continue
    if marks[n] == 'none':
        allErr = all(v == 'error' for k, v in of.items() if k[0] == n and k[1] != 'construct') \
                 and of.get((n, 'construct')) == 'error' or all(v == 'error' for k, v in of.items() if k[0] == n)
        if not allErr:
            fails.append('%s: perturb none but OpenFOAM does not refuse it' % n)
        continue
    g = gap(of, ctl, n, of)
    status = 'ok' if g > 1e3*BOUND else 'FAIL'
    print('  %-5s control %-20s %.3e off OpenFOAM' % (status, n, g))
    if g <= 1e3*BOUND:
        fails.append('control %s: %.3e, the changed key did not move brae' % (n, g))
if fails:
    for f in fails:
        print('FAIL:', f)
    sys.exit(1)
print('PASS: %d Function1 forms within %.0e of OpenFOAM, every refusal OpenFOAM\'s, every control off' % (len(names), BOUND))
PY
