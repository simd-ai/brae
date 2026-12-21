#!/usr/bin/env python3
"""linearUpwind on simpleFoam's transported turbulence fields -- k, epsilon, omega, nuTilda and kOmegaSSTLM's ReThetat
and gammaInt -- honoured as the case names it, every written iteration against serial OpenFOAM v2412, from cold.

    simple_scalar_linearupwind_vs_openfoam.py

The legacy simpleFoam driver ran `div(phi,k|epsilon|omega) ... linearUpwind` as upwind under a WARNING, a guard
against a cold-start NaN on pitzDaily kOmegaSST "where OpenFOAM converges" (gpuSimpleFoam.cu), and kOmegaSSTLM's two
transition scalars upwind whatever they named, with nothing said. It honours the case's schemes now (the user's
decision of 2026-12-21). What the guard was written against, measured on the stock pitzDaily with linearUpwind on both
scalars and the solves below:
  - brae follows OpenFOAM iteration by iteration on kEpsilon, RNGkEpsilon, realizableKE and kOmegaSST, and INTO
    OpenFOAM's own blow-up where it has one: kEpsilon at iteration 17 (`bounding epsilon, min: -4.4769386e+21` in
    both), RNGkEpsilon at 152.
  - kOmegaSST does not settle in OpenFOAM either (omega bounded most iterations, residuals at ~1e-3): OpenFOAM against
    itself with p's tolerance 1e-14 for 1e-13 is 1.6e-12 apart at iteration 175, 2.6e-08 at 200 and 7.1e-03 at 300,
    brae against OpenFOAM 4.1e-12, 6.8e-08 and 3.8e-03. So the SST arm stops at 150.
  - the NaN itself was Foam::bound's average counting a 2-D mesh's empty faces, fixed in boundField (kEpsilon.cu) and
    gated by simple_linearupwind_turbulence_vs_openfoam.sh.

Every arm runs both codes tight -- p GAMG to 1e-13, the rest GaussSeidel to 1e-13, relTol 0, no residualControl -- in
OpenFOAM's sweep order (BRAE_SIMPLE_CASE_SOLVER=1) unless it says `default path`. Fields at writePrecision 17. GATE is
every field's internal and nonuniform patch values within BOUND (relative L2) at every written iteration, and every
initial residual within RESIDUAL (brae prints six figures).

  rke        realizableKE, 200 iterations. MEASURED 1.2e-11, residuals 4.2e-06.
  rke default path, colour-ordered sweeps (the simpleFoam colour rule), 100 iterations. MEASURED 1.6e-10.
  rke upwind CONTROL brae with k and epsilon `bounded Gauss upwind` is more than CONTROL_FACTOR x BOUND from
             OpenFOAM's linearUpwind (MEASURED 1.1e-01): the fixture tells the two schemes apart.
  rke fail-proof  BRAE_CONTROL_SIMPLE_SCALAR_LU_AS_UPWIND=1 (the release's upwind under the case's linearUpwind) is
             NOT within BOUND (MEASURED 1.1e-01): the gate above can fail.
  sst        kOmegaSST, 150 iterations. MEASURED 2.0e-11.
  rng        RNGkEpsilon, 125 iterations. MEASURED 3.5e-11.
  ke         kEpsilon, 17 iterations: fields to iteration KE_FIELDS_TO (MEASURED 1.2e-11), residuals to 16; PREMISE OpenFOAM's iteration 17
             bounds epsilon below -1e20 (its own blow-up); GATE brae's iteration-17 `bounding epsilon` minimum within
             KE_BLOWUP of OpenFOAM's (MEASURED -4.476938651432224e+21 and -4.4769386579043098e+21). The fields stop
             at 14 because the blow-up starts at 15: OpenFOAM against itself (p's tolerance 1e-14 for 1e-13) is
             4.0e-12 apart at 14 and 7.0e-03 at 15 (nut on the outlet), brae against OpenFOAM 1.2e-11 and 7.5e-03.
  named      realizableKE with `linearUpwind limited`, `limited cellLimited Gauss linear 1` (rotorDisk's form), 200
             iterations. MEASURED 1.2e-11. PREMISE OpenFOAM's named-limited run differs from OpenFOAM's plain one
             (arm rke) by more than CONTROL_FACTOR x BOUND at 200 (MEASURED 7.0e-02).
  lsq        realizableKE with `linearUpwind ls`, `ls leastSquares`, 200 iterations. MEASURED 4.8e-10. PREMISE as
             above against arm rke (MEASURED 2.3e-01).
  skew       kOmegaSST on pitzDaily sheared by SKEW_DEG degrees (non-orthogonality up to SKEW_NONORTH), SKEW_END
             iterations. MEASURED 5.7e-11.
  cyclic     kOmegaSST and realizableKE on pitzDaily cut by a cyclic baffle at x = 0.0498 (topoSet + createBaffles):
             flow and both scalars' gradients cross the interface. MEASURED realizableKE 6.6e-12 over 200 iterations,
             kOmegaSST 3.4e-12 at every 10th iteration to CYC_SST_TO. Two gaps here are not linearUpwind's and are outside this gate; both
             are there with upwind on both scalars:
               - the epsilon and omega initial residuals differ by ~2e-03 from iteration 1 while the fields agree
                 (upwind: 0.218477 against 0.21831; without the baffle both codes print 0.218311). OpenFOAM's
                 setValues on a wall-function cell zeroes its own side's coupled coefficients only (fvMatrix.C:293-303),
                 which leaves its normFactor another sum. So those two residuals are printed, not asserted.
               - at iteration 81 of kOmegaSST, bound() fires on k in cell 610, a wall cell on the baffle, and brae's
                 bounded value there is 19 % from OpenFOAM's while every other cell agrees to 1e-11: OpenFOAM's
                 fvc::average(max(k, kMin)) takes the coupled face, interpolated across the interface (bound.C:48-56,
                 surfaceInterpolationScheme.C:186-190), and boundField's average has no coupled face in it. OpenFOAM
                 against itself (p's tolerance 1e-14) is 1.1e-12 apart at 80 and 3.4e-11 at 90. So the arm stops at
                 CYC_SST_TO.
  sa         airFoil2D, SpalartAllmaras, nuTilda `bounded Gauss linearUpwind grad(nuTilda)` (honoured on the release
             too), 50 iterations. MEASURED 2.9e-10. CONTROL nuTilda upwind is more than CONTROL_FACTOR x BOUND from
             it (MEASURED 6.5e-01).
  t3a        validation/T3A, kOmegaSSTLM, the tutorial's schemes (`bounded Gauss linearUpwind grad` on k, omega,
             ReThetat and gammaInt), T3A_END iterations, held to T3A_BOUND and not BOUND: this driver's kOmegaSSTLM is
             1.5e-08 from OpenFOAM by iteration 5 whatever the scalars' schemes (1.6e-08 with the two transition
             scalars upwind in both codes, 2.7e-08 on ReThetat with k and omega upwind too), where OpenFOAM against
             itself (p's tolerance 1e-14 for 1e-13) is 1.6e-12 -- a gap of the transition closure, not of the scheme,
             and outside this gate. MEASURED 1.5e-08. FAIL-PROOF BRAE_CONTROL_LM_SCALARS_UPWIND=1 (the
             release's upwind on the two) is NOT within T3A_BOUND (MEASURED 1.4e-02). REFUSAL ReThetat upwind beside
             gammaInt's linearUpwind stops at start-up naming both entries.
  refusal    kOmegaSST, k's linearUpwind naming `lim` = `cellMDLimited Gauss linear 1`, `faceLimited Gauss linear 1`
             or `Gauss pointLinear`, gradients the closures do not compute: brae stops at start-up and names the entry.
             CONTROL under BRAE_CONTROL_TURB_LU_GRAD_UNREFUSED=1 (unchecked, as before) the cellMDLimited case runs,
             and is NOT within BOUND of OpenFOAM's (MEASURED 1.7e-02 at 5): the refusal holds back a wrong answer.

What it does not claim: a converged-state comparison on the default path's loose solves. Two OpenFOAM runs of kEpsilon
whose solves differ in the p solver, GAMG or PCG, land 6.8e-03 apart, and one of them diverges at iteration 23; on
pitzDaily refined twelvefold (1.76M cells) OpenFOAM's own kOmegaSST from cold stays bounded with the tutorial's solves
and blows up within 10 iterations with GaussSeidel for symGaussSeidel or relTol 0.05 on p, and from upwind's
iteration-300 state it blows up with linearUpwind (omega to 1.5e+22 by iteration 7, brae in OpenFOAM's order 1.5e+22).

Exit 0 when every assertion passes, 1 when one fails, 77 when brae, OpenFOAM or a GPU is not available.
"""
import concurrent.futures
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BRAE = os.environ.get('BRAE_BIN', os.path.join(ROOT, 'build', 'brae'))
OFBASHRC = os.environ.get('OFBASHRC', '/usr/lib/openfoam/openfoam2412/etc/bashrc')

BOUND = 1e-9
RESIDUAL = 2e-5
CONTROL_FACTOR = 1e3
KE_BLOWUP = 1e-6
SKEW_DEG = 15
SKEW_NONORTH = 20.7
SKEW_END = 100
CYCLIC_X = 0.05
KE_FIELDS_TO = 14
CYC_SST_TO = 80
T3A_END = 60
T3A_BOUND = 5e-8
LU_AS_UPWIND = 'BRAE_CONTROL_SIMPLE_SCALAR_LU_AS_UPWIND'
LU_GRAD_UNREFUSED = 'BRAE_CONTROL_TURB_LU_GRAD_UNREFUSED'
LM_SCALARS_UPWIND = 'BRAE_CONTROL_LM_SCALARS_UPWIND'
OF_ORDER = {'BRAE_SIMPLE_CASE_SOLVER': '1'}

failures = 0


def say(what, ok, figure=''):
    global failures
    print('  %-96s %s%s' % (what, 'ok' if ok else 'FAIL', ('  ' + figure) if figure else ''), flush=True)
    if not ok:
        failures += 1


def foam(case, *commands):
    """the OpenFOAM commands in the case, each logged to log.<command>; True when every one exits 0"""
    script = 'set +u; source "%s" > /dev/null 2>&1; cd "%s" && %s' % (
        OFBASHRC, case, ' && '.join('%s > log.%s 2>&1 < /dev/null' % (c, c.split()[0]) for c in commands))
    return subprocess.run(['bash', '-c', script]).returncode == 0


def brae(case, env):
    e = {k: v for k, v in os.environ.items() if not k.startswith('BRAE_')}
    e['BRAE_AMG_CACHE'] = '0'
    e.update(env)
    with open(os.path.join(case, 'log.brae'), 'w') as log:
        r = subprocess.run([BRAE, '-case', '.'], cwd=case, env=e, stdout=log, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL)
    return r.returncode


def tutorials():
    for v in ('BRAE_OF_TUTORIALS', 'FOAM_TUTORIALS'):
        if os.environ.get(v):
            return os.environ[v]
    r = subprocess.run(['bash', '-c', 'set +u; source "%s" > /dev/null 2>&1; echo "$FOAM_TUTORIALS"' % OFBASHRC],
                       capture_output=True, text=True)
    return r.stdout.strip()


def block(s, name):
    m = re.search(r'\n%s\s*\{' % re.escape(name), s)
    assert m, name
    i = m.end()
    depth = 1
    while depth:
        depth += {'{': 1, '}': -1}.get(s[i], 0)
        i += 1
    return m.start(), m.end(), i


def set_block(s, name, body):
    a, _, e = block(s, name)
    return s[:a] + '\n%s\n{\n%s\n}' % (name, body) + s[e:]


def set_entries(s, name, entries):
    """`<key> <value>;` in dictionary `name`, replaced where the key is, added where it is not"""
    _, b, e = block(s, name)
    d = s[b:e - 1]
    for key, val in entries:
        pat = r'(?m)^\s*%s\s+[^;]*;' % re.escape(key)
        if re.search(pat, d):
            d = re.sub(pat, lambda m: '    %s %s;' % (key, val), d)
        else:
            d += '\n    %s %s;\n' % (key, val)
    return set_block(s, name, d)


def edit(path, fn):
    s = open(path).read()
    open(path, 'w').write(fn(s))


SOLVERS = '''    p { solver GAMG; smoother GaussSeidel; tolerance 1e-13; relTol 0; maxIter 5000; }
    Phi { $p; }
    "(U|k|omega|epsilon|nuTilda|ReThetat|gammaInt)" { solver smoothSolver; smoother GaussSeidel; nSweeps 1; tolerance 1e-13; relTol 0; maxIter 5000; }'''


def stage(dst, base, model=None, div=(), grad=(), end=1, write=1):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    for d in ('constant', 'system'):
        shutil.copytree(os.path.join(base, d), os.path.join(dst, d))
    zero = os.path.join(base, '0')
    shutil.copytree(zero if os.path.isdir(zero) else zero + '.orig', os.path.join(dst, '0'))
    for f in os.listdir(os.path.join(dst, 'constant', 'polyMesh')):
        if f.startswith('.brae'):
            os.remove(os.path.join(dst, 'constant', 'polyMesh', f))
    sch = os.path.join(dst, 'system', 'fvSchemes')
    edit(sch, lambda s: set_entries(s, 'divSchemes', [('div(phi,%s)' % f, v) for f, v in div]))
    if grad:
        edit(sch, lambda s: set_entries(s, 'gradSchemes', list(grad)))

    def solution(s):
        s = set_block(s, 'solvers', SOLVERS)
        return re.sub(r'residualControl\s*\{[^}]*\}', 'residualControl\n    {\n    }', s)
    edit(os.path.join(dst, 'system', 'fvSolution'), solution)

    def control(s):
        for k, v in (('startFrom', 'startTime'), ('startTime', '0'), ('endTime', str(end)), ('writeInterval', str(write)),
                     ('writeFormat', 'ascii'), ('writePrecision', '17')):
            s, n = re.subn(r'(?m)^(\s*)%s\s+[^;]*;' % k, lambda m: '%s%s %s;' % (m.group(1), k, v), s)
            if n == 0:
                s += '\n%s %s;\n' % (k, v)
        s = re.sub(r'\nlibs\s[^;]*;', '\n', s)
        if re.search(r'\nfunctions\s*\{', s):
            s = set_block(s, 'functions', '')
        return s
    edit(os.path.join(dst, 'system', 'controlDict'), control)
    if model:
        edit(os.path.join(dst, 'constant', 'turbulenceProperties'),
             lambda s: re.sub(r'(?m)^(\s*)(RASModel|model)(\s+)\w+;', lambda m: m.group(1) + m.group(2) + m.group(3)
                              + model + ';', s, count=1))
    return dst


def lu(*fields):
    return [(f, 'bounded Gauss linearUpwind grad(%s)' % f) for f in fields]


def upwind(*fields):
    return [(f, 'bounded Gauss upwind') for f in fields]


def parse_list(b, nc):
    return np.array(b.replace('(', ' ').replace(')', ' ').split(), dtype=float).reshape(-1, nc)


def read_field(fn):
    """{'internal' or 'patch:<name>': array} of a written field: its internal values and every nonuniform patch value"""
    s = open(fn, errors='replace').read()
    nc = 3 if 'volVectorField' in s[:2000] else 1
    out = {}
    m = re.search(r'internalField\s+nonuniform\s+List<(scalar|vector)>\s*\n?(\d+)\s*\n?\(', s)
    if m:
        b = s[m.end():]
        out['internal'] = parse_list(b[:b.index('\n)')], nc)
    bf = s.find('boundaryField')
    for pm in re.finditer(r'\n    (\S+)\s*\n    \{(.*?)\n    \}', s[bf:], re.S):
        vm = re.search(r'\bvalue\s+nonuniform\s+List<(scalar|vector)>\s*\n?(\d+)\s*\n?\(', pm.group(2))
        if vm:
            rest = pm.group(2)[vm.end():]
            out['patch:' + pm.group(1)] = parse_list(rest[:rest.index('\n)')], nc)
    return out


def compare(of, br, fields, times):
    """the largest relative L2 difference over the fields' internal and patch values at the times, and where"""
    worst, where = 0.0, ''
    for t in times:
        for f in fields:
            a = os.path.join(of, str(t), f)
            b = os.path.join(br, str(t), f)
            if not (os.path.exists(a) and os.path.exists(b)):
                return math.inf, 'no %s at %s in %s' % (f, t, b if os.path.exists(a) else a)
            x, y = read_field(a), read_field(b)
            for part in x:
                if part not in y:
                    return math.inf, '%s %s missing at %s' % (f, part, t)
                n = np.linalg.norm(x[part])
                e = np.linalg.norm(y[part] - x[part]) / n if n > 0 else np.linalg.norm(y[part])
                if not e <= worst:
                    worst, where = e, '%s %s at %s' % (f, part, t)
    return worst, where


def residuals(log):
    # a warning on stderr can land inside a stdout line in the one log ("Initial resbrae WARNING: kOmegaSSTLM lambda
    # iterations (11) exceed maxLambdaIter (10)\nidual = 0.106375", T3A iteration 28): taken out before the parse
    text = re.sub(r'brae WARNING:[^\n]*\n', '', open(log, errors='replace').read())
    out = []
    for blk in re.split(r'\nTime = ', text)[1:]:
        out.append(dict((f, float(v)) for f, v in
                        re.findall(r'Solving for (\w+), Initial residual = ([-0-9.eE+naninf]+)', blk)))
    return out


def residual_gap(of, br, last, only=None):
    a, b = residuals(os.path.join(of, 'log.simpleFoam')), residuals(os.path.join(br, 'log.brae'))
    if len(a) < last or len(b) < last:
        return math.inf, 'iterations %d and %d of %d' % (len(a), len(b), last)
    worst, where = 0.0, ''
    for i in range(last):
        for f, v in a[i].items():
            if only is not None and f not in only:
                continue
            g = abs(b[i].get(f, math.inf) - v) / max(abs(v), 1e-300)
            if not g <= worst:
                worst, where = g, '%s at %d' % (f, i + 1)
    return worst, where


def bounding_min(log, field, iteration):
    """the minimum the iteration's `bounding <field>` line prints, None when it prints none"""
    blocks = re.split(r'\nTime = ', open(log, errors='replace').read())[1:]
    if len(blocks) < iteration:
        return None
    m = re.search(r'bounding %s, min: ([-0-9.eE+]+)' % field, blocks[iteration - 1])
    return float(m.group(1)) if m else None


def gate(name, of, br, fields, times, residual_to=None, residual_only=None, bound=BOUND):
    d, where = compare(of, br, fields, times)
    say('%s: GATE every field and patch within %g of OpenFOAM at iterations %s..%s' % (name, bound, times[0], times[-1]),
        d <= bound, 'MEASURED %.3e (%s)' % (d, where))
    if residual_to:
        r, rwhere = residual_gap(of, br, residual_to, residual_only)
        say('%s: GATE %s initial residual within %g of OpenFOAM to iteration %d'
            % (name, 'every' if residual_only is None else '/'.join(residual_only) + "'s", RESIDUAL, residual_to),
            r <= RESIDUAL, 'MEASURED %.3e (%s)' % (r, rwhere))


def residual_note(name, of, br, last, fields):
    """printed, not asserted: a gap that is not this gate's, measured where the gate stands"""
    r, where = residual_gap(of, br, last, fields)
    print('  %-96s %s' % ('%s: NOTE %s initial residual against OpenFOAM to iteration %d (not gated, see the header)'
                          % (name, '/'.join(fields), last), 'MEASURED %.3e (%s)' % (r, where)), flush=True)


def apart(name, what, of, br, fields, times):
    d, where = compare(of, br, fields, times)
    say('%s: %s more than %g from OpenFOAM' % (name, what, CONTROL_FACTOR * BOUND), d > CONTROL_FACTOR * BOUND,
        'MEASURED %.3e (%s)' % (d, where))


def not_within(name, what, of, br, fields, times):
    d, where = compare(of, br, fields, times)
    say('%s: %s is NOT within %g of OpenFOAM' % (name, what, BOUND), d > BOUND,
        'MEASURED %.3e (%s)' % (d, where))


def shear(case, deg):
    p = os.path.join(case, 'constant', 'polyMesh', 'points')
    s = open(p).read()
    m = re.search(r'\n(\d+)\s*\n\(\n', s)
    end = s.index('\n)', m.end())
    t = math.tan(math.radians(deg))
    pts = []
    for line in s[m.end():end].split('\n'):
        x, y, z = (float(v) for v in line.strip().strip('()').split())
        pts.append('(%.12g %.12g %.12g)' % (x + t * y, y, z))
    assert len(pts) == int(m.group(1))
    open(p, 'w').write(s[:m.end()] + '\n'.join(pts) + s[end:])


def cyclic_baffle(case):
    """a cyclic pair across the channel on the face plane nearest x = CYCLIC_X, the same faces OpenFOAM's
    createBaffles turns into cyclic patches"""
    s = open(os.path.join(case, 'constant', 'polyMesh', 'points')).read()
    xs = sorted(set(float(v) for v in re.findall(r'\n\(([-0-9.eE+]+) ', s)))
    x = min(xs, key=lambda v: abs(v - CYCLIC_X))
    open(os.path.join(case, 'system', 'topoSetDict'), 'w').write(
        'FoamFile { version 2.0; format ascii; class dictionary; object topoSetDict; }\nactions\n(\n'
        '    { name cyc; type faceSet; action new; source boxToFace; box (%.12g -1 -1) (%.12g 1 1); }\n'
        '    { name cyc; type faceZoneSet; action new; source setToFaceZone; faceSet cyc; }\n);\n' % (x - 1e-7, x + 1e-7))
    open(os.path.join(case, 'system', 'createBafflesDict'), 'w').write(
        'FoamFile { version 2.0; format ascii; class dictionary; object createBafflesDict; }\ninternalFacesOnly true;\n'
        'baffles { cyc { type faceZone; zoneName cyc; patchPairs { type cyclic; } } }\n')
    ok = foam(case, 'topoSet', 'createBaffles -overwrite')
    shutil.rmtree(os.path.join(case, 'constant', 'polyMesh', 'sets'), ignore_errors=True)
    return ok


def main():
    if not os.access(BRAE, os.X_OK):
        print('SKIP: no brae at %s' % BRAE)
        return 77
    if not os.path.exists(OFBASHRC):
        print('SKIP: real OpenFOAM not available')
        return 77
    if shutil.which('nvidia-smi') is None:
        print('SKIP: no GPU')
        return 77
    tut = os.path.join(tutorials(), 'incompressible', 'simpleFoam', 'pitzDaily')
    if not os.path.isdir(tut):
        print('SKIP: no OpenFOAM tutorial at %s' % tut)
        return 77
    keep = os.environ.get('KEEP_W')
    W = keep or tempfile.mkdtemp(prefix='simple_scalar_linearupwind_')
    if keep:
        shutil.rmtree(W, ignore_errors=True)
        os.makedirs(W)
    print('== linearUpwind on k, epsilon, omega and nuTilda against OpenFOAM, bound %g, in %s' % (BOUND, W))

    # the bases: the stock pitzDaily meshed by OpenFOAM, sheared, and cut by a cyclic baffle
    base = os.path.join(W, 'base')
    os.makedirs(base)
    for d in ('0', 'constant', 'system'):
        shutil.copytree(os.path.join(tut, d), os.path.join(base, d))
    ok = foam(base, 'blockMesh')
    skew = os.path.join(W, 'base_skew')
    shutil.copytree(base, skew)
    shear(skew, SKEW_DEG)
    cyc = os.path.join(W, 'base_cyclic')
    shutil.copytree(base, cyc)
    ok = ok and cyclic_baffle(cyc)
    air = os.path.join(ROOT, 'validation', 'airFoil2D')
    t3a = os.path.join(ROOT, 'validation', 'T3A')
    say('OpenFOAM meshes pitzDaily and cuts the cyclic baffle', ok)
    if not ok:
        return 1

    A = {}

    def arm(name, b, model, div, end, write, grad=()):
        A[name] = stage(os.path.join(W, name), b, model, div, grad, end, write)
        return A[name]

    rke = lu('k', 'epsilon')
    sst = lu('k', 'omega')
    # the OpenFOAM runs, four at a time
    of = {
        'rke': arm('rke_of', base, 'realizableKE', rke, 200, 25),
        'sst': arm('sst_of', base, 'kOmegaSST', sst, 150, 25),
        'rng': arm('rng_of', base, 'RNGkEpsilon', rke, 125, 25),
        'ke': arm('ke_of', base, 'kEpsilon', rke, 17, 1),
        'named': arm('named_of', base, 'realizableKE', [('k', 'bounded Gauss linearUpwind limited'),
                                                        ('epsilon', 'bounded Gauss linearUpwind limited')], 200, 25,
                     grad=[('limited', 'cellLimited Gauss linear 1')]),
        'skew': arm('skew_of', skew, 'kOmegaSST', sst, SKEW_END, 10),
        'cyc_sst': arm('cyc_sst_of', cyc, 'kOmegaSST', sst, CYC_SST_TO, 10),
        'cyc_rke': arm('cyc_rke_of', cyc, 'realizableKE', rke, 200, 25),
        'sa': arm('sa_of', air, None, lu('nuTilda'), 50, 25),
        'lsq': arm('lsq_of', base, 'realizableKE', [('k', 'bounded Gauss linearUpwind ls'),
                                                    ('epsilon', 'bounded Gauss linearUpwind ls')], 200, 25,
                   grad=[('ls', 'leastSquares')]),
        't3a': arm('t3a_of', t3a, None, [], T3A_END, 5),
        'refusal': arm('refusal_of', base, 'kOmegaSST', [('k', 'bounded Gauss linearUpwind lim')] + lu('omega'), 5, 5,
                       grad=[('lim', 'cellMDLimited Gauss linear 1')]),
    }
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        done = dict(zip(of, pool.map(lambda c: foam(c, 'simpleFoam'), of.values())))
    # kEpsilon's own blow-up leaves OpenFOAM running to its end with NaN fields: what is read of it is iteration 17's line
    say('OpenFOAM runs every arm', all(done.values()), ' '.join(k for k, v in done.items() if not v))

    # brae
    br = {
        'rke': arm('rke_br', base, 'realizableKE', rke, 200, 25),
        'rke_default': arm('rke_default_br', base, 'realizableKE', rke, 100, 25),
        'rke_upwind': arm('rke_upwind_br', base, 'realizableKE', upwind('k', 'epsilon'), 200, 25),
        'rke_failproof': arm('rke_failproof_br', base, 'realizableKE', rke, 200, 25),
        'sst': arm('sst_br', base, 'kOmegaSST', sst, 150, 25),
        'rng': arm('rng_br', base, 'RNGkEpsilon', rke, 125, 25),
        'ke': arm('ke_br', base, 'kEpsilon', rke, 17, 1),
        'named': arm('named_br', base, 'realizableKE', [('k', 'bounded Gauss linearUpwind limited'),
                                                        ('epsilon', 'bounded Gauss linearUpwind limited')], 200, 25,
                     grad=[('limited', 'cellLimited Gauss linear 1')]),
        'skew': arm('skew_br', skew, 'kOmegaSST', sst, SKEW_END, 10),
        'cyc_sst': arm('cyc_sst_br', cyc, 'kOmegaSST', sst, CYC_SST_TO, 10),
        'cyc_rke': arm('cyc_rke_br', cyc, 'realizableKE', rke, 200, 25),
        'sa': arm('sa_br', air, None, lu('nuTilda'), 50, 25),
        'sa_upwind': arm('sa_upwind_br', air, None, upwind('nuTilda'), 50, 25),
        'lsq': arm('lsq_br', base, 'realizableKE', [('k', 'bounded Gauss linearUpwind ls'),
                                                    ('epsilon', 'bounded Gauss linearUpwind ls')], 200, 25,
                   grad=[('ls', 'leastSquares')]),
        't3a': arm('t3a_br', t3a, None, [], T3A_END, 5),
        't3a_ctl': arm('t3a_ctl_br', t3a, None, [], T3A_END, 5),
        'refusal_ctl': arm('refusal_ctl_br', base, 'kOmegaSST', [('k', 'bounded Gauss linearUpwind lim')] + lu('omega'),
                           5, 5, grad=[('lim', 'cellMDLimited Gauss linear 1')]),
    }
    env = {k: OF_ORDER for k in br}
    env['rke_default'] = {}
    env['rke_failproof'] = dict(OF_ORDER, **{LU_AS_UPWIND: '1'})
    env['refusal_ctl'] = dict(OF_ORDER, **{LU_GRAD_UNREFUSED: '1'})
    env['t3a_ctl'] = dict(OF_ORDER, **{LM_SCALARS_UPWIND: '1'})
    rc = {k: brae(c, env[k]) for k, c in br.items()}
    say('brae runs every arm', all(v == 0 for k, v in rc.items() if k != 'ke'),
        ' '.join('%s rc %d' % kv for kv in rc.items() if kv[1] != 0 and kv[0] != 'ke'))
    warned = [k for k, c in br.items() if 'running UPWIND' in open(os.path.join(c, 'log.brae'), errors='replace').read()]
    say('brae says nothing of running upwind under linearUpwind', not warned, ' '.join(warned))

    two = ['U', 'p', 'k', 'epsilon', 'nut']
    sw = ['U', 'p', 'k', 'omega', 'nut']
    every25 = lambda end: list(range(25, end + 1, 25))
    gate('rke', of['rke'], br['rke'], two, every25(200), 200)
    gate('rke default path', of['rke'], br['rke_default'], two, every25(100))
    apart('rke', 'CONTROL brae with k and epsilon upwind is', of['rke'], br['rke_upwind'], two, [200])
    not_within('rke', 'FAIL-PROOF %s=1' % LU_AS_UPWIND, of['rke'], br['rke_failproof'], two, [200])
    gate('sst', of['sst'], br['sst'], sw, every25(150), 150)
    gate('rng', of['rng'], br['rng'], two, every25(125), 125)
    gate('ke', of['ke'], br['ke'], two, list(range(1, KE_FIELDS_TO + 1)), 16)
    m_of = bounding_min(os.path.join(of['ke'], 'log.simpleFoam'), 'epsilon', 17)
    m_br = bounding_min(os.path.join(br['ke'], 'log.brae'), 'epsilon', 17)
    say('ke: PREMISE OpenFOAM blows up: its iteration 17 bounds epsilon below -1e20', m_of is not None and m_of < -1e20,
        'SAID %s' % m_of)
    say('ke: GATE brae blows up with it: its iteration-17 bounding minimum within %g of OpenFOAM\'s' % KE_BLOWUP,
        m_of is not None and m_br is not None and abs(m_br - m_of) <= KE_BLOWUP * abs(m_of), 'SAID %s' % m_br)
    gate('named', of['named'], br['named'], two, every25(200), 200)
    apart('named', 'PREMISE OpenFOAM with the named cellLimited gradient is', of['rke'], of['named'], two, [200])
    gate('skew %g deg' % SKEW_DEG, of['skew'], br['skew'], sw, list(range(10, SKEW_END + 1, 10)), SKEW_END)
    coupled_residuals = ['Ux', 'Uy', 'p', 'k']
    gate('cyclic sst', of['cyc_sst'], br['cyc_sst'], sw, list(range(10, CYC_SST_TO + 1, 10)), CYC_SST_TO,
         coupled_residuals)
    residual_note('cyclic sst', of['cyc_sst'], br['cyc_sst'], CYC_SST_TO, ['omega'])
    gate('cyclic rke', of['cyc_rke'], br['cyc_rke'], two, every25(200), 200, coupled_residuals)
    residual_note('cyclic rke', of['cyc_rke'], br['cyc_rke'], 200, ['epsilon'])
    sa = ['U', 'p', 'nuTilda', 'nut']
    gate('sa', of['sa'], br['sa'], sa, [25, 50], 50)
    apart('sa', 'CONTROL brae with nuTilda upwind is', of['sa'], br['sa_upwind'], sa, [50])
    gate('lsq', of['lsq'], br['lsq'], two, every25(200), 200)
    apart('lsq', 'PREMISE OpenFOAM with the named leastSquares gradient is', of['rke'], of['lsq'], two, [200])
    lm = ['U', 'p', 'k', 'omega', 'nut', 'ReThetat', 'gammaInt']
    t3a_times = list(range(5, T3A_END + 1, 5))
    gate('t3a', of['t3a'], br['t3a'], lm, t3a_times, T3A_END, bound=T3A_BOUND)
    d, where = compare(of['t3a'], br['t3a_ctl'], lm, t3a_times)
    say('t3a: FAIL-PROOF %s=1 (both transition scalars upwind, as before) is NOT within %g' % (LM_SCALARS_UPWIND, T3A_BOUND),
        d > T3A_BOUND, 'MEASURED %.3e (%s)' % (d, where))
    c = stage(os.path.join(W, 't3a_refusal'), t3a, None, upwind('ReThetat'), (), 1, 1)
    r = brae(c, OF_ORDER)
    text = open(os.path.join(c, 'log.brae'), errors='replace').read()
    said = [l.strip() for l in text.splitlines() if 'div(phi,ReThetat) and div(phi,gammaInt)' in l]
    say('t3a refusal: ReThetat upwind with gammaInt linearUpwind stops at start-up, naming both entries',
        r != 0 and bool(said) and 'Time = 1' not in text, 'SAID %s' % (said[0][:200] if said else 'no named refusal'))
    # LUST, linearUpwindV and limitedLinearV on a scalar: parseFieldDivScheme refuses them (scheme_parse.cuh, "on a SCALAR
    # equation"), before transitionScalarScheme reads the flags; asserted here because that check does not look for them
    c = stage(os.path.join(W, 't3a_refusal_lust'), t3a, None,
              [(f, 'bounded Gauss LUST grad(%s)' % f) for f in ('ReThetat', 'gammaInt')], (), 1, 1)
    r = brae(c, OF_ORDER)
    text = open(os.path.join(c, 'log.brae'), errors='replace').read()
    said = [l.strip() for l in text.splitlines() if '`div(phi,ReThetat)` names `LUST` on a SCALAR equation' in l]
    say('t3a refusal: LUST on both transition scalars stops at start-up, naming the entry and LUST',
        r != 0 and bool(said) and 'Time = 1' not in text, 'SAID %s' % (said[0][:200] if said else 'no named refusal'))

    # pimpleFoam does not read the transition scalars' entries and transports both upwind (bounded as div(phi,U)):
    # it refuses any other entry. The same T3A as pimpleFoam (Euler); the control names `bounded Gauss upwind`, what it
    # runs, and must not be refused
    def pimple_t3a(dst, div):
        c = stage(dst, t3a, None, div, (), 1, 1)
        edit(os.path.join(c, 'system', 'controlDict'),
             lambda s: re.sub(r'(?m)^application\s+\w+;', 'application     pimpleFoam;', s))
        edit(os.path.join(c, 'system', 'fvSchemes'), lambda s: set_entries(s, 'ddtSchemes', [('default', 'Euler')]))
        return c
    pim_said = 'brae: pimpleFoam: kOmegaSSTLM: fvSchemes div(phi,ReThetat)'
    c = pimple_t3a(os.path.join(W, 't3a_pimple_refusal'), lu('ReThetat', 'gammaInt'))
    r = brae(c, OF_ORDER)
    text = open(os.path.join(c, 'log.brae'), errors='replace').read()
    said = [l.strip() for l in text.splitlines() if pim_said in l]
    say('t3a pimpleFoam refusal: linearUpwind on the transition scalars stops at start-up, naming the entry',
        r != 0 and bool(said) and 'Time = ' not in text, 'SAID %s' % (said[0][:200] if said else 'no named refusal'))
    c = pimple_t3a(os.path.join(W, 't3a_pimple_upwind'), upwind('ReThetat', 'gammaInt'))
    brae(c, OF_ORDER)
    text = open(os.path.join(c, 'log.brae'), errors='replace').read()
    say('t3a pimpleFoam refusal: CONTROL `bounded Gauss upwind` on both, what it runs, is not refused',
        pim_said not in text and 'kOmegaSSTLM' in text,
        'LOG %s' % ' | '.join(l.strip() for l in text.splitlines()[-3:])[:300])

    # the refusal: each gradient the closures do not compute, named by k's linearUpwind
    for tag, g in (('cellMDLimited', 'cellMDLimited Gauss linear 1'), ('faceLimited', 'faceLimited Gauss linear 1'),
                   ('pointLinear', 'Gauss pointLinear')):
        c = stage(os.path.join(W, 'refusal_' + tag), base, 'kOmegaSST',
                  [('k', 'bounded Gauss linearUpwind lim')] + lu('omega'), [('lim', g)], 5, 5)
        r = brae(c, OF_ORDER)
        text = open(os.path.join(c, 'log.brae'), errors='replace').read()
        said = [l.strip() for l in text.splitlines() if 'lim resolves to `%s`' % g in l]
        say('refusal: brae stops at start-up on `lim %s` and names it' % g,
            r != 0 and bool(said) and 'Time = 1' not in text, 'SAID %s' % (said[0][:200] if said else 'no named refusal'))
    say('refusal: PREMISE OpenFOAM runs `lim cellMDLimited Gauss linear 1`', done['refusal'])
    not_within('refusal', 'CONTROL the cellMDLimited case run unchecked (%s=1)' % LU_GRAD_UNREFUSED, of['refusal'],
               br['refusal_ctl'], sw, [5])

    print('simple_scalar_linearupwind_vs_openfoam: %d failures' % failures)
    if not keep:
        shutil.rmtree(W, ignore_errors=True)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
