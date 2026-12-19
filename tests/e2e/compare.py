#!/usr/bin/env python3
"""THE END-TO-END RULE: brae's run of a stock tutorial against serial OpenFOAM's, at every write the case makes.

  compare.py freeze <work>   from the three OpenFOAM arms ONLY (of, of_ulp, of_pcg): the envelope, the predictable
                             horizon and the ceilings, written to <work>/frozen.json. brae's arm is not opened.
  compare.py judge <work> [arm]   brae's arm (<work>/brae, or <work>/<arm>: a control run) against frozen.json; writes
                             <work>/verdict.json and verdict.md (verdict-<arm>.* for another arm).
                             frozen.json is read, never written, so the rule cannot move after brae's numbers are seen.

The rule (the user's decision of 2026-12-18):
  * every field file written at a time both runs wrote (internalField; a moving mesh's point displacement from its
    start; a rigid body's state), relative L2 d(a, b) = |a - b| / max(|a|, |b|), against OpenFOAM's base arm `of`;
  * the ENVELOPE at a write is the larger of d(of_ulp, of) -- the case moved by one ulp in one cell -- and
    d(of_pcg, of) -- the pressure solved by PCG + DIC (by GAMG where the case already is PCG + DIC), as brae's
    default path changes the pressure solver (variants.py) -- floored at FLOOR, the relative round-off of the
    written digits;
  * PASS at a write: d(brae, of) <= 3 x envelope there, AND below the field's CEILING, 3 x the largest envelope over
    the compared writes, frozen here;
  * integrals: the volume of each phase (interFoam; cell volumes from OpenFOAM's writeCellVolumes) and every numeric
    table under postProcessing/ both runs write, by the same rule;
  * CHAOTIC cases: the predictable horizon is the first write where d(of_ulp, of) of U (or an alpha) passes 1e-3.
    Before it, the per-write rule. From it on, the time mean and the time rms of every field (per cell, over the
    remaining writes) against the spread of the two OpenFOAM variants' (3x, floored, ceiling frozen); fewer than
    MIN_STAT_WRITES writes after the horizon is too short for statistics: class 2, never class 1. A statistic whose
    ceiling is 1 or more cannot fail (a field of zeros is d = 1 from any other): it is reported, not counted, and
    when no U or alpha mean is left that can fail the post-horizon part is no evidence: class 2;
  * evidence that could not be compared is class 2, never class 1: a phase volume OpenFOAM's writeCellVolumes
    could not give, an integral's postProcessing table (INTEGRAL: forces, probes, field values, ...) brae does not
    write, a primary field (PRIMARY) brae does not write. Sampled sets and surfaces are the fields compared
    already; one brae does not write is listed, not counted;
  * a run stopped before endTime is never class 1.

Classes: 1 completed and validated; 2 completed, insufficient numerical evidence; 3 unsupported (refused by name);
4 OpenFOAM reference failure; 5 brae defect (it crashed, stopped, or left the envelope: the first write, field and
figure are the localisation).
"""

import glob
import hashlib
import json
import os
import re
import subprocess
import sys

import numpy as np

# what changed in the rule, and when: every verdict carries its frozen rule (and that rule's revision)
# r1 the rule as first written; r2 (before any verdict was read) an all-PCG case's pressure variant written as GAMG,
# statistics that cannot fail not counted, missing evidence class 2; r3 (after the first verdicts were read: it moves
# no field's envelope) VTK and geometry files under postProcessing/ are not tables, and only an integral's missing
# table is missing evidence; r4 (after the first verdicts were read) meshPhi is compared only at a write where brae's
# last step had OpenFOAM's deltaT: it is the step's swept volume over that deltaT, and a Courant-adjusted run that
# reaches the write in one step more or fewer writes another mean mesh flux of the same motion (testTubeMixer at 0.24:
# deltaT 4.38e-4 in all three OpenFOAM arms, 5.10e-4 in brae's)
RULE_REVISION = 'r4'
FLOOR = 1e-12            # 15 written digits round at 5e-16 a value; a field no arm moves is floored here, not at 0
FACTOR = 3.0
HORIZON = 1e-3
MIN_STAT_WRITES = 10
# a ceiling of 1 or more lets a field of zeros pass (d = 1): such a statistic cannot discriminate
DISCRIMINATING = 1.0
# the solved fields; the others written (alphaPhi0, Uf, meshPhi, ...) are compared when brae writes them
PRIMARY = re.compile(r'^(U|p|p_rgh|alpha\..*|k|epsilon|omega|nut|nuTilda|T|pointDisplacement)$')
ARMS = ('of', 'of_ulp', 'of_pcg')
SKIP_FIELDS = re.compile(r'(_0|_0_0|^ddt0\(.*\)|^V|^Co|^e2e.*)$')
LIST_RE = re.compile(rb'List<(scalar|vector|symmTensor|tensor|sphericalTensor)>\s*(\d+)\s*\(')
NCOMP = {'scalar': 1, 'vector': 3, 'symmTensor': 6, 'tensor': 9, 'sphericalTensor': 1}
# tables that report the solvers and the clock, not the flow: brae's linear solvers differ from OpenFOAM's by design
NOT_PHYSICS = re.compile(r'(solverInfo|residuals|timeInfo|executionTime|cpuTime|log\.)', re.I)
# geometry and VTK files under postProcessing/ (sample sets and surfaces written as vtp, ...) are not tables
NOT_TABLE = re.compile(r'\.(vtp|vtk|vtu|vtm|vtkm|obj|stl|x3d|gltf|glb|foam|case|geo|xml|png|jpg)$', re.I)
# the integrals the rule requires to agree: a table of these brae does not write leaves the case without that evidence
INTEGRAL = re.compile(r'(force|probe|fieldValue|flowRate|minMax|interfaceHeight|sixDoF|rigidBody|massFlow|patchIntegrate|'
                      r'patchAverage)', re.I)


def read_bytes(path):
    import gzip
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return f.read()
    with gzip.open(path + '.gz', 'rb') as f:
        return f.read()


def header(data):
    m = re.search(rb'FoamFile\s*\{(.*?)\}', data, re.S)
    h = {}
    if m:
        for k, v in re.findall(rb'(\w+)\s+([^;]+);', m.group(1)):
            h[k.decode()] = v.decode().strip().strip('"')
    return h


def parse_list(data, start, kind, n, binary):
    nc = NCOMP[kind]
    if binary:
        return np.frombuffer(data, dtype='<f8', count=n * nc, offset=start).copy()
    end = data.index(b'\n)', start) if nc > 1 else data.index(b')', start)
    body = data[start:end].replace(b'(', b' ').replace(b')', b' ')
    vals = np.array(body.split(), dtype=np.float64)
    if vals.size != n * nc:
        raise ValueError('list of %d %s read %d numbers' % (n, kind, vals.size))
    return vals


def read_internal(path, ncells=None):
    """The internalField as a float array (components interleaved); None when the file is not a field."""
    data = read_bytes(path)
    h = header(data)
    cls = h.get('class', '')
    if not (cls.startswith('vol') or cls.startswith('surface')) or 'Field' not in cls:
        return None
    binary = h.get('format', 'ascii') == 'binary'
    m = re.search(rb'\binternalField\s+(uniform|nonuniform)\s*', data)
    if m is None:
        return None
    if m.group(1) == b'uniform':
        end = data.index(b';', m.end())
        vals = np.array(data[m.end():end].replace(b'(', b' ').replace(b')', b' ').split(), dtype=np.float64)
        if ncells is None:
            return vals
        return np.tile(vals, ncells)
    lm = LIST_RE.match(data, m.end())
    if lm is None:
        if re.match(rb'List<\w+>\s*0\s*\(\s*\)', data[m.end():]) or re.match(rb'List<\w+>\s*0\s*\(\)', data[m.end():]):
            return np.zeros(0)
        return None
    return parse_list(data, lm.end(), lm.group(1).decode(), int(lm.group(2)), binary)


def read_points(path):
    data = read_bytes(path)
    binary = header(data).get('format', 'ascii') == 'binary'
    m = re.search(rb'(\d+)\s*\(', data[data.index(b'}') + 1:])
    off = data.index(b'}') + 1 + m.end()
    n = int(m.group(1))
    if binary:
        return np.frombuffer(data, dtype='<f8', count=n * 3, offset=off).copy()
    end = data.index(b'\n)', off)
    return np.array(data[off:end].replace(b'(', b' ').replace(b')', b' ').split(), dtype=np.float64)


def ncells(case):
    data = read_bytes(os.path.join(case, 'constant', 'polyMesh', 'owner'))
    return int(re.search(rb'nCells:\s*(\d+)', data).group(1))


def rel(a, b):
    if a is None or b is None:
        return None
    if a.shape != b.shape:
        return float('inf')
    if a.size == 0:
        return 0.0
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float('inf')
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    den = max(na, nb)
    if den == 0.0:
        return 0.0
    return float(np.linalg.norm(a - b)) / den


def controls(case):
    s = open(os.path.join(case, 'system', 'controlDict')).read()
    def word(k, d=None):
        m = re.search(r'^\s*%s\s+([^;]+);' % k, s, re.M)
        return m.group(1).strip() if m else d
    return {'endTime': word('endTime'), 'startTime': word('startTime', '0'), 'startFrom': word('startFrom'),
            'purgeWrite': word('purgeWrite', '0'), 'writeControl': word('writeControl'),
            'writeInterval': word('writeInterval'), 'application': word('application')}


def times(case):
    out = []
    for d in os.listdir(case):
        if re.fullmatch(r'[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?', d) and os.path.isdir(os.path.join(case, d)):
            out.append(d)
    return sorted(out, key=float)


def match_times(base, other):
    """base time names -> the other run's name for the same time (relative 1e-9)."""
    of = [(float(t), t) for t in other]
    out = {}
    for t in base:
        v = float(t)
        for w, name in of:
            if abs(w - v) <= 1e-9 * max(1.0, abs(v)):
                out[t] = name
                break
    return out


def end_reached(case, log, end):
    """OpenFOAM's own stop: the run ends at the first step with t >= endTime - deltaT/2 (Time::run, Time.C), which
    under adjustTimeStep and a write interval is often not endTime itself (laminar/waves/stokesI ends at 19.998 of 20).
    The step times are read from the log: `Time = ` lines (OpenFOAM) or `t = ` lines (brae)."""
    p = os.path.join(case, log)
    if end is None or not os.path.exists(p):
        return False, None
    ts = []
    with open(p, errors='replace') as f:
        for line in f:
            m = re.match(r'^(?:Time = |\s+t = |End: t = )([-+0-9.eE]+)', line)
            if m:
                try:
                    ts.append(float(m.group(1).rstrip(',')))
                except ValueError:
                    pass
    if not ts:
        return False, None
    last = ts[-1]
    prev = [t for t in ts if t < last]
    dt = last - prev[-1] if prev else 0.0
    e = float(end)
    return last >= e - 0.5 * dt - 1e-12 * max(1.0, abs(e)), last


def run_record(case):
    p = os.path.join(case, 'e2e_run.json')
    return json.load(open(p)) if os.path.exists(p) else None


def field_names(case, t):
    d = os.path.join(case, t)
    out = []
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        name = f[:-3] if f.endswith('.gz') else f
        if not os.path.isfile(p) or SKIP_FIELDS.search(name):
            continue
        try:
            head = read_bytes(os.path.join(d, name))[:2000]
        except OSError:
            continue
        cls = header(head).get('class', '')
        if (cls.startswith('vol') and cls.endswith('Field')) or cls == 'surfaceScalarField':
            out.append(name)
    return out


def sample(case, t, name, n, t0):
    """One compared quantity at one write; name is a field, or the two pseudo-fields of a moving mesh."""
    if name == 'pointDisplacement':
        p = os.path.join(case, t, 'polyMesh', 'points')
        p0 = os.path.join(case, t0, 'polyMesh', 'points')
        if not (os.path.exists(p) or os.path.exists(p + '.gz')):
            return None
        if not (os.path.exists(p0) or os.path.exists(p0 + '.gz')):
            p0 = os.path.join(case, 'constant', 'polyMesh', 'points')
        x, x0 = read_points(p), read_points(p0)
        # a refined mesh (dynamicRefineFvMesh, interFoam/laminar/oscillatingBox) has other points than at the start:
        # the points themselves are compared there, which also asks that both codes refined the same cells
        return x - x0 if x.shape == x0.shape else x
    if name.startswith('uniform/'):
        p = os.path.join(case, t, name)
        if not os.path.exists(p):
            return None
        txt = read_bytes(p)
        txt = txt[txt.index(b'}') + 1:] if b'FoamFile' in txt else txt
        txt = re.sub(rb'//.*', b'', txt)
        return np.array(re.findall(rb'[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?', txt), dtype=np.float64)
    p = os.path.join(case, t, name)
    if not (os.path.exists(p) or os.path.exists(p + '.gz')):
        return None
    return read_internal(p, n)


def quantities(case, t, t0):
    q = field_names(case, t)
    if os.path.exists(os.path.join(case, t, 'polyMesh', 'points')) or \
            os.path.exists(os.path.join(case, t, 'polyMesh', 'points.gz')):
        q.append('pointDisplacement')
    for f in ('sixDoFRigidBodyMotionState', 'rigidBodyMotionState'):
        if os.path.exists(os.path.join(case, t, 'uniform', f)):
            q.append('uniform/' + f)
    return q


def alpha_names(names):
    return [f for f in names if f.startswith('alpha.') and f.count('.') == 1]


def horizon_fields(names):
    h = [f for f in names if f == 'U'] + alpha_names(names)
    return h or names


def postprocessing_tables(case):
    out = {}
    root = os.path.join(case, 'postProcessing')
    for p in glob.glob(os.path.join(root, '**', '*'), recursive=True):
        if not os.path.isfile(p) or os.path.getsize(p) > 200e6 or NOT_PHYSICS.search(p) or NOT_TABLE.search(p):
            continue
        rows = []
        try:
            for line in open(p, errors='replace'):
                if not line.strip() or line.lstrip().startswith('#'):
                    continue
                nums = re.findall(r'[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?|nan|inf', line.replace('(', ' ').replace(')', ' '))
                if nums:
                    rows.append([float(x) for x in nums])
        except (OSError, ValueError):
            continue
        if len(rows) < 2:
            continue
        width = max(set(len(r) for r in rows), key=[len(r) for r in rows].count)
        rows = [r for r in rows if len(r) == width]
        out[os.path.relpath(p, root)] = np.array(rows)
    return out


def table_rel(a, b):
    """d over the rows both tables hold, keyed by their first column (the time)."""
    if a.shape[1] != b.shape[1]:
        return None
    ka = {round(r[0], 12): r for r in a}
    common = [k for k in (round(r[0], 12) for r in b) if k in ka]
    if not common:
        return None
    kb = {round(r[0], 12): r for r in b}
    A = np.array([ka[k][1:] for k in common])
    B = np.array([kb[k][1:] for k in common])
    return rel(A, B), len(common)


# written means over the last step, not states: compared only where both runs' last step had the same deltaT
STEP_MEAN = {'meshPhi'}


def deltat(case, t):
    """The deltaT of the step that reached write t (<t>/uniform/time), or None."""
    p = os.path.join(case, t, 'uniform', 'time')
    if not os.path.exists(p) and not os.path.exists(p + '.gz'):
        return None
    m = re.search(rb'^\s*deltaT\s+([-+0-9.eE]+)\s*;', read_bytes(p), re.M)
    return float(m.group(1)) if m else None


def same_deltat(a, b):
    return a is not None and b is not None and abs(a - b) <= 1e-12 * max(abs(a), abs(b))


class Moments:
    """Per-cell time mean and rms of a field over writes, accumulated one write at a time."""

    def __init__(self):
        self.n = 0
        self.s = None
        self.q = None

    def add(self, x):
        if x is None:
            return False
        if self.s is None:
            self.s = np.zeros_like(x)
            self.q = np.zeros_like(x)
        if x.shape != self.s.shape:
            return False
        self.s += x
        self.q += x * x
        self.n += 1
        return True

    def mean(self):
        return self.s / self.n

    def std(self):
        m = self.mean()
        return np.sqrt(np.maximum(self.q / self.n - m * m, 0.0))


def cell_volumes(case, t):
    p = os.path.join(case, t, 'V')
    if os.path.exists(p) or os.path.exists(p + '.gz'):
        return read_internal(p)
    return None


def write_volumes(case):
    """OpenFOAM's writeCellVolumes at every time of the base run (needs OpenFOAM on PATH); its status."""
    try:
        r = subprocess.run(['postProcess', '-func', 'writeCellVolumes'], cwd=case, capture_output=True, timeout=7200)
    except (OSError, subprocess.SubprocessError) as e:
        return 'failed: %s' % e
    return 'ok' if r.returncode == 0 else 'failed: postProcess rc %d' % r.returncode


def phase_volumes(case, t, names, n, V):
    out = {}
    if V is None:
        return out
    for a in alpha_names(names):
        v = sample(case, t, a, n, None)
        if v is not None and v.size == V.size:
            out[a] = float(np.dot(v, V))
    return out


def freeze(work):
    base = os.path.join(work, 'of')
    rec = {'work': os.path.basename(work.rstrip('/')), 'rule': {'floor': FLOOR, 'factor': FACTOR, 'horizon': HORIZON,
                                                               'min_stat_writes': MIN_STAT_WRITES,
                                                               'discriminating': DISCRIMINATING,
                                                               'revision': RULE_REVISION}}
    case = json.load(open(os.path.join(work, 'e2e_case.json')))
    rec.update(case)
    ctl = controls(base)
    rec['controls'] = ctl
    runs = {a: run_record(os.path.join(work, a)) for a in ARMS}
    rec['openfoam_runs'] = runs
    T = times(base)
    start = T[0] if T else None
    reached, last_step = end_reached(base, 'log.e2e_of', ctl['endTime'])
    rec['openfoam_end_reached'] = reached
    rec['openfoam_last_step'] = last_step
    # an arm the runner's own clock stopped (timeout's 124; E2E_OF_TIMEOUT, the job's budget) is no verdict on
    # OpenFOAM: the case is NOT JUDGED, and never on the writes reached so far
    stopped = [a for a in ARMS if runs[a] and runs[a].get('rc') == 124]
    if stopped:
        rec['class'] = None
        rec['not_judged'] = True
        rec['why'] = 'not judged: OpenFOAM arm(s) %s stopped by the runner\'s time limit (last write of the base %s of ' \
                     'endTime %s)' % (', '.join(stopped), T[-1] if T else None, ctl['endTime'])
        json.dump(rec, open(os.path.join(work, 'frozen.json'), 'w'), indent=1)
        return rec
    if not runs['of'] or runs['of'].get('rc') != 0 or not reached:
        rec['class'] = 4
        rec['why'] = 'OpenFOAM base run did not reach endTime %s (rc %s, last step %s, last write %s)' % (
            ctl['endTime'], runs['of'] and runs['of'].get('rc'), last_step, T[-1] if T else None)
        json.dump(rec, open(os.path.join(work, 'frozen.json'), 'w'), indent=1)
        return rec
    n = ncells(base)
    writes = [t for t in T if t != start]
    pcg_identical = bool(runs['of_pcg'] and runs['of_pcg'].get('skipped'))
    arms = ['of_ulp'] + ([] if pcg_identical else ['of_pcg'])
    for a in arms:
        if not runs[a] or runs[a].get('rc') != 0:
            rec['class'] = 4
            rec['why'] = 'OpenFOAM arm %s failed (rc %s)' % (a, runs[a] and runs[a].get('rc'))
            json.dump(rec, open(os.path.join(work, 'frozen.json'), 'w'), indent=1)
            return rec
    vmap = {a: match_times(writes, times(os.path.join(work, a))) for a in arms}
    writes = [t for t in writes if all(t in vmap[a] for a in arms)]
    if os.path.exists(os.path.join(base, 'constant', 'transportProperties')) and \
            re.search(r'^\s*phases', open(os.path.join(base, 'constant', 'transportProperties')).read(), re.M):
        rec['phase_volume'] = write_volumes(base)
    env = {}
    names_at = {}
    for t in writes:
        names = quantities(base, t, start)
        names_at[t] = names
        for f in names:
            b = sample(base, t, f, n, start)
            ds = {}
            for a in arms:
                ds[a] = rel(sample(os.path.join(work, a), vmap[a][t], f, n, start), b)
            env.setdefault(f, {})[t] = ds
        V = cell_volumes(base, t)
        if V is None and rec.get('phase_volume') == 'ok':
            rec['phase_volume'] = 'failed: no V at write %s' % t
        pv = phase_volumes(base, t, names, n, V)
        for ph, vb in pv.items():
            ds = {}
            for a in arms:
                va = phase_volumes(os.path.join(work, a), vmap[a][t], names, n, V).get(ph)
                ds[a] = abs(va - vb) / max(abs(vb), 1e-300) if va is not None else None
            env.setdefault('volume(%s)' % ph, {})[t] = ds
    # the predictable horizon
    hz = None
    hf = horizon_fields(list(env.keys()))
    for t in writes:
        if any((env.get(f, {}).get(t, {}).get('of_ulp') or 0.0) > HORIZON for f in hf):
            hz = t
            break
    rec['horizon'] = hz
    rec['horizon_fields'] = hf
    pre = writes if hz is None else writes[:writes.index(hz)]
    post = [] if hz is None else writes[writes.index(hz):]
    rec['writes'] = writes
    rec['writes_before_horizon'] = len(pre)
    rec['writes_after_horizon'] = len(post)
    rec['pcg_identical_to_base'] = pcg_identical
    rec['envelope'] = {}
    rec['ceiling'] = {}
    for f, per in env.items():
        e = {}
        for t in pre:
            if t in per:
                vals = [v for v in per[t].values() if v is not None]
                e[t] = max([FLOOR] + vals)
        rec['envelope'][f] = e
        if e:
            rec['ceiling'][f] = FACTOR * max(e.values())
    # statistics after the horizon: the variants' spread of the time mean and the time rms
    if post:
        stats = {}
        for f in env:
            if f.startswith('volume('):
                continue
            acc = {a: Moments() for a in ['of'] + arms}
            ok = True
            for t in post:
                if f not in names_at.get(t, []):
                    continue
                ok = acc['of'].add(sample(base, t, f, n, start)) and ok
                for a in arms:
                    ok = acc[a].add(sample(os.path.join(work, a), vmap[a][t], f, n, start)) and ok
            if not ok or acc['of'].n < 2:
                continue
            spread_m = max([FLOOR] + [rel(acc[a].mean(), acc['of'].mean()) for a in arms])
            spread_r = max([FLOOR] + [rel(acc[a].std(), acc['of'].std()) for a in arms])
            stats[f] = {'spread_mean': spread_m, 'spread_rms': spread_r,
                        'ceiling_mean': FACTOR * spread_m, 'ceiling_rms': FACTOR * spread_r,
                        'samples': acc['of'].n,
                        'discriminating': FACTOR * spread_m < DISCRIMINATING}
        rec['statistics'] = stats
    # postProcessing tables, by the same rule over their common rows
    tabs = {a: postprocessing_tables(os.path.join(work, a)) for a in ['of'] + arms}
    tenv = {}
    for k, tb in tabs['of'].items():
        ds = []
        for a in arms:
            if k in tabs[a]:
                r = table_rel(tabs[a][k], tb)
                if r:
                    ds.append(r[0])
        if ds:
            tenv[k] = {'envelope': max([FLOOR] + ds), 'ceiling': FACTOR * max([FLOOR] + ds)}
    rec['tables'] = tenv
    rec['class'] = None
    with open(os.path.join(work, 'frozen.json'), 'w') as f:
        json.dump(rec, f, indent=1)
    return rec


# a refusal names what it refuses; a parse error ("brae::TokenStream: expected '(' got '313.15'") is not one
REFUSAL = re.compile(r'(brae[A-Za-z ]*: .*(refus|not ported|not supported|not implemented|unsupported|is not one|cannot|does '
                     r'not|requires).*)|(Refusing.*)|(refused.*)'
                     r"|(error: [^:]*'[^']+'.*\b(not supported|not implemented|not ported|unsupported).*)", re.I)


def brae_outcome(work, frozen, arm='brae'):
    d = os.path.join(work, arm)
    r = run_record(d) or {}
    log = os.path.join(d, 'log.e2e_brae')
    text = open(log, errors='replace').read() if os.path.exists(log) else ''
    steps = len(re.findall(r'^(?:Time = |\s+t = )', text, re.M))
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    refusal = None
    for ln in reversed(lines):
        if REFUSAL.search(ln) and 'NOTICE' not in ln:
            refusal = ln[:400]
            break
    return r, steps, refusal, lines[-3:] if lines else []


def judge(work, arm='brae'):
    fp = os.path.join(work, 'frozen.json')
    frozen_bytes = open(fp, 'rb').read()
    frozen = json.loads(frozen_bytes)
    v = {'work': frozen['work'], 'setup': frozen.get('setup'), 'solver': frozen.get('solver'),
         'frozen_sha256': hashlib.sha256(frozen_bytes).hexdigest()[:16], 'rule': frozen.get('rule'),
         'judge_revision': RULE_REVISION,
         'openfoam_runs': frozen.get('openfoam_runs'), 'openfoam_end_reached': frozen.get('openfoam_end_reached')}
    r, steps, refusal, tail = brae_outcome(work, frozen, arm)
    v['arm'] = arm
    v['brae_run'] = r
    v['brae_steps_logged'] = steps
    base = os.path.join(work, 'of')
    bd = os.path.join(work, arm)
    end = frozen['controls']['endTime']
    BT = times(bd) if os.path.isdir(bd) else []
    v['brae_last_write'] = BT[-1] if BT else None
    v['brae_end_reached'], v['brae_last_step'] = end_reached(bd, 'log.e2e_brae', end)
    if r.get('rc') == 124:
        v['class'] = None
        v['not_judged'] = True
        v['why'] = 'not judged: brae stopped by the runner\'s time limit after %d logged steps, last write %s of ' \
                   'endTime %s' % (steps, v['brae_last_write'], end)
        return finish(work, v)
    if r.get('rc', 1) != 0:
        if r.get('rc') == 137 or r.get('rc', 0) >= 128 and r.get('rc') != 255:
            v['class'] = 5
            v['why'] = 'brae stopped (rc %s) after %d logged steps, last write %s: %s' % (
                r.get('rc'), steps, v['brae_last_write'], ' | '.join(tail)[:400])
        elif refusal:
            v['class'] = 3
            v['why'] = 'refused by name (rc %s, %d steps): %s' % (r.get('rc'), steps, refusal)
        else:
            v['class'] = 5
            v['why'] = 'brae failed (rc %s) after %d steps without a refusal: %s' % (r.get('rc'), steps,
                                                                                    ' | '.join(tail)[:400])
        return finish(work, v)
    if frozen.get('class') == 4 or frozen.get('not_judged'):
        v['class'] = frozen.get('class')
        v['why'] = frozen['why']
        return finish(work, v)
    if not v['brae_end_reached']:
        v['class'] = 5
        v['why'] = 'brae exited 0 but its last step is %s (last write %s), endTime %s' % (v['brae_last_step'],
                                                                                        v['brae_last_write'], end)
        return finish(work, v)
    n = ncells(base)
    start = times(base)[0]
    writes = frozen['writes']
    bmap = match_times(writes, BT)
    missing_writes = [t for t in writes if t not in bmap]
    v['writes_missing_in_brae'] = missing_writes
    hz = frozen.get('horizon')
    pre = writes if hz is None else writes[:writes.index(hz)]
    post = [] if hz is None else writes[writes.index(hz):]
    first_fail = None
    worst = {}
    unread = set()
    step_skipped = []
    for t in pre:
        if t not in bmap:
            continue
        names = quantities(base, t, start)
        V = cell_volumes(base, t)
        same_step = same_deltat(deltat(base, t), deltat(bd, bmap[t]))
        for f in names:
            e = frozen['envelope'].get(f, {}).get(t)
            if e is None:
                continue
            if f in STEP_MEAN and not same_step:
                step_skipped.append(t)
                continue
            a = sample(bd, bmap[t], f, n, start)
            if a is None:
                unread.add(f)
                continue
            d = rel(a, sample(base, t, f, n, start))
            ok = d <= FACTOR * e and d <= frozen['ceiling'][f]
            w = worst.get(f)
            if w is None or d / e > w['ratio']:
                worst[f] = {'write': t, 'd': d, 'envelope': e, 'ratio': d / e, 'ceiling': frozen['ceiling'][f]}
            if not ok and first_fail is None:
                first_fail = {'write': t, 'field': f, 'd': d, 'envelope': e, 'ceiling': frozen['ceiling'][f]}
        pv = phase_volumes(base, t, names, n, V)
        for ph, vb in pv.items():
            key = 'volume(%s)' % ph
            e = frozen['envelope'].get(key, {}).get(t)
            if e is None:
                continue
            vbrae = phase_volumes(bd, bmap[t], names, n, V).get(ph)
            if vbrae is None:
                continue
            d = abs(vbrae - vb) / max(abs(vb), 1e-300)
            w = worst.get(key)
            if w is None or d / e > w['ratio']:
                worst[key] = {'write': t, 'd': d, 'envelope': e, 'ratio': d / e, 'ceiling': frozen['ceiling'][key]}
            if (d > FACTOR * e or d > frozen['ceiling'][key]) and first_fail is None:
                first_fail = {'write': t, 'field': key, 'd': d, 'envelope': e, 'ceiling': frozen['ceiling'][key]}
    v['per_write_worst'] = worst
    v['fields_not_written_by_brae'] = sorted(unread)
    v['step_mean_writes_skipped'] = {'fields': sorted(STEP_MEAN), 'writes': step_skipped,
                                     'why': 'brae\'s last step to the write had another deltaT than OpenFOAM\'s'}
    stat_fail = None
    if post:
        sres = {}
        for f, s in frozen.get('statistics', {}).items():
            mb, mo = Moments(), Moments()
            for t in post:
                if t not in bmap:
                    continue
                a = sample(bd, bmap[t], f, n, start)
                b = sample(base, t, f, n, start)
                if a is None or b is None:
                    continue
                mb.add(a)
                mo.add(b)
            if mb.n < 2:
                continue
            dm, dr = rel(mb.mean(), mo.mean()), rel(mb.std(), mo.std())
            ok = dm <= s['ceiling_mean'] and dr <= s['ceiling_rms']
            sres[f] = {'d_mean': dm, 'd_rms': dr, 'ceiling_mean': s['ceiling_mean'], 'ceiling_rms': s['ceiling_rms'],
                       'samples': mb.n, 'pass': ok, 'discriminating': s['ceiling_mean'] < DISCRIMINATING}
            if not ok and stat_fail is None:
                stat_fail = {'field': f, **sres[f]}
        v['statistics'] = sres
    tabs_o = postprocessing_tables(base)
    tabs_b = postprocessing_tables(bd)
    tres = {}
    for k, te in frozen.get('tables', {}).items():
        if k not in tabs_b:
            tres[k] = {'missing_in_brae': True}
            continue
        r2 = table_rel(tabs_b[k], tabs_o[k])
        if not r2:
            tres[k] = {'no_common_rows': True}
            continue
        tres[k] = {'d': r2[0], 'rows': r2[1], 'ceiling': te['ceiling'], 'pass': r2[0] <= te['ceiling']}
    v['tables'] = tres
    table_fail = [k for k, x in tres.items() if x.get('pass') is False]
    absent = sorted(k for k, x in tres.items() if x.get('missing_in_brae') or x.get('no_common_rows'))
    table_missing = [k for k in absent if INTEGRAL.search(k)]
    v['tables_missing_in_brae'] = table_missing
    v['tables_missing_in_brae_not_integrals'] = [k for k in absent if not INTEGRAL.search(k)]
    primary_missing = sorted(f for f in unread if PRIMARY.match(f))
    hf = frozen.get('horizon_fields', [])
    stat_evidence = [f for f, x in v.get('statistics', {}).items() if f in hf and x['discriminating']]
    v['statistics_discriminating'] = stat_evidence
    v['phase_volume'] = frozen.get('phase_volume')
    v['horizon'] = hz
    v['first_outside_envelope'] = first_fail
    v['statistics_fail'] = stat_fail
    v['tables_fail'] = table_fail
    if first_fail or stat_fail or table_fail:
        v['class'] = 5
        if first_fail:
            v['why'] = 'outside the envelope first at write %s, %s: d %.3g against envelope %.3g (ceiling %.3g)' % (
                first_fail['write'], first_fail['field'], first_fail['d'], first_fail['envelope'], first_fail['ceiling'])
        elif stat_fail:
            v['why'] = 'statistics after the horizon outside the spread: %s' % json.dumps(stat_fail)
        else:
            v['why'] = 'postProcessing tables outside their ceiling: %s' % ', '.join(table_fail)
    elif hz is not None and frozen.get('writes_after_horizon', 0) < MIN_STAT_WRITES:
        v['class'] = 2
        v['why'] = 'within the envelope before the horizon (%s); %d writes after it, too few for statistics' % (
            hz, frozen.get('writes_after_horizon', 0))
    elif hz is not None and not stat_evidence:
        v['class'] = 2
        v['why'] = ('within the envelope before the horizon (%s); after it OpenFOAM\'s own variants spread so far that '
                    'no U or alpha mean statistic can fail (ceilings %s)' % (
                        hz, ', '.join('%s %.2g' % (f, x['ceiling_mean']) for f, x in v.get('statistics', {}).items()
                                      if f in hf)))
    elif missing_writes:
        v['class'] = 2
        v['why'] = '%d of the writes OpenFOAM made are missing in brae (%s...)' % (len(missing_writes), missing_writes[:3])
    elif primary_missing:
        v['class'] = 2
        v['why'] = 'brae does not write %s, which OpenFOAM writes' % ', '.join(primary_missing)
    elif (v['phase_volume'] or 'ok') != 'ok':
        v['class'] = 2
        v['why'] = 'the phase volumes could not be compared (writeCellVolumes %s)' % v['phase_volume']
    elif table_missing:
        v['class'] = 2
        v['why'] = 'brae does not write %d postProcessing table(s) OpenFOAM writes: %s' % (len(table_missing),
                                                                                         ', '.join(table_missing)[:300])
    elif not worst:
        v['class'] = 2
        v['why'] = 'no write compared'
    else:
        v['class'] = 1
        v['why'] = 'every write within 3x the envelope and its ceiling%s' % (
            '' if hz is None else '; statistics after the horizon %s within the spread' % hz)
    return finish(work, v)


def refusal_only(work):
    """A setup run by brae alone, to confirm its refusal by name: class 3 when it refuses, otherwise not judged."""
    case = json.load(open(os.path.join(work, 'e2e_case.json')))
    r, steps, refusal, tail = brae_outcome(work, None)
    v = {'work': os.path.basename(work.rstrip('/')), 'setup': case.get('setup'), 'solver': case.get('solver'),
         'brae_run': r, 'brae_steps_logged': steps}
    if r.get('rc', 0) != 0 and refusal and r.get('rc') < 128:
        v['class'] = 3
        v['why'] = 'refused by name (rc %s, %d steps): %s' % (r.get('rc'), steps, refusal)
    else:
        v['class'] = None
        v['why'] = 'NOT a refusal (rc %s, %d steps; %s): needs the OpenFOAM arms to be judged' % (
            r.get('rc'), steps, ' | '.join(tail)[:300])
    return finish(work, v)


def finish(work, v):
    tag = '' if v.get('arm', 'brae') == 'brae' else '-' + v['arm']
    with open(os.path.join(work, 'verdict%s.json' % tag), 'w') as f:
        json.dump(v, f, indent=1)
    md = ['# %s' % v.get('setup'), '', '- class: **%s**' % v.get('class'), '- why: %s' % v.get('why'),
          '- OpenFOAM base: %s' % json.dumps((v.get('openfoam_runs') or {}).get('of')),
          '- brae: %s, last write %s' % (json.dumps(v.get('brae_run')), v.get('brae_last_write')),
          '- frozen rule sha256 %s' % v.get('frozen_sha256')]
    if v.get('per_write_worst'):
        md += ['', '| quantity | worst write | d(brae, of) | envelope | ratio | ceiling |', '|---|---|---|---|---|---|']
        for f, w in sorted(v['per_write_worst'].items()):
            md.append('| %s | %s | %.3g | %.3g | %.2f | %.3g |' % (f, w['write'], w['d'], w['envelope'], w['ratio'],
                                                                   w['ceiling']))
    with open(os.path.join(work, 'verdict%s.md' % tag), 'w') as f:
        f.write('\n'.join(md) + '\n')
    print('%s class %s: %s' % (v.get('setup'), v.get('class'), v.get('why')))
    return 0 if v.get('class') == 1 else 1


def main():
    cmd, work = sys.argv[1], sys.argv[2]
    if cmd == 'freeze':
        rec = freeze(work)
        print('%s frozen: class %s, horizon %s, %d writes' % (rec.get('setup'), rec.get('class'), rec.get('horizon'),
                                                               len(rec.get('writes', []))))
        return 0
    if cmd == 'judge':
        if not os.path.exists(os.path.join(work, 'frozen.json')):
            if run_record(os.path.join(work, 'of')) is None and run_record(os.path.join(work, 'brae')) is not None:
                return refusal_only(work)
            print('compare.py: no frozen.json in %s: freeze first, from OpenFOAM alone' % work)
            return 2
        return judge(work, sys.argv[3] if len(sys.argv) > 3 else 'brae')
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main())
