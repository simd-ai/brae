#!/usr/bin/env python3
"""coord.py -- run one frozen list of ctest tests on several machines, and judge it as one ctest run.

    coord.py --tests SELECTED.json --out DIR --worker NAME=DIR:KIND ... [--times KIND=FILE ...]
             [--placement tools/dist/placement.json] [--resources tools/dist/resources.json] [--authoritative KIND]

SELECTED.json is `ctest --show-only=json-v1` with the run's own selection (for gpu-full: -LE 'known-red|diagnostic')
from the coordinator's build: the frozen list. Nothing outside it runs and everything in it must end with exactly one
accepted result. Each --worker is a directory tools/dist/worker.py serves (a remote machine's is mirrored by the
relay), and the kind of machine it is (gb10, x86-h100): placement says which kinds may judge which tests.

Order: longest first by the measured time on that kind of machine (--times; a test never measured on a kind takes
its time on another kind scaled by the median ratio, else DEFAULT_S). A test of 30 s or more is a batch of its own;
shorter ones are batched up to 30-90 s, and smaller batches near the end so the last ones finish together. A worker
holds at most its slots plus one batch: a free slot takes the next batch at once and the rest stay here, so a test
waits for the first free slot of any machine that may run it, not for one machine's queue.

Results. A test passes when its ctest result is a pass. A failure is final. A skip from a machine that is not the
authoritative kind runs again on the authoritative kind, and stands only if it skips there too. A test the worker
did not report (missing), a batch the worker could not run, and the batches of a machine that stopped beating run
once more on another machine; a second loss fails the test. The run fails on any failure, any test without a result,
any result twice, any result for a test outside the list and any skip the authoritative kind did not confirm.

Writes DIR/summary.json (every test: result, seconds, machine, batch, attempts; every batch; every machine), DIR/
junit.xml (one testcase per test, from the machine that judged it) and DIR/report.txt. Exit 0 only on a full pass.
"""
import argparse
import glob
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'of_refs'))
import ofrefs  # noqa: E402

OFREFS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'of_refs', 'ofrefs.py')

DEFAULT_S = 60.0
SOLO_S = 30.0               # a test this long is a batch of its own
BATCH_S = (30.0, 90.0)      # the batch size for shorter tests, shrinking to TAIL_S near the end
TAIL_S = 8.0
LOST_S = 120.0              # a machine whose heartbeat is this old has stopped
PREFETCH = 1                # batches a machine holds beyond its slots
PART_BYTES = 16 << 20       # a record pack is cut into parts of this size: the relay holds a whole file in memory
NAME = re.compile(r'[^\s/\\]+')        # what tools/dist/worker.py can select exactly


def now():
    return time.time()


def usage_summary(samples):
    """mean CPU busy %, GPU %, GPU memory-controller % and GPU W over a machine's samples (worker.py Usage), and the
    share of samples with the GPU busy at all"""
    out = {'samples': len(samples)}
    for i, k in ((1, 'cpu_pct'), (2, 'gpu_pct'), (3, 'gpu_mem_pct'), (5, 'gpu_w')):
        v = [x[i] for x in samples if x[i] is not None]
        out[k] = round(sum(v) / len(v), 1) if v else None
    g = [x[2] for x in samples if x[2] is not None]
    out['gpu_busy_share'] = round(sum(1 for v in g if v > 0) / len(g), 3) if g else None
    return out


def write_json(path, doc):
    tmp = os.path.join(os.path.dirname(path), '.' + os.path.basename(path))
    with open(tmp, 'w') as f:
        json.dump(doc, f, indent=1)
    os.rename(tmp, path)


def load_times(path):
    """{name: seconds} from a [[name, status, seconds]] list, a {name: seconds} map or a coord summary.json"""
    doc = json.load(open(path))
    out = {}
    if isinstance(doc, dict) and 'tests' in doc and isinstance(doc['tests'], dict):
        for n, r in doc['tests'].items():
            if r.get('secs'):
                out[n] = float(r['secs'])
    elif isinstance(doc, dict):
        out = {n: float(s) for n, s in doc.items() if s}
    else:
        for row in doc:
            if row[2]:
                out[row[0]] = float(row[2])
    return out


class Test:
    def __init__(self, t):
        self.name = t['name']
        props = {p['name']: p['value'] for p in t.get('properties', [])}
        self.labels = list(props.get('LABELS') or [])
        self.locks = set(props.get('RESOURCE_LOCK') or [])
        self.units = int(props.get('PROCESSORS') or 1)
        self.exclusive = bool(props.get('RUN_SERIAL'))
        self.no_mps = False         # runs on a GPU context of its own, never a shared MPS server (resources.json)
        self.depends = list(props.get('DEPENDS') or [])
        self.kinds = None           # the kinds that may judge it (placement)
        self.est = {}
        self.state = 'pending'      # pending, running, done
        self.only = None            # a kind this test must run on next (an unconfirmed skip)
        self.avoid = set()          # machines it must not go back to
        self.attempts = []          # (machine, batch, result)
        self.result = None


class Machine:
    def __init__(self, name, d, kind):
        self.name, self.dir, self.kind = name, d, kind
        self.ident = None
        self.up_at = None
        self.lost = False
        self.inflight = {}          # batch id -> batch
        self.busy_s = 0.0
        self.seen = set()
        self.shipped = set()        # record paths sent to this machine
        self.pack_of = {}           # record path -> the batch whose pack carried it here
        self.pack_parts = {}        # batch id -> its pack's parts
        self.usage = []             # worker.py Usage samples, from the batches' results
        self.released = None        # when it was told to stop: nothing left for it (Coordinator.release_idle)

    def slots(self):
        return int(self.ident.get('slots') or 1) if self.ident else 0


class Coordinator:
    def __init__(self, a):
        self.a = a
        sel = json.load(open(a.tests))
        self.tests = {}
        for t in sel['tests']:
            if not NAME.fullmatch(t['name']):
                sys.exit('coord: a test name ctest -R cannot select exactly: %r' % t['name'])
            self.tests[t['name']] = Test(t)
        # DEPENDS on a build target is ignored by ctest too; on another test it orders them on one machine, which
        # batches spread over machines cannot keep
        deps = sorted('%s -> %s' % (n, d) for n, t in self.tests.items() for d in t.depends if d in self.tests)
        if deps:
            sys.exit('coord: tests that depend on other tests cannot be distributed: ' + ', '.join(deps))
        self.order = list(self.tests)
        self.elsewhere = set(open(a.judged_elsewhere).read().split()) if a.judged_elsewhere else set()
        self.elsewhere |= {n for n, t in self.tests.items() if set(t.labels) & set(a.judged_label or [])}
        self.machines = []
        self.batches = {}
        self.next_batch = 0
        # --refs-store/--refs-manifest/--refs-index KIND=...: the trusted records shipped to that kind's machines
        self.refs, self.refs_failed, self.refs_bytes, self.batch_rels, self.refs_collected = {}, [], 0, {}, 0
        self.costs, self.unshipped = {}, {}     # record -> (seconds, bytes); (machine, record) -> (seconds, bytes)
        if getattr(a, 'refs_min_gain', 0) and a.refs != 'replay':
            raise SystemExit('--refs-min-gain needs --refs replay: a record not sent runs OpenFOAM there')
        for opt in ('refs_store', 'refs_manifest', 'refs_index'):
            for spec in getattr(a, opt) or []:
                kind, path = spec.split('=', 1)
                self.refs.setdefault(kind, {})[opt[5:]] = path
        for kind, r in self.refs.items():
            if set(r) != {'store', 'manifest', 'index'}:
                raise SystemExit('kind %s: --refs-store, --refs-manifest and --refs-index go together' % kind)
            r['index'] = json.load(open(r['index']))
        for spec in a.worker or []:
            name, rest = spec.split('=', 1)
            d, kind = rest.rsplit(':', 1)
            self.add_machine(name, d, kind)
        # --pool ROOT:KIND: every directory under ROOT is a machine of that kind, whenever it appears
        self.pools = [tuple(p.rsplit(':', 1)) for p in a.pool or []]
        self.kinds = sorted({m.kind for m in self.machines} | {k for _, k in self.pools})
        self.events = []
        self.t0 = a.t0 or now()
        self.unexpected = []
        self.duplicates = []
        self.late = []
        self.place()
        self.estimate()

    # -------------------------------------------------------------------------------------------- placement, times
    def place(self):
        pl = json.load(open(self.a.placement)) if self.a.placement else {}
        only = {k: set(v) for k, v in (pl.get('only') or {}).items()}          # kind -> tests that run only there
        label_only = pl.get('label_only') or {}                                # label -> kind
        never = {k: set(v) for k, v in (pl.get('never') or {}).items()}        # kind -> tests it must not judge
        allow = {k: set(v) for k, v in (pl.get('allow') or {}).items()}        # kind -> the only tests it may judge
        inv = {}
        if self.a.inventory:
            inv = {t['name']: t for t in json.load(open(self.a.inventory))['tests']}
        paths = {}
        for n in self.tests:
            for w in (inv.get(n, {}).get('writes_evidence') or []):
                p = w.get('path', '').split(' ')[0]
                if p:
                    paths.setdefault(p, set()).add(n)
        for n, t in self.tests.items():
            # the CPUs a test keeps busy: its MPI ranks, and the OpenFOAM runs a gate starts at once (BRAE_GATE_JOBS)
            row = inv.get(n, {})
            nums = [t.units] + list((row.get('internal_parallel') or {}).get('gate_jobs_default') or [])
            for k in ('openfoam_np', 'brae_np'):
                nums += [int(x) for x in (row.get('mpi') or {}).get(k) or [] if str(x).isdigit()]
            t.units = max(nums)
        for p, ns in paths.items():
            if len(ns) > 1:                 # a fixed scratch path two tests write: never at once on one machine
                for n in ns:
                    self.tests[n].locks.add('path:' + p)
        res = json.load(open(self.a.resources)) if self.a.resources else {}
        for n, t in self.tests.items():
            t.units = max(t.units, int((res.get('units') or {}).get(n) or 1))
            t.locks |= set((res.get('locks') or {}).get(n) or [])
            t.no_mps = n in (res.get('no_mps') or {})
        for t in self.tests.values():
            ks = set(self.kinds)
            for k, ns in only.items():
                if t.name in ns:
                    ks &= {k}
            for lab, k in label_only.items():
                if lab in t.labels:
                    ks &= {k}
            for k, ns in never.items():
                if t.name in ns:
                    ks.discard(k)
            for k, ns in allow.items():
                if t.name not in ns:
                    ks.discard(k)
            t.kinds = ks

    def estimate(self):
        times = {}
        specs = list(self.a.times or [])
        if self.a.keep_times:
            specs += ['%s=%s' % (f[:-5], os.path.join(self.a.keep_times, f))
                      for f in sorted(os.listdir(self.a.keep_times)) if f.endswith('.json')] \
                if os.path.isdir(self.a.keep_times) else []
        for spec in specs:
            k, path = spec.split('=', 1)
            times.setdefault(k, {}).update(load_times(path))
        ratio = {}
        for k in self.kinds:
            for k2 in times:
                if k2 == k or k not in times:
                    continue
                both = [times[k][n] / times[k2][n] for n in times[k] if n in times[k2] and times[k2][n] > 1]
                if len(both) >= 10:
                    ratio[(k, k2)] = statistics.median(both)
        for t in self.tests.values():
            for k in self.kinds:
                if t.name in times.get(k, {}):
                    t.est[k] = times[k][t.name]
                    continue
                for k2 in times:
                    if t.name in times[k2] and (k, k2) in ratio:
                        t.est[k] = times[k2][t.name] * ratio[(k, k2)]
                        break
                else:
                    t.est[k] = next((times[k2][t.name] for k2 in times if t.name in times[k2]), DEFAULT_S)
        self.order.sort(key=lambda n: -max(self.tests[n].est.values() or [DEFAULT_S]))

    # ------------------------------------------------------------------------------------------------- dispatch
    def log(self, ev, **kw):
        kw.update(ev=ev, t=round(now() - self.t0, 3))
        self.events.append(kw)

    def eligible(self, t, m):
        if t.state != 'pending' or m.name in t.avoid or m.kind not in t.kinds:
            return False
        if t.only and m.kind != t.only:
            return False
        return t.name in m.ident['tests_set']

    def remaining(self, kind):
        return sum(t.est.get(kind, DEFAULT_S) for t in self.tests.values() if t.state != 'done')

    def make_batch(self, m):
        held = {}
        for b in m.inflight.values():
            for lk in b['locks']:
                held[lk] = held.get(lk, 0) + 1
        cap = lambda lk: int((m.ident.get('lock_capacity') or {}).get(lk, 1))        # noqa: E731 - worker --gpu-share
        # --long-per-machine K: at most K tests of --long-s or more at once here, so a machine up before the others
        # does not take every long test (measured: the five longest together on the first one, the longest 1.4x slower)
        k_long, s_long = getattr(self.a, 'long_per_machine', 0), getattr(self.a, 'long_s', 0)
        n_long = sum(1 for b in m.inflight.values() if b.get('long'))
        is_long = lambda t: bool(k_long) and t.est[m.kind] >= s_long                 # noqa: E731
        blocked = lambda t: any(held.get(lk, 0) >= cap(lk) for lk in t.locks) or (is_long(t) and n_long >= k_long)  # noqa: E731
        cands = [self.tests[n] for n in self.order if self.eligible(self.tests[n], m)]
        if not cands:
            return None
        # a test only this kind may judge goes first: the others can wait for any machine. A test behind a lock is due
        # as early as its lock's remaining chain is long: the tests of one lock run one at a time on each machine, so
        # the chain, spread over this kind's machines, must start at once to end with everything else
        live = sum(1 for x in self.machines if x.kind == m.kind and x.ident and not x.lost) or 1
        chain = {}
        for t in cands:
            for lk in t.locks:
                chain[lk] = chain.get(lk, 0.0) + t.est[m.kind]
        due = lambda t: max([t.est[m.kind]] + [chain[lk] / (live * cap(lk)) for lk in t.locks])     # noqa: E731
        cands.sort(key=lambda t: (len(t.kinds) > 1, -due(t)))
        first = next((t for t in cands if not blocked(t) and (not t.exclusive or not m.inflight)), None)
        if first is None:
            return None
        batch = [first]
        total = first.est[m.kind]
        slots_all = sum(x.slots() for x in self.machines if x.ident and not x.lost) or 1
        tail = self.remaining(m.kind) / slots_all < 3 * BATCH_S[0]
        target = TAIL_S if tail else BATCH_S[0]
        if total < SOLO_S and not first.exclusive:
            locks = set(first.locks)
            for t in cands:
                if total >= target or t is first or t.exclusive or t.est[m.kind] >= SOLO_S:
                    continue
                if blocked(t):
                    continue
                if total + t.est[m.kind] > BATCH_S[1]:
                    continue
                batch.append(t)
                locks |= t.locks
                total += t.est[m.kind]
        bid = 'b%05d' % self.next_batch
        self.next_batch += 1
        b = {'id': bid, 'tests': [t.name for t in batch], 'units': max(t.units for t in batch),
             'exclusive': any(t.exclusive for t in batch), 'locks': sorted(set().union(*[t.locks for t in batch])),
             'est': round(total, 1), 'machine': m.name, 'queued': round(now() - self.t0, 3),
             'long': any(is_long(t) for t in batch)}
        for t in batch:
            t.state = 'running'
        self.batches[bid] = b
        m.inflight[bid] = b
        spec = {k: b[k] for k in ('id', 'tests', 'units', 'exclusive', 'locks')}
        if any(t.no_mps for t in batch):
            spec['no_mps'] = [t.name for t in batch if t.no_mps]
        if self.a.refs:
            spec['refs'] = self.a.refs
            if self.a.refs == 'generate':
                spec['collect'] = True      # the records go back: for --refs-collect, or for the CI scaler to publish
            after = self.refs_after(m, bid, batch)
            if after:
                spec['refs_after'] = after
            parts = self.ship_refs(m, bid, batch)
            if parts:
                spec['refs_parts'] = parts
        write_json(os.path.join(m.dir, 'queue', bid + '.json'), spec)
        self.log('queued', batch=bid, machine=m.name, n=len(batch), est=b['est'])
        return b

    def fill(self):
        for m in self.machines:
            if m.ident is None or m.lost or m.released:
                continue
            while len(m.inflight) < m.slots() + (self.a.prefetch if self.a.prefetch is not None else PREFETCH):
                if self.make_batch(m) is None:
                    break

    # -------------------------------------------------------------------------------------------------- results
    def poll_machine(self, m):
        if m.ident is None:
            p = os.path.join(m.dir, 'identity.json')
            if os.path.exists(p):
                try:
                    ident = json.load(open(p))
                except ValueError:
                    return
                if self.a.commit and ident.get('commit') != self.a.commit:
                    self.log('refused', machine=m.name, why='commit %s, not %s' % (ident.get('commit'), self.a.commit))
                    m.lost = True
                    return
                ident['tests_set'] = set(ident.get('tests') or [])
                m.ident = ident
                m.up_at = now()
                self.log('up', machine=m.name, kind=m.kind, slots=m.slots(), arch=ident.get('arch'),
                         gpu=ident.get('gpu'), build=ident.get('build', '')[:12])
            return
        if m.lost:
            return
        for p in sorted(glob.glob(os.path.join(m.dir, 'done', 'b*.json'))):
            bid = os.path.basename(p)[:-5]
            if bid in m.seen:
                continue
            try:
                doc = json.load(open(p))
            except ValueError:
                continue
            m.seen.add(bid)
            self.take(m, bid, doc)
        try:
            beat = float(open(os.path.join(m.dir, 'heartbeat')).read())
        except (OSError, ValueError):
            beat = m.up_at
        if now() - max(beat, m.up_at) > self.a.lost and not (m.released and not m.inflight):
            self.lose(m, 'no heartbeat for %.0f s' % (now() - max(beat, m.up_at)))   # a released worker exits

    def lose(self, m, why):
        m.lost = True
        self.log('lost', machine=m.name, why=why, inflight=sorted(m.inflight))
        for bid, b in list(m.inflight.items()):
            b['revoked'] = why
            for n in b['tests']:
                self.retry(self.tests[n], m, bid, 'lost')
        m.inflight.clear()

    def retry(self, t, m, bid, why, only=None):
        if t.state == 'done':
            return
        t.attempts.append({'machine': m.name, 'batch': bid, 'result': why})
        losses = sum(1 for x in t.attempts if x['result'] in ('lost', 'missing', 'error'))
        if losses >= 2:
            self.final(t, 'failed', None, why='%s twice' % why)
            return
        t.avoid.add(m.name)
        t.only = only or t.only
        t.state = 'pending'

    def take(self, m, bid, doc):
        b = self.batches.get(bid)
        if b is None or b.get('machine') != m.name:
            self.unexpected.append({'machine': m.name, 'batch': bid})
            return
        if bid not in m.inflight:
            self.late.append({'machine': m.name, 'batch': bid})
            return
        del m.inflight[bid]
        b['done'] = round(now() - self.t0, 3)
        b['wall'] = doc.get('wall')
        b['waited'] = doc.get('waited')
        m.busy_s += doc.get('wall') or 0
        u = doc.get('usage')
        if isinstance(u, list):
            m.usage += [x for x in u[:10000] if isinstance(x, list) and len(x) == 6
                        and all(v is None or isinstance(v, (int, float)) for v in x)]
        if doc.get('error') or not isinstance(doc.get('tests'), dict):
            b['error'] = doc.get('error') or 'no tests in the result'
            m.shipped -= set(self.batch_rels.get(bid, ()))     # it may not hold them: a retry sends them again
            for r in self.batch_rels.get(bid, ()):
                m.pack_of.pop(r, None)
            for n in b['tests']:
                self.retry(self.tests[n], m, bid, 'error')
            return
        for n, r in doc['tests'].items():
            if n not in b['tests']:
                self.unexpected.append({'machine': m.name, 'batch': bid, 'test': n})
        if self.a.refs_collect and self.a.refs == 'generate':
            self.collect_refs(m, bid, doc)
        for n in b['tests']:
            t = self.tests[n]
            r = doc['tests'].get(n) or {'status': 'missing'}
            st = r.get('status')
            if st == 'missing':
                self.retry(t, m, bid, 'missing')
            elif st == 'skipped' and self.a.authoritative and m.kind != self.a.authoritative \
                    and self.a.authoritative in self.kinds:
                t.attempts.append({'machine': m.name, 'batch': bid, 'result': 'skipped', 'secs': r.get('secs')})
                self.retry_skip(t, m, bid)
            elif st in ('passed', 'failed', 'skipped'):
                self.final(t, st, m, bid=bid, secs=r.get('secs'), wall=r.get('wall'))
            else:
                self.retry(t, m, bid, 'error')

    def retry_skip(self, t, m, bid):
        t.avoid.add(m.name)
        t.only = self.a.authoritative
        t.kinds = t.kinds | {self.a.authoritative}
        t.state = 'pending'

    def final(self, t, st, m, bid=None, secs=None, wall=None, why=None):
        if t.state == 'done':
            self.duplicates.append({'test': t.name, 'machine': m.name if m else None, 'batch': bid})
            return
        t.state = 'done'
        t.result = {'status': st, 'secs': secs, 'wall': wall, 'machine': m.name if m else None,
                    'kind': m.kind if m else None, 'batch': bid, 'why': why}
        if m:
            t.attempts.append({'machine': m.name, 'batch': bid, 'result': st, 'secs': secs})

    # ---------------------------------------------------------------------------------------------------- run
    def unplaceable(self):
        bad = []
        for t in self.tests.values():
            if t.state == 'done':
                continue
            live = [m for m in self.machines if not m.lost and m.kind in t.kinds and m.name not in t.avoid
                    and (not t.only or m.kind == t.only)]
            if not live or (all(m.ident for m in live) and not any(t.name in m.ident['tests_set'] for m in live)):
                bad.append(t)
        return bad

    def ship_refs(self, m, bid, batch):
        """In replay or strict mode, the records of the batch's tests this machine has not had yet, packed (a tar with
        their manifest lines, tools/of_refs pack_records) and cut into queue/<batch>.a<k>.tar parts written before the
        batch, so the relay sends them first. A pack that fails leaves those tests without records (replay then runs
        OpenFOAM, strict fails them) and is named in the summary."""
        refs = self.refs.get(m.kind)
        if not refs or self.a.refs not in ('replay', 'strict'):
            return 0
        rels = sorted({r for t in batch for r in refs['index'].get(t.name, [])} - m.shipped)
        gain = getattr(self.a, 'refs_min_gain', 0)
        if gain and any(t.est[m.kind] >= getattr(self.a, 'long_s', 400) for t in batch):
            # a long test's OpenFOAM run, fresh, lengthens the run itself: worth more bytes (to one machine, not all)
            gain = min(gain, getattr(self.a, 'refs_min_gain_long', gain) or gain)
        if gain:
            keep = []
            for r in rels:
                secs, size = self.record_cost(refs['store'], r)
                if secs * 2**30 >= gain * size:
                    keep.append(r)
                else:
                    self.unshipped[(m.name, r)] = (secs, size)
            rels = keep
        if not rels:
            return 0
        buf = io.BytesIO()
        try:
            rc = ofrefs.pack_records(refs['store'], refs['manifest'], rels, out=buf)
        except Exception as e:      # noqa: BLE001 - a store that cannot be read is reported, not fatal to the run
            rc = 'error: %s' % e
        if rc != 0:
            self.refs_failed.append({'batch': bid, 'machine': m.name, 'tests': [t.name for t in batch], 'why': rc})
            self.log('refs_pack_failed', batch=bid, machine=m.name, why=str(rc))
            return 0
        data = buf.getvalue()
        n = 0
        for k in range(0, len(data), PART_BYTES):
            p = os.path.join(m.dir, 'queue', '%s.a%03d.tar' % (bid, n))
            with open(p + '.tmp', 'wb') as f:
                f.write(data[k:k + PART_BYTES])
            os.rename(p + '.tmp', p)
            n += 1
        m.shipped |= set(rels)
        m.pack_of.update((r, bid) for r in rels)
        m.pack_parts[bid] = n
        self.batch_rels[bid] = rels
        self.refs_bytes += len(data)
        self.log('refs_shipped', batch=bid, machine=m.name, records=len(rels), bytes=len(data), parts=n)
        return n

    def record_cost(self, root, rel):
        """(the seconds its OpenFOAM run took when it was recorded, the bytes of its files in the store): a record
        that cannot be read costs nothing to send, so pack_records names what is wrong with it"""
        c = self.costs.get(rel)
        if c is None:
            p = os.path.join(root, rel)
            try:
                e = json.loads(open(p, 'rb').read())
                files = {p, os.path.join(root, *rel.split('/')[:4], 'pathset.json')}
                files |= {os.path.join(root, 'blobs', h[:2], h + '.z') for h in ofrefs.record_blobs(e)}
                c = (float(e['secs']), sum(os.path.getsize(f) for f in files))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                c = (float('inf'), 0)
            self.costs[rel] = c
        return c

    def refs_after(self, m, bid, batch):
        """{batch: parts} of the packs still in flight to this machine that carry records the batch's tests need: two
        batches holding records in common may run at once (a lock shared under MPS), and only the first carries them,
        so the worker unpacks those packs before it runs this batch (worker.py ensure_refs)."""
        refs = self.refs.get(m.kind)
        if not refs or self.a.refs not in ('replay', 'strict'):
            return {}
        deps = {m.pack_of[r] for t in batch for r in refs['index'].get(t.name, []) if r in m.pack_of} - {bid}
        return {d: m.pack_parts[d] for d in sorted(deps) if d in m.inflight and d in m.pack_parts}

    def collect_refs(self, m, bid, doc):
        """A generate batch's records, sent back as done/<batch>.d/refs.a<k>.tar parts: joined and unpacked into
        REFS_COLLECT/<kind> (tools/of_refs unpack: every path, line and record checked). They are not published: that
        is ofrefs.py publish into the trusted store, a separate step. A batch whose records do not come or do not
        check keeps its verdicts and is named in the summary."""
        why = doc.get('refs_error')
        n = doc.get('refs_parts')
        if why is None and not isinstance(n, int):
            why = 'the worker sent no records (no collect support?)'
        if why is None and n:
            d = os.path.join(m.dir, 'done', bid + '.d')
            parts = [os.path.join(d, 'refs.a%03d.tar' % k) for k in range(n)]
            dst = os.path.join(self.a.refs_collect, m.kind)
            os.makedirs(dst, exist_ok=True)
            if not all(os.path.exists(p) for p in parts):
                why = 'parts missing'
            else:
                tar = os.path.join(dst, '.%s-%s.tar' % (m.name, bid))
                with open(tar, 'wb') as out:
                    for p in parts:
                        with open(p, 'rb') as f:
                            shutil.copyfileobj(f, out)
                rc = subprocess.run([sys.executable, OFREFS, 'unpack', os.path.join(dst, 'store'),
                                     os.path.join(dst, 'collected.txt'), tar], capture_output=True, text=True)
                os.unlink(tar)
                if rc.returncode != 0:
                    why = 'unpack: ' + (rc.stderr.strip().splitlines() or ['exit %d' % rc.returncode])[-1]
                else:
                    self.refs_collected += doc.get('refs_records') or 0
                    self.refs_bytes += sum(os.path.getsize(p) for p in parts)
                    for p in parts:
                        os.unlink(p)
        if why:
            self.refs_failed.append({'batch': bid, 'machine': m.name, 'tests': list(doc.get('tests') or []),
                                     'why': why})
            self.log('refs_collect_failed', batch=bid, machine=m.name, why=why)

    def add_machine(self, name, d, kind):
        os.makedirs(os.path.join(d, 'queue'), exist_ok=True)
        m = Machine(name, d, kind)
        # a machine kept from an earlier run (--keep-machines): its results are not this run's, and no batch id of
        # this run repeats one of them
        old = {os.path.basename(p).split('.')[0] for sub in ('queue', 'claimed', 'done')
               for p in glob.glob(os.path.join(d, sub, 'b[0-9]*.json'))}
        m.seen |= old
        ids = [int(x[1:]) for x in old if x[1:].isdigit()]
        if ids:
            self.next_batch = max(self.next_batch, max(ids) + 1)
        self.machines.append(m)
        return m

    def join(self):
        known = {m.dir for m in self.machines}
        for root, kind in self.pools:
            for n in sorted(os.listdir(root)) if os.path.isdir(root) else []:
                d = os.path.join(root, n)
                if os.path.isdir(d) and d not in known and NAME.fullmatch(n):
                    m = self.add_machine(n, d, kind)
                    self.log('joined', machine=n, kind=kind, earlier_batches=len(m.seen))

    def run(self):
        deadline = self.t0 + self.a.deadline if self.a.deadline else None
        while True:
            self.join()
            for m in self.machines:
                self.poll_machine(m)
            for t in self.unplaceable():
                if not self.pools and all(m.ident or m.lost for m in self.machines):
                    self.final(t, 'failed', None, why='no machine may run it')
            drained = self.drained()
            if not drained:
                self.fill()
                self.release_idle()
            if all(t.state == 'done' for t in self.tests.values()):
                break
            if drained and not any(m.inflight for m in self.machines if not m.lost):
                for t in self.tests.values():
                    if t.state != 'done':
                        self.final(t, 'failed', None, why='the run was drained: %s' % drained)
                break
            if self.machines and not self.pools and not any(not m.lost for m in self.machines):
                for t in self.tests.values():
                    if t.state != 'done':
                        self.final(t, 'failed', None, why='every machine stopped')
                break
            if deadline and now() > deadline:
                for t in self.tests.values():
                    if t.state != 'done':
                        self.final(t, 'failed', None, why='the run ran out of time')
                break
            time.sleep(self.a.poll)
        if not self.a.keep_machines:
            for m in self.machines:
                open(os.path.join(m.dir, 'queue', 'STOP'), 'w').close()
        return self.report()

    def release_idle(self):
        """Once every test has a machine or a verdict, a machine with nothing in flight is told to stop, so a rented one
        ends instead of waiting, paid, for the last test elsewhere. One machine stays while a test is out, for a test
        that must run again (a machine lost, a batch in error)."""
        if self.a.keep_machines or any(t.state == 'pending' for t in self.tests.values()):
            return
        for m in self.machines:
            live = [x for x in self.machines if x.ident and not x.lost and not x.released]
            if m in live and not m.inflight and len(live) > 1:
                m.released = round(now() - self.t0, 3)
                open(os.path.join(m.dir, 'queue', 'STOP'), 'w').close()
                self.log('released', machine=m.name)

    def drained(self):
        """--drain FILE: once it exists, no new batch; what is in flight ends, the rest fails with the file's reason"""
        if not self.a.drain or not os.path.exists(self.a.drain):
            return ''
        if not getattr(self, 'drain_why', ''):
            try:
                why = open(self.a.drain, errors='replace').read().strip().splitlines()
            except OSError:
                why = []
            self.drain_why = (why[0][:200] if why else '') or 'no reason given'
            self.log('drain', why=self.drain_why, inflight=sum(len(m.inflight) for m in self.machines if not m.lost))
        return self.drain_why

    def report(self):
        a = self.a
        os.makedirs(a.out, exist_ok=True)
        tests = {n: dict(t.result or {}, attempts=t.attempts, kinds=sorted(t.kinds)) for n, t in self.tests.items()}
        counts = {}
        for r in tests.values():
            counts[r.get('status')] = counts.get(r.get('status'), 0) + 1
        unconfirmed = [n for n, r in tests.items() if r.get('status') == 'skipped' and a.authoritative
                       and r.get('kind') != a.authoritative]
        end = now() - self.t0
        machines = []
        for m in self.machines:
            machines.append({'name': m.name, 'kind': m.kind, 'up_at': round(m.up_at - self.t0, 3) if m.up_at else None,
                             'lost': m.lost, 'busy_s': round(m.busy_s, 1), 'slots': m.slots(), 'released': m.released,
                             'tests': sum(1 for r in tests.values() if r.get('machine') == m.name),
                             'gpu': (m.ident or {}).get('gpu'), 'arch': (m.ident or {}).get('arch'),
                             'usage': usage_summary(m.usage)})
        write_json(os.path.join(a.out, 'usage.json'), {m.name: m.usage for m in self.machines})
        done = [b for b in self.batches.values() if 'done' in b]
        slowest = max(done, key=lambda b: b.get('wall') or 0) if done else None
        elsewhere = self.elsewhere
        ok = (not self.duplicates and not self.unexpected and not unconfirmed
              and all(r.get('status') in ('passed', 'skipped') or (n in elsewhere and r.get('machine'))
                      for n, r in tests.items()))
        doc = {'format': 'brae-dist-summary-1', 'ok': ok, 'judged_elsewhere': sorted(elsewhere), 'makespan_s': round(end, 1), 'counts': counts,
               'duplicates': self.duplicates, 'unexpected': self.unexpected, 'late': self.late,
               'unconfirmed_skips': unconfirmed, 'machines': machines, 'batches': self.batches, 'tests': tests,
               'events': self.events, 't0': self.t0,
               'refs': {'mode': a.refs or 'off', 'bytes': self.refs_bytes, 'collected': self.refs_collected,
                        'failed': self.refs_failed, 'min_gain': getattr(a, 'refs_min_gain', 0),
                        'unshipped': {'records': len(self.unshipped),
                                      'bytes': sum(b for _, b in self.unshipped.values()),
                                      'secs': round(sum(t for t, _ in self.unshipped.values()), 1)}}}
        write_json(os.path.join(a.out, 'summary.json'), doc)
        self.junit(tests)
        self.keep_logs(tests)
        if a.keep_times:
            self.save_times(tests)
        lines = ['tests %d: %s' % (len(tests), ', '.join('%s %d' % kv for kv in sorted(counts.items(), key=str))),
                 'makespan %.0f s from t0; %d batches; slowest batch %s %.0f s on %s' % (
                     end, len(self.batches), slowest['id'] if slowest else '-', (slowest or {}).get('wall') or 0,
                     (slowest or {}).get('machine', '-'))]
        for m in machines:
            lines.append('  %-14s %-9s up at %6s s, %4d tests, busy %7.0f s over %d slots%s' % (
                m['name'], m['kind'], m['up_at'], m['tests'], m['busy_s'], m['slots'], ' LOST' if m['lost'] else ''))
            u = m['usage']
            if u['samples']:
                lines.append('    use: CPU %s %%, GPU %s %% (busy in %s of samples), GPU memory %s %%, %s W, %d samples' % (
                    u['cpu_pct'], u['gpu_pct'], u['gpu_busy_share'], u['gpu_mem_pct'], u['gpu_w'], u['samples']))
        waits = [b['waited'] for b in done if b.get('waited') is not None]
        if waits:
            lines.append('batch wait for a slot on its machine: median %.1f s, max %.1f s' % (
                statistics.median(waits), max(waits)))
        if doc['refs']['mode'] in ('replay', 'strict'):
            un = doc['refs']['unshipped']
            lines.append('records sent: %.2f GiB%s' % (doc['refs']['bytes'] / 2**30, (
                '; not sent (under %g s of OpenFOAM per GiB): %d, %.2f GiB, %.0f s of OpenFOAM run on the machines' % (
                    doc['refs']['min_gain'], un['records'], un['bytes'] / 2**30, un['secs'])) if un['records'] else ''))
        for n, r in sorted(tests.items()):
            if r.get('status') not in ('passed', 'skipped') or n in unconfirmed:
                lines.append('  %s %s on %s %s%s' % (r.get('status'), n, r.get('machine'), r.get('why') or '',
                                                     ' (judged by its own checker)' if n in elsewhere else ''))
        for what in ('duplicates', 'unexpected', 'late'):
            if doc[what]:
                lines.append('%s: %s' % (what, doc[what][:10]))
        lines.append('VERDICT: %s' % ('pass' if ok else 'FAIL'))
        open(os.path.join(a.out, 'report.txt'), 'w').write('\n'.join(lines) + '\n')
        print('\n'.join(lines))
        return 0 if ok else 1

    def result_file(self, n, r, ext):
        """the judging machine's JUnit file (xml) or output (log) of test n, or None"""
        m = next((x for x in self.machines if x.name == r.get('machine')), None)
        if not (m and r.get('batch')):
            return None
        k = self.batches[r['batch']]['tests'].index(n)
        return os.path.join(m.dir, 'done', r['batch'] + '.d', 't%03d.%s' % (k, ext))

    def save_times(self, tests):
        """each kind's measured seconds per test, merged into --keep-times DIR/<kind>.json for the next run's order"""
        os.makedirs(self.a.keep_times, exist_ok=True)
        for k in {r.get('kind') for r in tests.values() if r.get('kind')}:
            p = os.path.join(self.a.keep_times, k + '.json')
            old = load_times(p) if os.path.exists(p) else {}
            old.update({n: round(r['secs'], 1) for n, r in tests.items() if r.get('kind') == k and r.get('secs')})
            write_json(p, old)

    def keep_logs(self, tests):
        """DIR/logs/<test>.log: each test's ctest output from the machine that judged it (known_red_check.py --log
        reads the known-red gates' from there)"""
        d = os.path.join(self.a.out, 'logs')
        os.makedirs(d, exist_ok=True)
        for n, r in tests.items():
            p = self.result_file(n, r, 'log')
            if p and os.path.exists(p):
                shutil.copyfile(p, os.path.join(d, n + '.log'))

    def junit(self, tests):
        root = ET.Element('testsuite', name='brae-dist', tests=str(len(tests)))
        nf = ns = 0
        for n in self.order:
            r = tests[n]
            case = None
            p = self.result_file(n, r, 'xml')
            if p:
                try:
                    for c in ET.parse(p).getroot().iter('testcase'):
                        if c.get('name') == n:
                            case = c
                except (OSError, ET.ParseError):
                    pass
            if case is None:
                case = ET.Element('testcase', name=n, classname=n, time=str(r.get('secs') or 0))
                if r.get('status') == 'failed':
                    ET.SubElement(case, 'failure', message=r.get('why') or 'failed')
            props = ET.SubElement(case, 'properties')
            ET.SubElement(props, 'property', name='machine', value=str(r.get('machine')))
            ET.SubElement(props, 'property', name='kind', value=str(r.get('kind')))
            nf += r.get('status') == 'failed'
            ns += r.get('status') == 'skipped'
            root.append(case)
        root.set('failures', str(nf))
        root.set('skipped', str(ns))
        ET.ElementTree(root).write(os.path.join(self.a.out, 'junit.xml'), encoding='utf-8', xml_declaration=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tests', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--worker', action='append', help='NAME=DIR:KIND')
    ap.add_argument('--pool', action='append', help='ROOT:KIND: each directory that appears under ROOT is a machine')
    ap.add_argument('--times', action='append', help='KIND=FILE')
    ap.add_argument('--keep-times', help='a directory of measured times per kind, read for the order and updated')
    ap.add_argument('--placement')
    ap.add_argument('--inventory')
    ap.add_argument('--resources', help='tools/dist/resources.json: CPUs and scratch-path locks per test')
    ap.add_argument('--authoritative', help='the kind whose skip stands (gb10)')
    ap.add_argument('--commit', help='refuse a machine whose checkout is another commit')
    ap.add_argument('--t0', type=float, help='the epoch the run counts from (the dispatch)')
    ap.add_argument('--deadline', type=float, help='seconds from t0 after which what has not run fails')
    ap.add_argument('--judged-elsewhere', help='a file of test names whose ctest failure another checker judges '
                    '(the known-red gates: tools/known_red_check.py --log); their ctest verdict does not decide the run')
    ap.add_argument('--judged-label', action='append', help='the tests with this label are judged elsewhere too')
    ap.add_argument('--poll', type=float, default=1.0)
    ap.add_argument('--refs', choices=('off', 'generate', 'replay', 'strict'),
                    help='tools/of_refs mode every batch runs in (worker.py --refs); default: the worker\'s own')
    ap.add_argument('--refs-store', action='append', help='KIND=DIR: the published tools/of_refs store whose records '
                                                          'that kind\'s machines are sent, batch by batch')
    ap.add_argument('--refs-manifest', action='append', help='KIND=FILE: its trusted manifest')
    ap.add_argument('--refs-index', action='append', help='KIND=FILE: ofrefs.py index output, the records per test')
    ap.add_argument('--long-per-machine', type=int, default=0,
                    help='at most this many tests of --long-s or more at once on a machine (0: no limit)')
    ap.add_argument('--long-s', type=float, default=400, help='a test estimated at this many seconds or more is long')
    ap.add_argument('--refs-min-gain', type=float, default=0,
                    help='with --refs replay: send a record only when its OpenFOAM run took at least this many seconds '
                         'per GiB it carries; the others run OpenFOAM on the machine, as with --refs off')
    ap.add_argument('--refs-min-gain-long', type=float, default=0,
                    help='the same for a batch holding a test of --long-s or more (0: as --refs-min-gain)')
    ap.add_argument('--refs-collect', help='with --refs generate: DIR where the records the machines made are '
                                           'gathered, per kind (DIR/<kind>/store), for ofrefs.py publish')
    ap.add_argument('--prefetch', type=int, help='batches a machine holds beyond its slots, so the records of the next '
                                                'ones cross while its slots are busy (default %d)' % PREFETCH)
    ap.add_argument('--keep-machines', action='store_true',
                    help='leave the machines serving at the end (no STOP): a next run on the same pool follows')
    ap.add_argument('--drain', help='a file whose appearance ends the run early: no new batch, what is in flight '
                                    'finishes, the rest fails with the reason in its first line (low disk, an operator)')
    ap.add_argument('--lost', type=float, default=LOST_S, help='seconds without a heartbeat before a machine is lost')
    a = ap.parse_args()
    return Coordinator(a).run()


if __name__ == '__main__':
    sys.exit(main())
