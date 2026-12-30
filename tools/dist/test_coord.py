#!/usr/bin/env python3
"""tools/dist/coord.py refuses a frozen list it cannot distribute faithfully."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest

COORD = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'coord.py')


def frozen(*tests):
    return {'kind': 'ctestInfo', 'tests': [
        {'name': n, 'properties': [{'name': 'DEPENDS', 'value': deps}] if deps else []} for n, deps in tests]}


class Coord(unittest.TestCase):
    def run_coord(self, doc):
        with tempfile.TemporaryDirectory(prefix='dist-coord-test-') as d:
            path = os.path.join(d, 'frozen.json')
            json.dump(doc, open(path, 'w'))
            return subprocess.run([sys.executable, COORD, '--tests', path, '--out', os.path.join(d, 'out'),
                                   '--deadline', '1', '--poll', '0.05'], capture_output=True, text=True, timeout=60)

    def test_a_test_that_depends_on_another_test_is_refused_by_name(self):
        p = self.run_coord(frozen(('reader', ['writer']), ('writer', [])))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('reader -> writer', p.stderr)

    def test_depends_on_a_build_target_is_ignored_as_ctest_does(self):
        p = self.run_coord(frozen(('uses_binary', ['brae_rhoSimpleFoam'])))
        self.assertNotIn('cannot be distributed', p.stderr)


    def test_records_left_behind_need_replay_not_strict(self):
        """--refs-min-gain leaves records behind to run OpenFOAM there: strict would fail those tests instead"""
        with tempfile.TemporaryDirectory(prefix='dist-coord-test-') as d:
            path = os.path.join(d, 'frozen.json')
            json.dump(frozen(('a', [])), open(path, 'w'))
            for mode, refused in (('strict', True), ('replay', False)):
                p = subprocess.run([sys.executable, COORD, '--tests', path, '--out', os.path.join(d, 'out-' + mode),
                                    '--deadline', '1', '--poll', '0.05', '--refs', mode, '--refs-min-gain', '500'],
                                   capture_output=True, text=True, timeout=60)
                self.assertEqual('--refs-min-gain needs --refs replay' in p.stderr, refused, p.stderr)


class Drain(unittest.TestCase):
    """--drain: a run ended early (low disk, an operator) keeps what finished and fails the rest by name."""

    def test_no_batch_after_the_drain_and_the_rest_fails_with_its_reason(self):
        names = ['t%02d' % i for i in range(8)]
        with tempfile.TemporaryDirectory(prefix='dist-drain-test-') as d:
            path = os.path.join(d, 'frozen.json')
            json.dump(frozen(*[(n, []) for n in names]), open(path, 'w'))
            m = os.path.join(d, 'pool', 'm1')
            os.makedirs(os.path.join(m, 'queue'))
            os.makedirs(os.path.join(m, 'done'))
            json.dump({'tests': names, 'slots': 1}, open(os.path.join(m, 'identity.json'), 'w'))
            drain = os.path.join(d, 'drain')
            stop = threading.Event()
            served = []

            def machine():      # one slot: each batch passes after 0.2 s; the drain comes with the first result
                while not stop.is_set():
                    open(os.path.join(m, 'heartbeat'), 'w').write('%f' % time.time())
                    for q in sorted(os.listdir(os.path.join(m, 'queue'))):
                        if not q.endswith('.json') or q in served:
                            continue
                        spec = json.load(open(os.path.join(m, 'queue', q)))
                        time.sleep(0.2)
                        res = {'id': spec['id'], 'wall': 0.2,
                               'tests': {n: {'status': 'passed', 'secs': 0.2} for n in spec['tests']}}
                        json.dump(res, open(os.path.join(m, 'done', '.tmp'), 'w'))
                        os.rename(os.path.join(m, 'done', '.tmp'), os.path.join(m, 'done', q))
                        served.append(q)
                        if not os.path.exists(drain):
                            open(drain, 'w').write('free disk 31 GB, under 35\n')
                        break
                    time.sleep(0.02)
            th = threading.Thread(target=machine, daemon=True)
            th.start()
            p = subprocess.run([sys.executable, COORD, '--tests', path, '--out', os.path.join(d, 'out'),
                                '--pool', os.path.join(d, 'pool') + ':x86', '--drain', drain, '--deadline', '60',
                                '--poll', '0.05'], capture_output=True, text=True, timeout=90)
            stop.set()
            th.join(5)
            summary = json.load(open(os.path.join(d, 'out', 'summary.json')))
            queued = sorted(q for q in os.listdir(os.path.join(m, 'queue')) if q.endswith('.json'))
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        res = summary['tests']
        passed = [n for n in names if res[n]['status'] == 'passed']
        drained = [n for n in names if res[n]['status'] == 'failed']
        self.assertEqual(sorted(passed + drained), names)
        self.assertTrue(passed and drained, res)
        for n in drained:
            self.assertEqual(res[n]['why'], 'the run was drained: free disk 31 GB, under 35')
        self.assertEqual(queued, sorted(served), 'every batch queued was served and taken; none after the drain')
        ev = [e for e in summary['events'] if e.get('ev') == 'drain']
        self.assertEqual(len(ev), 1, summary['events'])


class LockCapacity(unittest.TestCase):
    """A machine's identity may let N batches hold one lock at once (worker.py --gpu-share under MPS): brae_gpu tests
    then run N at a time there, and one at a time on a machine that names no capacity."""

    def peak(self, capacity):
        names = ['g%d' % i for i in range(4)]
        doc = {'kind': 'ctestInfo', 'tests': [{'name': n, 'properties': [{'name': 'RESOURCE_LOCK', 'value': ['brae_gpu']}]}
                                              for n in names]}
        with tempfile.TemporaryDirectory(prefix='dist-lockcap-test-') as d:
            path = os.path.join(d, 'frozen.json')
            json.dump(doc, open(path, 'w'))
            m = os.path.join(d, 'pool', 'm1')
            os.makedirs(os.path.join(m, 'queue'))
            os.makedirs(os.path.join(m, 'done'))
            ident = {'tests': names, 'slots': 4}
            if capacity:
                ident['lock_capacity'] = {'brae_gpu': capacity}
            json.dump(ident, open(os.path.join(m, 'identity.json'), 'w'))
            stop = threading.Event()
            started, peak = {}, [0]

            def machine():      # four slots: each batch passes 0.4 s after it is queued
                while not stop.is_set():
                    open(os.path.join(m, 'heartbeat'), 'w').write('%f' % time.time())
                    for q in os.listdir(os.path.join(m, 'queue')):
                        if q.endswith('.json') and not q.startswith('.') and q not in started:   # not write_json's temporary
                            started[q] = time.time()
                    running = [q for q in started if not os.path.exists(os.path.join(m, 'done', q))]
                    peak[0] = max(peak[0], len(running))
                    for q in running:
                        if time.time() - started[q] > 0.4:
                            spec = json.load(open(os.path.join(m, 'queue', q)))
                            res = {'id': spec['id'], 'wall': 0.4,
                                   'tests': {n: {'status': 'passed', 'secs': 0.4} for n in spec['tests']},
                                   'usage': [[time.time(), 50.0, 80.0, 10.0, 1000.0, None], ['not a sample']]}
                            json.dump(res, open(os.path.join(m, 'done', '.tmp'), 'w'))
                            os.rename(os.path.join(m, 'done', '.tmp'), os.path.join(m, 'done', q))
                    time.sleep(0.02)
            th = threading.Thread(target=machine, daemon=True)
            th.start()
            p = subprocess.run([sys.executable, COORD, '--tests', path, '--out', os.path.join(d, 'out'),
                                '--pool', os.path.join(d, 'pool') + ':x86', '--deadline', '60', '--poll', '0.05'],
                               capture_output=True, text=True, timeout=90)
            stop.set()
            th.join(5)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            use = json.load(open(os.path.join(d, 'out', 'summary.json')))['machines'][0]['usage']
            raw = json.load(open(os.path.join(d, 'out', 'usage.json')))['m1']
        # one sound sample a batch (the other is dropped), joined over the machine
        self.assertEqual(use, {'samples': 4, 'cpu_pct': 50.0, 'gpu_pct': 80.0, 'gpu_mem_pct': 10.0, 'gpu_w': None,
                               'gpu_busy_share': 1.0})
        self.assertEqual(len(raw), 4)
        return peak[0]

    def test_a_machine_with_capacity_two_runs_two_at_once(self):
        self.assertEqual(self.peak(2), 2)

    def test_without_a_capacity_one_at_a_time(self):
        self.assertEqual(self.peak(0), 1)



class ReleaseIdle(unittest.TestCase):
    """Once every test has a machine, one with nothing left is told to stop while the last test runs elsewhere, so a
    rented machine is not paid to wait; the last machine is never released while a test is out."""

    def run_pool(self, keep=False):
        names = ['long'] + ['s%d' % i for i in range(6)]
        with tempfile.TemporaryDirectory(prefix='dist-release-test-') as d:
            path = os.path.join(d, 'frozen.json')
            json.dump(frozen(*[(n, []) for n in names]), open(path, 'w'))
            times = os.path.join(d, 'times.json')
            json.dump(dict({'long': 100.0}, **{n: 1.0 for n in names[1:]}), open(times, 'w'))
            dirs = {}
            for k in ('m1', 'm2'):
                m = dirs[k] = os.path.join(d, 'pool', k)
                os.makedirs(os.path.join(m, 'queue'))
                os.makedirs(os.path.join(m, 'done'))
                json.dump({'tests': names, 'slots': 2}, open(os.path.join(m, 'identity.json'), 'w'))
            stop = threading.Event()
            seen = {'stop_at': {}, 'long_done': None}

            def machine(k):     # two slots; long passes after 1.5 s, the others after 0.1 s
                m, started = dirs[k], {}
                while not stop.is_set():
                    if os.path.exists(os.path.join(m, 'queue', 'STOP')):
                        seen['stop_at'].setdefault(k, time.time())
                        if not any(q not in started for q in os.listdir(os.path.join(m, 'queue')) if q.endswith('.json')):
                            break       # a worker told to stop exits, and its heartbeat ends
                    open(os.path.join(m, '.heartbeat'), 'w').write('%f' % time.time())
                    os.rename(os.path.join(m, '.heartbeat'), os.path.join(m, 'heartbeat'))   # as worker.py does
                    for q in os.listdir(os.path.join(m, 'queue')):
                        if q.endswith('.json') and not q.startswith('.') and q not in started:
                            started[q] = time.time()
                    for q in [q for q in started if not os.path.exists(os.path.join(m, 'done', q))]:
                        spec = json.load(open(os.path.join(m, 'queue', q)))
                        if time.time() - started[q] > (1.5 if 'long' in spec['tests'] else 0.1):
                            res = {'id': spec['id'], 'wall': 0.1,
                                   'tests': {n: {'status': 'passed', 'secs': 0.1} for n in spec['tests']}}
                            json.dump(res, open(os.path.join(m, 'done', '.tmp'), 'w'))
                            os.rename(os.path.join(m, 'done', '.tmp'), os.path.join(m, 'done', q))
                            if 'long' in spec['tests']:
                                seen['long_done'] = (k, time.time())
                    time.sleep(0.02)
            ths = [threading.Thread(target=machine, args=(k,), daemon=True) for k in dirs]
            for th in ths:
                th.start()
            p = subprocess.run([sys.executable, COORD, '--tests', path, '--out', os.path.join(d, 'out'),
                                '--pool', os.path.join(d, 'pool') + ':x86', '--times', 'x86=' + times,
                                '--deadline', '60', '--poll', '0.05', '--lost', '0.6']
                               + (['--keep-machines'] if keep else []),
                               capture_output=True, text=True, timeout=90)
            stop.set()
            for th in ths:
                th.join(5)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            summary = json.load(open(os.path.join(d, 'out', 'summary.json')))
        return seen, {m['name']: m['released'] for m in summary['machines']}, summary

    def test_the_machine_without_the_last_test_stops_first(self):
        seen, released, summary = self.run_pool()
        holder, done_at = seen['long_done']
        other = 'm2' if holder == 'm1' else 'm1'
        self.assertIsNotNone(released[other])
        self.assertIsNone(released[holder], 'the last machine stays while a test is out')
        self.assertLess(seen['stop_at'][other], done_at, 'told to stop while the last test still ran elsewhere')
        self.assertFalse(any(m['lost'] for m in summary['machines']), 'a machine that stopped when told is not lost')
        self.assertTrue(all(r['status'] == 'passed' for r in summary['tests'].values()))

    def test_keep_machines_releases_none(self):
        seen, released, summary = self.run_pool(keep=True)
        self.assertEqual(set(released.values()), {None})
        self.assertEqual(seen['stop_at'], {})



class Prefetch(unittest.TestCase):
    """--prefetch N: a machine holds N batches beyond its slots (default 1), so the next ones' records cross early"""

    def queued(self, extra):
        names = ['t%d' % i for i in range(12)]
        with tempfile.TemporaryDirectory(prefix='dist-prefetch-test-') as d:
            path = os.path.join(d, 'frozen.json')
            json.dump(frozen(*[(n, []) for n in names]), open(path, 'w'))
            m = os.path.join(d, 'pool', 'm1')
            os.makedirs(os.path.join(m, 'queue'))
            os.makedirs(os.path.join(m, 'done'))
            json.dump({'tests': names, 'slots': 2}, open(os.path.join(m, 'identity.json'), 'w'))
            stop = threading.Event()

            def beat():             # a machine that is up and never finishes a batch
                while not stop.is_set():
                    open(os.path.join(m, 'heartbeat'), 'w').write('%f' % time.time())
                    time.sleep(0.05)
            th = threading.Thread(target=beat, daemon=True)
            th.start()
            subprocess.run([sys.executable, COORD, '--tests', path, '--out', os.path.join(d, 'out'),
                            '--pool', os.path.join(d, 'pool') + ':x86', '--deadline', '1.5', '--poll', '0.05']
                           + extra, capture_output=True, text=True, timeout=60)
            stop.set()
            th.join(5)
            return len([q for q in os.listdir(os.path.join(m, 'queue')) if q.endswith('.json')])

    def test_default_one_beyond_the_slots(self):
        self.assertEqual(self.queued([]), 3)

    def test_prefetch_three(self):
        self.assertEqual(self.queued(['--prefetch', '3']), 5)


class NoMps(unittest.TestCase):
    """resources.json no_mps: the batch that holds such a test names it, for the worker to keep it off MPS"""

    def test_the_batch_names_its_no_mps_tests(self):
        names = ['a', 'own', 'b']
        with tempfile.TemporaryDirectory(prefix='dist-nomps-test-') as d:
            path = os.path.join(d, 'frozen.json')
            json.dump(frozen(*[(n, []) for n in names]), open(path, 'w'))
            res = os.path.join(d, 'resources.json')
            json.dump({'no_mps': {'own': 'ends its GPU run on purpose'}}, open(res, 'w'))
            m = os.path.join(d, 'pool', 'm1')
            os.makedirs(os.path.join(m, 'queue'))
            os.makedirs(os.path.join(m, 'done'))
            json.dump({'tests': names, 'slots': 1}, open(os.path.join(m, 'identity.json'), 'w'))
            stop = threading.Event()
            specs = {}

            def machine():
                while not stop.is_set():
                    open(os.path.join(m, 'heartbeat'), 'w').write('%f' % time.time())
                    for q in os.listdir(os.path.join(m, 'queue')):
                        if q.endswith('.json') and not q.startswith('.') and q not in specs:
                            spec = specs[q] = json.load(open(os.path.join(m, 'queue', q)))
                            res = {'id': spec['id'], 'wall': 0.1,
                                   'tests': {n: {'status': 'passed', 'secs': 0.1} for n in spec['tests']}}
                            json.dump(res, open(os.path.join(m, 'done', '.tmp'), 'w'))
                            os.rename(os.path.join(m, 'done', '.tmp'), os.path.join(m, 'done', q))
                    time.sleep(0.02)
            th = threading.Thread(target=machine, daemon=True)
            th.start()
            p = subprocess.run([sys.executable, COORD, '--tests', path, '--out', os.path.join(d, 'out'),
                                '--pool', os.path.join(d, 'pool') + ':x86', '--resources', res,
                                '--deadline', '60', '--poll', '0.05'], capture_output=True, text=True, timeout=90)
            stop.set()
            th.join(5)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        by_test = {n: s.get('no_mps') for s in specs.values() for n in s['tests']}
        self.assertEqual(sorted(by_test), sorted(names))
        for n, own in by_test.items():
            self.assertEqual(own, ['own'] if n == 'own' else None, n)


class LongPerMachine(unittest.TestCase):
    """--long-per-machine K: a machine runs at most K long tests at once, whatever its free slots, and fills the rest
    with short ones"""

    def peak_long(self, k):
        names = ['L1', 'L2', 'L3', 's0', 's1', 's2', 's3']
        with tempfile.TemporaryDirectory(prefix='dist-long-test-') as d:
            path = os.path.join(d, 'frozen.json')
            json.dump(frozen(*[(n, []) for n in names]), open(path, 'w'))
            times = os.path.join(d, 'times.json')
            json.dump({n: (500.0 if n[0] == 'L' else 1.0) for n in names}, open(times, 'w'))
            m = os.path.join(d, 'pool', 'm1')
            os.makedirs(os.path.join(m, 'queue'))
            os.makedirs(os.path.join(m, 'done'))
            json.dump({'tests': names, 'slots': 3}, open(os.path.join(m, 'identity.json'), 'w'))
            stop = threading.Event()
            started, peak = {}, [0]

            def machine():
                while not stop.is_set():
                    open(os.path.join(m, 'heartbeat'), 'w').write('%f' % time.time())
                    for q in os.listdir(os.path.join(m, 'queue')):
                        if q.endswith('.json') and not q.startswith('.') and q not in started:
                            started[q] = (time.time(), json.load(open(os.path.join(m, 'queue', q)))['tests'])
                    running = [q for q in started if not os.path.exists(os.path.join(m, 'done', q))]
                    peak[0] = max(peak[0], sum(1 for q in running for n in started[q][1] if n[0] == 'L'))
                    for q in running:
                        if time.time() - started[q][0] > 0.3:
                            res = {'id': q[:-5], 'wall': 0.3,
                                   'tests': {n: {'status': 'passed', 'secs': 0.3} for n in started[q][1]}}
                            json.dump(res, open(os.path.join(m, 'done', '.tmp'), 'w'))
                            os.rename(os.path.join(m, 'done', '.tmp'), os.path.join(m, 'done', q))
                    time.sleep(0.02)
            th = threading.Thread(target=machine, daemon=True)
            th.start()
            p = subprocess.run([sys.executable, COORD, '--tests', path, '--out', os.path.join(d, 'out'),
                                '--pool', os.path.join(d, 'pool') + ':x86', '--times', 'x86=' + times,
                                '--long-per-machine', str(k), '--long-s', '400', '--deadline', '60', '--poll', '0.05'],
                               capture_output=True, text=True, timeout=90)
            stop.set()
            th.join(5)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            summary = json.load(open(os.path.join(d, 'out', 'summary.json')))
        self.assertTrue(all(r['status'] == 'passed' for r in summary['tests'].values()))
        return peak[0]

    def test_one_long_test_at_a_time(self):
        self.assertEqual(self.peak_long(1), 1)

    def test_no_limit_takes_them_all(self):
        self.assertEqual(self.peak_long(0), 3)


if __name__ == '__main__':
    unittest.main()
