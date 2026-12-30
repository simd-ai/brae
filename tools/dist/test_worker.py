#!/usr/bin/env python3
"""tools/dist/worker.py: a slot survives a batch another slot claimed under it, and a batch that raises comes back as
an error the coordinator runs again, never as a slot that silently stops. A failure on a machine whose GPU no longer
answers is never a verdict."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import worker  # noqa: E402


class Worker(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='dist-worker-test-')
        for sub in ('queue', 'claimed', 'done', 'slots'):
            os.makedirs(os.path.join(self.d, sub))

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def queue(self, bid, spec):
        with open(os.path.join(self.d, 'queue', bid + '.json'), 'w') as f:
            json.dump(dict(spec, id=bid), f)

    def test_a_batch_gone_between_listing_and_claim_is_passed_over(self):
        self.queue('b00002', {'tests': ['a']})
        real = worker.glob.glob
        gone = os.path.join(self.d, 'queue', 'b00001.json')      # listed, then claimed by another slot
        worker.glob.glob = lambda pattern: [gone] + real(pattern)
        try:
            bid, spec, claimed = worker.claim(self.d, 0)
        finally:
            worker.glob.glob = real
        self.assertEqual((bid, spec['tests']), ('b00002', ['a']))
        self.assertTrue(os.path.exists(claimed))

    def queued_at(self, bid, spec, when, parts=()):
        self.queue(bid, spec)
        os.utime(os.path.join(self.d, 'queue', bid + '.json'), (when, when))
        for k in parts:
            open(os.path.join(self.d, 'queue', '%s.a%03d.tar' % (bid, k)), 'wb').close()

    def test_a_batch_whose_records_are_here_goes_before_an_older_one_still_crossing(self):
        self.queued_at('b00001', {'tests': ['a'], 'refs_parts': 2}, 100, parts=[0])     # one part of two so far
        self.queued_at('b00002', {'tests': ['b'], 'refs_parts': 1}, 200, parts=[0])
        self.queued_at('b00003', {'tests': ['c']}, 300)
        got = [worker.claim(self.d, k)[0] for k in range(3)]
        self.assertEqual(got, ['b00002', 'b00003', 'b00001'], 'ready ones oldest first, then the oldest still crossing')
        self.assertIsNone(worker.claim(self.d, 3))

    def test_a_batch_that_shares_a_pack_waits_for_that_pack_unless_it_was_taken(self):
        self.queued_at('b00001', {'tests': ['a'], 'refs_parts': 2}, 100, parts=[0])
        self.queued_at('b00002', {'tests': ['b'], 'refs_after': {'b00001': 2}}, 200)
        self.queued_at('b00003', {'tests': ['c']}, 300)
        self.queued_at('b00004', {'tests': ['d']}, 400)
        self.assertEqual(worker.claim(self.d, 0)[0], 'b00003')
        with worker.PACKS_LOCK:
            worker.PACKS['b00001'] = True                        # another slot took it
        try:
            self.assertEqual(worker.claim(self.d, 1)[0], 'b00001')
            self.assertEqual(worker.claim(self.d, 2)[0], 'b00002')
            self.assertEqual(worker.claim(self.d, 3)[0], 'b00004')
        finally:
            with worker.PACKS_LOCK:
                del worker.PACKS['b00001']

    def test_a_batch_that_raises_is_reported_and_the_slot_goes_on(self):
        self.queue('b00001', {'tests': ['boom'], 'units': 1})
        self.queue('b00002', {'tests': ['fine'], 'units': 1})
        open(os.path.join(self.d, 'queue', 'STOP'), 'w').close()
        real_run, real_mirror = worker.run_batch, worker.mirror_testfiles

        def run_batch(a, slot_dir, bid, spec):
            if spec['tests'] == ['boom']:
                raise RuntimeError('disk full')
            return {'fine': {'status': 'passed', 'secs': 0.1}}
        worker.run_batch = run_batch
        worker.mirror_testfiles = lambda build, dest, lanes_bin=None: os.makedirs(dest, exist_ok=True)
        try:
            a = type('A', (), {'dir': self.d, 'build': self.d, 'name': 'w', 'refs': None})()
            t = threading.Thread(target=worker.slot_loop, args=(a, 0, worker.Machine(4)))
            t.start()
            t.join(20)
            self.assertFalse(t.is_alive(), 'the slot did not finish')
        finally:
            worker.run_batch, worker.mirror_testfiles = real_run, real_mirror
        one = json.load(open(os.path.join(self.d, 'done', 'b00001.json')))
        two = json.load(open(os.path.join(self.d, 'done', 'b00002.json')))
        self.assertIn('worker exception: RuntimeError: disk full', one['error'])
        self.assertEqual(two['tests']['fine']['status'], 'passed')
        self.assertEqual(os.listdir(os.path.join(self.d, 'claimed')), [])

    def serve(self, results, gpu):
        """one slot over the queued batches with run_batch giving results[test] and gpu_problem giving gpu (None:
        it must not be asked)"""
        open(os.path.join(self.d, 'queue', 'STOP'), 'w').close()
        real = worker.run_batch, worker.mirror_testfiles, worker.gpu_problem
        asked = []

        def gpu_problem():
            asked.append(1)
            if gpu is None:
                raise AssertionError('the GPU was checked after a batch that passed')
            return gpu
        worker.run_batch = lambda a, slot_dir, bid, spec: {n: dict(results[n], secs=0.1) for n in spec['tests']}
        worker.mirror_testfiles = lambda build, dest, lanes_bin=None: os.makedirs(dest, exist_ok=True)
        worker.gpu_problem = gpu_problem
        machine = worker.Machine(4)
        try:
            a = type('A', (), {'dir': self.d, 'build': self.d, 'name': 'w', 'refs': None})()
            t = threading.Thread(target=worker.slot_loop, args=(a, 0, machine))
            t.start()
            t.join(20)
            self.assertFalse(t.is_alive(), 'the slot did not finish')
        finally:
            worker.run_batch, worker.mirror_testfiles, worker.gpu_problem = real
        return machine, len(asked)

    def done(self, bid):
        p = os.path.join(self.d, 'done', bid + '.json')
        return json.load(open(p)) if os.path.exists(p) else None

    def test_a_failure_with_the_gpu_gone_comes_back_as_an_error_and_the_slot_stops(self):
        self.queue('b00001', {'tests': ['ok1']})
        self.queue('b00002', {'tests': ['red'], 'units': 1})
        self.queue('b00003', {'tests': ['ok2']})
        machine, asked = self.serve({'ok1': {'status': 'passed'}, 'red': {'status': 'failed'},
                                     'ok2': {'status': 'passed'}}, 'nvidia-smi -L: exit 255: Failed to initialize NVML')
        self.assertEqual(self.done('b00001')['tests']['ok1']['status'], 'passed')
        two = self.done('b00002')
        self.assertNotIn('tests', two, 'a failure on a machine without its GPU is never a verdict')
        self.assertIn('the GPU is unusable here: nvidia-smi -L: exit 255', two['error'])
        self.assertIsNone(self.done('b00003'), 'no batch is claimed once the GPU is gone')
        self.assertTrue(os.path.exists(os.path.join(self.d, 'queue', 'b00003.json')))
        self.assertTrue(machine.lost.startswith('nvidia-smi -L: exit 255'))
        self.assertEqual(asked, 1)

    def test_a_failure_with_the_gpu_answering_stands(self):
        self.queue('b00001', {'tests': ['red']})
        self.queue('b00002', {'tests': ['inc']})
        self.queue('b00003', {'tests': ['ok']})
        machine, asked = self.serve({'red': {'status': 'failed'}, 'inc': {'status': 'inconsistent'},
                                     'ok': {'status': 'passed'}}, '')
        self.assertEqual(self.done('b00001')['tests']['red']['status'], 'failed')
        self.assertEqual(self.done('b00002')['tests']['inc']['status'], 'inconsistent')
        self.assertEqual(self.done('b00003')['tests']['ok']['status'], 'passed')
        self.assertEqual((machine.lost, asked), ('', 2))

    def test_passing_and_skipped_batches_do_not_ask(self):
        self.queue('b00001', {'tests': ['ok', 'skip']})
        machine, asked = self.serve({'ok': {'status': 'passed'}, 'skip': {'status': 'skipped'}}, None)
        self.assertEqual(sorted(self.done('b00001')['tests']), ['ok', 'skip'])
        self.assertEqual(asked, 0)

    def test_gpu_problem_reads_nvidia_smi(self):
        bin_ = os.path.join(self.d, 'bin')
        os.makedirs(bin_)
        smi = os.path.join(bin_, 'nvidia-smi')
        real = os.environ['PATH']
        try:
            os.environ['PATH'] = bin_
            self.assertEqual(worker.gpu_problem(), '', 'no nvidia-smi: nothing to check')
            for body, want in (('echo "GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-1)"', ''),
                               ('echo "Failed to initialize NVML: Unknown Error"; exit 255',
                                'nvidia-smi -L: exit 255: Failed to initialize NVML: Unknown Error'),
                               ('echo "No devices were found"; exit 6', 'nvidia-smi -L: exit 6: No devices were found'),
                               ('exit 0', 'nvidia-smi -L: exit 0: ')):
                with open(smi, 'w') as f:
                    f.write('#!/bin/sh\n' + body + '\n')
                os.chmod(smi, 0o755)
                self.assertEqual(worker.gpu_problem(), want, body)
            with open(smi, 'w') as f:
                f.write('#!/bin/sh\nexec /bin/sleep 5\n')
            self.assertIn('timed out', worker.gpu_problem(timeout=0.5))
        finally:
            os.environ['PATH'] = real

    def worker_process(self, gpu_up):
        """worker.py itself, one slot, with ctest and nvidia-smi on PATH replaced: a test named ok* passes, any other
        fails, and nvidia-smi answers only while self.d/gpu says up; returns its exit status"""
        bin_, build = os.path.join(self.d, 'bin'), os.path.join(self.d, 'build')
        os.makedirs(bin_)
        os.makedirs(build)
        open(os.path.join(build, 'CMakeCache.txt'), 'w').close()
        open(os.path.join(build, 'CTestTestfile.cmake'), 'w').close()
        with open(os.path.join(bin_, 'ctest'), 'w') as f:
            f.write('#!/bin/sh\n'
                    'case "$*" in *--show-only*) echo \'{"tests": []}\'; exit 0;; esac\n'
                    'for a; do [ "$prev" = --output-junit ] && j=$a; prev=$a; done\n'
                    '[ "$BRAE_TEST_NAME" = gone ] && echo down > "%s"\n'
                    'case "$BRAE_TEST_NAME" in ok*) r=""; rc=0;; *) r="<failure/>"; rc=8;; esac\n'
                    'echo "<testsuite><testcase name=\\"$BRAE_TEST_NAME\\" time=\\"0.1\\">$r</testcase></testsuite>" > "$j"\n'
                    'exit $rc\n' % os.path.join(self.d, 'gpu'))
        with open(os.path.join(bin_, 'nvidia-smi'), 'w') as f:
            f.write('#!/bin/sh\ngrep -q up "%s" && { echo "GPU 0: fake"; exit 0; }\n'
                    'echo "Failed to initialize NVML: Unknown Error"; exit 255\n' % os.path.join(self.d, 'gpu'))
        for n in ('ctest', 'nvidia-smi'):
            os.chmod(os.path.join(bin_, n), 0o755)
        with open(os.path.join(self.d, 'gpu'), 'w') as f:
            f.write('up\n' if gpu_up else 'down\n')
        env = dict(os.environ, PATH=bin_ + os.pathsep + os.environ['PATH'], PYTHONDONTWRITEBYTECODE='1')
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.run([sys.executable, '-B', os.path.join(here, 'worker.py'), '--build', build, '--dir', self.d,
                               '--slots', '1', '--units', '1', '--src', self.d], env=env, timeout=60,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode

    def test_the_worker_ends_without_a_heartbeat_once_the_gpu_is_gone(self):
        for k, n in enumerate(('ok1', 'gone', 'ok2'), 1):        # gone: the GPU goes during that test
            self.queue('b%05d' % k, {'tests': [n]})
            os.utime(os.path.join(self.d, 'queue', 'b%05d.json' % k), (k, k))
        self.assertEqual(self.worker_process(True), 3)
        self.assertEqual(self.done('b00001')['tests']['ok1']['status'], 'passed')
        two = self.done('b00002')
        self.assertNotIn('tests', two)
        self.assertIn('the GPU is unusable here', two['error'])
        self.assertIsNone(self.done('b00003'))
        self.assertTrue(os.path.exists(os.path.join(self.d, 'queue', 'b00003.json')))
        self.assertIn('the GPU became unusable', open(os.path.join(self.d, 'failed')).read())
        self.assertFalse(os.path.exists(os.path.join(self.d, 'finished')))

    def test_a_gpu_unusable_at_start_takes_no_batch(self):
        self.queue('b00001', {'tests': ['ok1']})
        self.assertEqual(self.worker_process(False), 1)
        self.assertIn('the GPU is unusable: nvidia-smi -L: exit 255', open(os.path.join(self.d, 'failed')).read())
        self.assertFalse(os.path.exists(os.path.join(self.d, 'identity.json')))
        self.assertTrue(os.path.exists(os.path.join(self.d, 'queue', 'b00001.json')))


FAKE_BRAE = r"""#!/bin/bash
echo "$$ start $(date +%s.%N)" >> "$FAKE_LOG"
sleep "${FAKE_SECS:-0.3}"
echo "$$ end $(date +%s.%N)" >> "$FAKE_LOG"
{ printf '%s\n' "$@"; echo "env ${BRAE_FOO:-unset}"; } > "$FAKE_LOG.args.$$"
exit "${FAKE_RC:-0}"
"""


class GpuLanes(unittest.TestCase):
    """--gpu-lanes: each brae run takes one of N lanes (lock files) before it execs brae, so at most N run at once;
    brae's arguments, environment and exit status are its own; MPI ranks and a run that waited too long go ahead"""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='dist-lanes-test-')
        self.build = os.path.join(self.d, 'build')
        os.makedirs(os.path.join(self.build, 'tests'))
        for name, text, mode in (('brae', FAKE_BRAE, 0o755), ('brae_pimpleFoam', FAKE_BRAE, 0o755),
                                 ('brae-agent', '#!/bin/sh\n', 0o755), ('libbrae.so', '', 0o644)):
            with open(os.path.join(self.build, name), 'w') as f:
                f.write(text)
            os.chmod(os.path.join(self.build, name), mode)
        b = self.build
        with open(os.path.join(b, 'tests', 'CTestTestfile.cmake'), 'w') as f:
            f.write('add_test([=[row]=] "/s/default_path_run.sh" "BRAE_BIN=%s/brae" "/s/row_gate.py" "a/b")\n'
                    'set_tests_properties([=[p]=] PROPERTIES  ENVIRONMENT "BRAE_BIN=%s/brae_pimpleFoam;X=1")\n'
                    'add_test([=[agent]=] "%s/brae-agent" "%s/braeX" "%s/brae_pimpleFoam")\n'
                    'add_test([=[direct]=] "%s/brae" "-case" ".")\n' % (b, b, b, b, b, b))
        self.log = os.path.join(self.d, 'runs.log')

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def lanes(self, n, wait=60):
        return worker.install_gpu_lanes(self.build, os.path.join(self.d, 'lanes'), n, wait)

    def run_brae(self, bin_, n, **env):
        e = dict(os.environ, FAKE_LOG=self.log, BRAE_TEST_NAME='t', **env)
        procs = [subprocess.Popen([os.path.join(bin_, 'brae'), 'arg %d' % i, '-case', '.'], env=e) for i in range(n)]
        return [p.wait() for p in procs]

    def intervals(self):
        t = {}
        for line in open(self.log):
            pid, what, at = line.split()
            t.setdefault(pid, {})[what] = float(at)
        return sorted((v['start'], v['end']) for v in t.values())

    def most_at_once(self):
        ev = sorted([(a, 1) for a, _ in self.intervals()] + [(b, -1) for _, b in self.intervals()])
        now = peak = 0
        for _, d in ev:
            now += d
            peak = max(peak, now)
        return peak

    def test_the_test_files_name_the_wrappers_and_siblings_stay_reachable(self):
        bin_ = self.lanes(2)
        n = worker.mirror_testfiles(self.build, os.path.join(self.d, 'slot'), bin_)
        text = open(os.path.join(self.d, 'slot', 'tests', 'CTestTestfile.cmake')).read()
        self.assertEqual(n, 4)
        self.assertIn('"BRAE_BIN=%s/brae"' % bin_, text)
        self.assertIn('"BRAE_BIN=%s/brae_pimpleFoam;X=1"' % bin_, text)
        self.assertIn('"%s/brae" "-case"' % bin_, text)
        self.assertIn('"%s/brae-agent"' % self.build, text)        # not brae: unchanged
        self.assertIn('"%s/braeX"' % self.build, text)             # not a file of the build: unchanged
        self.assertTrue(os.path.islink(os.path.join(bin_, 'brae-agent')))
        self.assertEqual(os.path.realpath(os.path.join(bin_, 'libbrae.so')), os.path.join(self.build, 'libbrae.so'))
        self.assertFalse(os.path.islink(os.path.join(bin_, 'brae')))
        plain = worker.mirror_testfiles(self.build, os.path.join(self.d, 'plain'))
        self.assertEqual(plain, 0)
        self.assertEqual(open(os.path.join(self.d, 'plain', 'tests', 'CTestTestfile.cmake')).read(),
                         open(os.path.join(self.build, 'tests', 'CTestTestfile.cmake')).read())
        custom = open(os.path.join(self.d, 'plain', 'CTestCustom.cmake')).read()
        self.assertIn('set(CTEST_CUSTOM_MAXIMUM_PASSED_TEST_OUTPUT_SIZE 4194304)', custom, 'a passed test keeps its output')
        self.assertIn('set(CTEST_CUSTOM_MAXIMUM_FAILED_TEST_OUTPUT_SIZE 4194304)', custom)

    def test_one_lane_runs_one_brae_at_a_time_and_keeps_its_arguments_environment_and_status(self):
        rcs = self.run_brae(self.lanes(1), 4, FAKE_RC='7', BRAE_FOO='bar')
        self.assertEqual(rcs, [7, 7, 7, 7])
        self.assertEqual(self.most_at_once(), 1)
        args = sorted(open(os.path.join(self.d, f)).read() for f in os.listdir(self.d) if '.args.' in f)
        self.assertEqual(args, ['arg %d\n-case\n.\nenv bar\n' % i for i in range(4)])
        runs, waited, nolane = worker.gpu_waits(os.path.join(self.d, 'lanes'), 't')
        self.assertEqual((runs, nolane), (4, 0))
        self.assertGreater(waited, 0.3 * (1 + 2 + 3) - 0.2)

    def test_two_lanes_let_two_run_together(self):
        self.run_brae(self.lanes(2), 4, FAKE_SECS='0.5')
        self.assertEqual(self.most_at_once(), 2)

    def test_an_mpi_rank_and_a_run_that_waited_too_long_go_ahead(self):
        import fcntl
        bin_ = self.lanes(1, wait=1)
        with open(os.path.join(self.d, 'lanes', 'lane.0'), 'a') as held:
            fcntl.flock(held, fcntl.LOCK_EX)           # the only lane is taken
            self.assertEqual(self.run_brae(bin_, 1, OMPI_COMM_WORLD_SIZE='2', FAKE_SECS='0'), [0])
            self.assertEqual(worker.gpu_waits(os.path.join(self.d, 'lanes'), 't'), (0, 0.0, 0))
            self.assertEqual(self.run_brae(bin_, 1, FAKE_SECS='0'), [0])
        runs, waited, nolane = worker.gpu_waits(os.path.join(self.d, 'lanes'), 't')
        self.assertEqual((runs, nolane), (1, 1))
        self.assertGreaterEqual(waited, 1.0)


FAKE_MPS = r'''#!/bin/bash
# stands in for nvidia-cuda-mps-control: -d starts (or fails with FAKE_MPS_FAIL), a command on stdin is recorded
if [ "${1:-}" = -d ]; then
    echo "start pipe=$CUDA_MPS_PIPE_DIRECTORY log=$CUDA_MPS_LOG_DIRECTORY" >> "$FAKE_MPS_CALLS"
    [ -n "${FAKE_MPS_FAIL:-}" ] && { echo "cannot start"; exit 1; }
    echo "[time] Control started" >> "$CUDA_MPS_LOG_DIRECTORY/control.log"
    exit 0
fi
read -r cmd
echo "$cmd pipe=$CUDA_MPS_PIPE_DIRECTORY" >> "$FAKE_MPS_CALLS"
'''


class GpuMps(unittest.TestCase):
    """--gpu-mps: one MPS daemon for the worker's tests, used only once a CUDA context went through it; otherwise
    stopped again, and the tests run without it"""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='dist-mps-test-')
        os.makedirs(os.path.join(self.d, 'bin'))
        with open(os.path.join(self.d, 'bin', worker.MPS_CONTROL), 'w') as f:
            f.write(FAKE_MPS)
        os.chmod(os.path.join(self.d, 'bin', worker.MPS_CONTROL), 0o755)
        self.calls = os.path.join(self.d, 'calls')
        self.env = {k: os.environ.get(k) for k in ('PATH', 'FAKE_MPS_CALLS', 'FAKE_MPS_FAIL')}
        os.environ['PATH'] = os.path.join(self.d, 'bin') + os.pathsep + os.environ['PATH']
        os.environ['FAKE_MPS_CALLS'] = self.calls
        os.environ.pop('FAKE_MPS_FAIL', None)
        self.log_dir = os.path.join(self.d, 'run', 'mps-log')
        self.pipes = []

    def tearDown(self):
        for k, v in self.env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        for p in self.pipes:
            shutil.rmtree(p, ignore_errors=True)
        shutil.rmtree(self.d, ignore_errors=True)

    def calls_made(self):
        return open(self.calls).read().split('\n')[:-1] if os.path.exists(self.calls) else []

    def client(self, env):
        """a probe whose context reaches the daemon: the daemon logs a client"""
        with open(os.path.join(env['CUDA_MPS_LOG_DIRECTORY'], 'control.log'), 'a') as f:
            f.write('[time] NEW CLIENT 4242 from user 1\n')
        return ''

    def start(self, probe):
        env, why = worker.start_mps(self.log_dir, probe=probe)
        self.pipes.append(env.get('CUDA_MPS_PIPE_DIRECTORY') or '')
        return env, why

    def test_used_once_a_context_went_through_it_and_quit_at_the_end(self):
        env, why = self.start(self.client)
        self.assertEqual(why, '')
        pipe = env['CUDA_MPS_PIPE_DIRECTORY']
        self.assertTrue(os.path.isdir(pipe))
        self.assertLess(len(pipe), 60, 'socket paths under it must stay short')
        self.assertEqual(env['CUDA_MPS_LOG_DIRECTORY'], os.path.realpath(self.log_dir))
        worker.stop_mps(env)
        self.assertEqual(self.calls_made(), ['start pipe=%s log=%s' % (pipe, os.path.realpath(self.log_dir)),
                                             'quit pipe=%s' % pipe])

    def test_a_failed_probe_stops_it_and_says_why(self):
        env, why = self.start(lambda env: 'CUDA probe: exit 1: cuInit: CUDA error 999')
        self.assertEqual(env, {})
        self.assertIn('CUDA error 999', why)
        self.assertEqual([c.split()[0] for c in self.calls_made()], ['start', 'quit'])

    def test_a_context_that_did_not_go_through_it_is_not_enough(self):
        env, why = self.start(lambda env: '')
        self.assertEqual(env, {})
        self.assertIn('did not go through', why)
        self.assertEqual([c.split()[0] for c in self.calls_made()], ['start', 'quit'])

    def test_a_daemon_that_does_not_start(self):
        os.environ['FAKE_MPS_FAIL'] = '1'
        probed = []
        env, why = self.start(lambda env: probed.append(env) or '')
        self.assertEqual((env, probed), ({}, []))
        self.assertIn('exit 1: cannot start', why)

    def test_no_daemon_on_the_machine(self):
        os.environ['PATH'] = os.pathsep.join(p for p in os.environ['PATH'].split(os.pathsep)
                                             if p != os.path.join(self.d, 'bin') and not
                                             os.path.exists(os.path.join(p, worker.MPS_CONTROL)))
        self.assertEqual(self.start(self.client), ({}, 'no ' + worker.MPS_CONTROL))
        self.assertEqual(self.calls_made(), [])


FAKE_CTEST_MPS = r'''#!/bin/bash
# a ctest whose test hit_* logs a fatal GPU error on the MPS server while it runs under MPS. Under MPS, hit_pass
# passes (a test meant to fail, on a torn-down brae) and hit_fail fails (another test's fault); without MPS each gives
# its own verdict: hit_pass fails, hit_fail passes. bystander_* passes and, while it runs, another client's fault is
# logged on the server, MPS or not. refused_* is refused by the server under MPS (CUDA's error 807, no
# fault logged) and passes without it; says_mps prints a line about MPS that is no refusal. ok always passes. Each
# run's MPS pipe is logged.
for a; do [ "$prev" = --output-junit ] && j=$a; prev=$a; done
echo "$BRAE_TEST_NAME mps=${CUDA_MPS_PIPE_DIRECTORY:-none}" >> "$FAKE_RUNS"
case "$BRAE_TEST_NAME" in
    hit_*) if [ -n "${CUDA_MPS_PIPE_DIRECTORY:-}" ]; then
               printf '[t] Client {PID: 1, Context: 1} encountered a fatal GPU error.\n' >> "$FAKE_SERVER_LOG"
               [ "$BRAE_TEST_NAME" = hit_pass ] && ok=1 || ok=0
           else
               [ "$BRAE_TEST_NAME" = hit_fail ] && ok=1 || ok=0
           fi;;
    bystander_*) printf '[t] Client {PID: 2, Context: 1} encountered a fatal GPU error.\n' >> "$FAKE_SERVER_LOG"; ok=1;;
    refused_*) if [ -n "${CUDA_MPS_PIPE_DIRECTORY:-}" ]; then
                   echo "CUDA wait mode: spin could not be set (MPS server is not ready to accept new MPS client requests)"
                   ok=0
               else
                   ok=1
               fi;;
    says_mps) echo "CUDA MPS: this run shares the GPU (MPS server pipe ${CUDA_MPS_PIPE_DIRECTORY:-none})"; ok=0;;
    *) ok=1;;
esac
[ $ok = 1 ] && { r=""; rc=0; } || { r="<failure/>"; rc=8; }
echo "<testsuite><testcase name=\"$BRAE_TEST_NAME\" time=\"0.1\">$r</testcase></testsuite>" > "$j"
exit $rc
'''


class MpsFaultRerun(unittest.TestCase):
    """under MPS a fatal GPU error tears down every client: a test whose run spans one is run again without MPS, and
    that run's verdict is the test's, pass or fail"""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='dist-mpsfault-test-')
        bin_ = os.path.join(self.d, 'bin')
        os.makedirs(bin_)
        with open(os.path.join(bin_, 'ctest'), 'w') as f:
            f.write(FAKE_CTEST_MPS)
        os.chmod(os.path.join(bin_, 'ctest'), 0o755)
        self.log_dir = os.path.join(self.d, 'mps-log')
        os.makedirs(self.log_dir)
        self.server_log = os.path.join(self.log_dir, 'server.log')
        open(self.server_log, 'w').close()
        self.runs = os.path.join(self.d, 'runs')
        self.saved = dict(os.environ)
        os.environ.update(PATH=bin_ + os.pathsep + os.environ['PATH'], FAKE_RUNS=self.runs,
                          FAKE_SERVER_LOG=self.server_log, CUDA_MPS_PIPE_DIRECTORY='/tmp/brae-mps.x',
                          CUDA_MPS_LOG_DIRECTORY=self.log_dir)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.saved)
        shutil.rmtree(self.d, ignore_errors=True)

    def batch(self, tests, no_mps=None):
        a = argparse.Namespace(dir=self.d, refs=None, lanes_bin=None, mps_faults=worker.MpsFaults(self.log_dir))
        os.makedirs(os.path.join(a.dir, 'done'), exist_ok=True)
        spec = {'tests': tests}
        if no_mps:
            spec['no_mps'] = no_mps
        return worker.run_batch(a, os.path.join(self.d, 'slot'), 'b00001', spec)

    def test_a_test_named_no_mps_runs_once_on_its_own_context(self):
        """its own fatal error under MPS would end every client: it never joins the server, and a fault there while
        it runs is not its own; the tests beside it keep MPS"""
        res = self.batch(['ok', 'hit_fail', 'bystander_a', 'ok2'], no_mps=['hit_fail', 'bystander_a'])
        self.assertEqual({n: r['status'] for n, r in res.items()},
                         {'ok': 'passed', 'hit_fail': 'passed', 'bystander_a': 'passed', 'ok2': 'passed'})
        self.assertEqual({n: (r.get('mps'), r.get('mps_fault')) for n, r in res.items()},
                         {'ok': (None, None), 'hit_fail': ('off', None), 'bystander_a': ('off', None),
                          'ok2': (None, None)})
        self.assertEqual(open(self.runs).read().split('\n')[:-1],
                         ['ok mps=/tmp/brae-mps.x', 'hit_fail mps=none', 'bystander_a mps=none',
                          'ok2 mps=/tmp/brae-mps.x'])

    def test_without_the_name_a_fault_while_it_runs_runs_it_again(self):
        res = self.batch(['bystander_b'])
        self.assertEqual(res['bystander_b']['mps_fault'], 'passed')
        self.assertEqual(open(self.runs).read().split('\n')[:-1],
                         ['bystander_b mps=/tmp/brae-mps.x', 'bystander_b mps=none'])

    def test_the_run_without_mps_decides(self):
        res = self.batch(['ok', 'hit_pass', 'hit_fail', 'ok2'])
        self.assertEqual({n: r['status'] for n, r in res.items()},
                         {'ok': 'passed', 'hit_pass': 'failed', 'hit_fail': 'passed', 'ok2': 'passed'})
        self.assertEqual({n: r.get('mps_fault') for n, r in res.items()},
                         {'ok': None, 'hit_pass': 'passed', 'hit_fail': 'failed', 'ok2': None})
        self.assertEqual(open(self.runs).read().split('\n')[:-1],
                         ['ok mps=/tmp/brae-mps.x', 'hit_pass mps=/tmp/brae-mps.x', 'hit_pass mps=none',
                          'hit_fail mps=/tmp/brae-mps.x', 'hit_fail mps=none', 'ok2 mps=/tmp/brae-mps.x'])
        out = os.path.join(self.d, 'done', 'b00001.d')
        self.assertIn('<failure/>', open(os.path.join(out, 't001.xml')).read(), "the coordinator reads the rerun's")
        self.assertNotIn('<failure/>', open(os.path.join(out, 't001.mpsfault.xml')).read())
        self.assertTrue(os.path.exists(os.path.join(out, 't001.mpsfault.log')))

    def test_a_test_the_server_refused_runs_again_without_mps(self):
        """while the server tears down after a fatal error it refuses new clients (807) and logs no fault of its own:
        a refused test did not run; the run without MPS decides. A failure that only mentions MPS is the test's."""
        res = self.batch(['refused_a', 'says_mps', 'ok'])
        self.assertEqual({n: r['status'] for n, r in res.items()},
                         {'refused_a': 'passed', 'says_mps': 'failed', 'ok': 'passed'})
        self.assertEqual(res['refused_a']['mps_fault'], 'failed')
        self.assertEqual(res['refused_a']['mps_refused'], 'MPS server is not ready to accept new MPS client requests')
        self.assertNotIn('mps_fault', res['says_mps'])
        self.assertEqual(open(self.runs).read().split('\n')[:-1],
                         ['refused_a mps=/tmp/brae-mps.x', 'refused_a mps=none', 'says_mps mps=/tmp/brae-mps.x',
                          'ok mps=/tmp/brae-mps.x'])

    def test_without_mps_a_refusal_line_is_the_tests_own(self):
        a = argparse.Namespace(dir=self.d, refs=None, lanes_bin=None)       # no MPS server: nothing to run again
        os.makedirs(os.path.join(a.dir, 'done'), exist_ok=True)
        res = worker.run_batch(a, os.path.join(self.d, 'slot'), 'b00002', {'tests': ['refused_b']})
        self.assertNotIn('mps_fault', res['refused_b'])
        self.assertEqual(open(self.runs).read().split('\n')[:-1], ['refused_b mps=/tmp/brae-mps.x'])

    def guard(self, restarts=2):
        calls = []
        g = worker.MpsGuard({'CUDA_MPS_PIPE_DIRECTORY': '/tmp/brae-mps.x'}, worker.MpsFaults(self.log_dir),
                            grace=0, restarts=restarts, stop=lambda e: calls.append('stop'),
                            kill=lambda e, names=(worker.MPS_SERVER,): calls.append('kill ' + ' '.join(names)),
                            sleep=lambda s: None)
        return g, calls

    def fault(self):
        with open(self.server_log, 'a') as f:
            f.write('[t] Client {PID: 9, Context: 1} encountered a fatal GPU error.\n')

    def test_a_fault_sends_new_tests_without_mps_until_a_fresh_server_serves(self):
        g, calls = self.guard(restarts=2)
        g.check()
        self.assertIsNone(g.thread, 'no fault: nothing to do')
        during = []
        g.sleep = lambda s: during.append(dict(g.env))
        self.fault()
        g.check()
        g.thread.join(5)
        self.assertEqual(during, [{}], 'tests start without MPS while it recovers')
        self.assertEqual(calls, ['kill nvidia-cuda-mps-server'], 'the server alone: its daemon starts a fresh one')
        self.assertEqual(g.env, {'CUDA_MPS_PIPE_DIRECTORY': '/tmp/brae-mps.x'})
        self.assertEqual(g.faults.count(), 2, 'the kill counts as a fault: what spans it runs again')
        first = g.thread
        g.check()
        self.assertIs(g.thread, first, 'a fault is handled once')
        self.fault()
        g.check()
        g.thread.join(5)
        self.assertEqual(g.env, {'CUDA_MPS_PIPE_DIRECTORY': '/tmp/brae-mps.x'})
        self.fault()
        g.check()
        g.thread.join(5)
        self.assertEqual(g.env, {}, 'two restarts, then no MPS')
        self.assertEqual(calls[-3:], ['kill nvidia-cuda-mps-server', 'stop',
                                      'kill nvidia-cuda-mps-server nvidia-cuda-mps-control'])
        self.assertEqual([e for _, e in g.events][-1], 'MPS off: no restarts left')

    def test_a_test_spanning_the_kill_runs_again_and_later_ones_use_the_fresh_daemon(self):
        g, calls = self.guard(restarts=1)
        a = argparse.Namespace(dir=self.d, refs=None, lanes_bin=None, mps_faults=g.faults, mps_guard=g)
        os.makedirs(os.path.join(a.dir, 'done'), exist_ok=True)
        real = worker.run_test

        def run(slot_dir, n, env, junit, log):          # the first test hangs on the server until the guard ends it
            out = real(slot_dir, n, env, junit, log)
            if n == 'stuck' and env.get('CUDA_MPS_PIPE_DIRECTORY'):
                self.fault()
                g.check()
                g.thread.join(5)
            return out
        with mock.patch.object(worker, 'run_test', run):
            res = worker.run_batch(a, os.path.join(self.d, 'slot'), 'b00003', {'tests': ['stuck', 'ok']})
        self.assertEqual(res['stuck']['mps_fault'], 'passed')
        self.assertEqual(open(self.runs).read().split('\n')[:-1],
                         ['stuck mps=/tmp/brae-mps.x', 'stuck mps=none', 'ok mps=/tmp/brae-mps.x'])

    def test_a_fault_names_the_test_of_the_client_that_had_it(self):
        """the server's fault line names a client PID: read while it lives, its BRAE_TEST_NAME says whose it was"""
        import subprocess
        p = subprocess.Popen([shutil.which('sleep'), '30'], env=dict(os.environ, BRAE_TEST_NAME='culprit_test'))
        self.addCleanup(p.kill)
        g, calls = self.guard()
        with open(self.server_log, 'a') as f:
            f.write('[t] Client {PID: %d, Context: 1} encountered a fatal GPU error.\n' % p.pid)
        g.check()
        g.thread.join(5)
        named = [e for _, e in g.events if e.startswith('fault: [t] Client')]
        self.assertEqual(len(named), 1, g.events)
        self.assertIn('process %d is test culprit_test (sleep)' % p.pid, named[0])
        self.assertIn('No such file', worker.client_test(2**22 + 12345))

    def test_a_client_whose_environment_is_refused_is_named_from_its_parent(self):
        """environ can be refused where cmdline and status are not: the test name then comes from the nearest parent"""
        proc = os.path.join(self.d, 'proc')

        def fake(pid, ppid, env, argv0):
            d = os.path.join(proc, str(pid))
            os.makedirs(d)
            open(os.path.join(d, 'cmdline'), 'wb').write(argv0.encode() + b'\0-case\0x\0')
            open(os.path.join(d, 'status'), 'w').write('Name:\tx\nPid:\t%d\nPPid:\t%d\n' % (pid, ppid))
            if env is None:
                os.makedirs(os.path.join(d, 'environ'))        # reading it fails, as a refusal does
            else:
                open(os.path.join(d, 'environ'), 'wb').write(b'\0'.join(e.encode() for e in env) + b'\0')
        fake(10, 1, ['HOME=/root'], '/usr/bin/ctest')
        fake(20, 10, ['BRAE_TEST_NAME=culprit_test', 'PATH=/bin'], '/bin/bash')
        fake(30, 20, ['PATH=/bin'], '/usr/bin/python3')
        fake(40, 30, None, '/opt/brae/bin/gpuInterFoam')
        got = worker.client_test(40, proc)
        self.assertEqual(got, 'process 40 is test culprit_test (gpuInterFoam), from process 20')
        fake(50, 10, None, '/opt/brae/bin/gpuPimpleFoam')
        self.assertIn('process 50 (gpuPimpleFoam): no test name (environ of 50: ', worker.client_test(50, proc))

    def test_kill_finds_the_server_by_its_whole_name(self):
        """the kernel keeps 15 characters of a program's name, so pkill -x never matches nvidia-cuda-mps-server: the
        server is found by its command line, and its control daemon is left alone unless named"""
        import signal as sig
        import subprocess
        sleep = shutil.which('sleep')
        procs = {}
        for name in (worker.MPS_SERVER, worker.MPS_CONTROL, 'other'):
            exe = os.path.join(self.d, name)
            os.symlink(sleep, exe)
            procs[name] = subprocess.Popen([exe, '60'])
        self.addCleanup(lambda: [p.kill() for p in procs.values()])
        # only these three: a machine running tests under MPS has a real server of the same user
        proc = os.path.join(self.d, 'proc')
        os.mkdir(proc)
        for p in procs.values():
            os.symlink('/proc/%d' % p.pid, os.path.join(proc, str(p.pid)))
        mps = {'CUDA_MPS_PIPE_DIRECTORY': 'x'}
        self.assertEqual(worker.kill_mps({}, proc=proc), [], 'no MPS: nothing')
        self.assertEqual(worker.kill_mps(mps, proc=proc), [procs[worker.MPS_SERVER].pid])
        self.assertEqual(procs[worker.MPS_SERVER].wait(5), -sig.SIGKILL)
        self.assertIsNone(procs[worker.MPS_CONTROL].poll())
        self.assertEqual(worker.kill_mps(mps, names=(worker.MPS_SERVER, worker.MPS_CONTROL), proc=proc),
                         [procs[worker.MPS_CONTROL].pid])
        self.assertIsNone(procs['other'].poll())

    def test_a_line_still_being_written_counts_once_whole(self):
        f = worker.MpsFaults(self.log_dir)
        with open(self.server_log, 'ab') as g:
            g.write(b'[t] Client {PID: 1} encountered a fatal ')
        self.assertEqual(f.count(), 0)
        with open(self.server_log, 'ab') as g:
            g.write(b'GPU error.\n[t] Client 2 connected\n[t] Client {PID: 3} encountered a fatal GPU error.\n')
        self.assertEqual((f.count(), f.count()), (2, 2))


class LockShare(unittest.TestCase):
    """Machine(units, capacity): a lock held by as many batches as its capacity (1 when not named) holds the rest
    back; --gpu-share counts only with the MPS server running."""

    def test_capacity(self):
        m = worker.Machine(8, {'brae_gpu': 2})
        a = m.acquire(1, False, ['brae_gpu'])
        second = []
        t0 = threading.Thread(target=lambda: second.append(m.acquire(1, False, ['brae_gpu', 'brae_bigmesh'])), daemon=True)
        t0.start()
        t0.join(0.3)
        self.assertEqual(len(second), 1, 'a second brae_gpu batch starts beside the first')
        b = second[0]
        got = []
        t = threading.Thread(target=lambda: got.append(m.acquire(1, False, ['brae_gpu'])), daemon=True)
        t.start()
        t.join(0.3)
        self.assertEqual(got, [], 'a third brae_gpu batch waits')
        c = []
        t2 = threading.Thread(target=lambda: c.append(m.acquire(1, False, ['brae_bigmesh'])), daemon=True)
        t2.start()
        t2.join(0.3)
        self.assertEqual(c, [], 'brae_bigmesh has no capacity named: one at a time')
        m.release(a)
        t.join(5)
        self.assertEqual(len(got), 1, 'a brae_gpu batch ended: the waiting one starts')
        m.release(b)
        t2.join(5)
        self.assertEqual(len(c), 1)
        m.release(got[0])
        m.release(c[0])
        self.assertEqual(m.locks, {})

    def test_share_only_under_mps(self):
        a = argparse.Namespace(gpu_share=3, mps_env={'CUDA_MPS_PIPE_DIRECTORY': '/tmp/x'})
        self.assertEqual(worker.lock_capacity(a), {'brae_gpu': 3})
        a.mps_env = {}
        self.assertEqual(worker.lock_capacity(a), {}, 'MPS did not start: one at a time')
        a.mps_env, a.gpu_share = {'CUDA_MPS_PIPE_DIRECTORY': '/tmp/x'}, 1
        self.assertEqual(worker.lock_capacity(a), {})
        a.gpu_share, a.lock_share = 3, ['brae_bigmesh=2', 'path:/tmp/x=1']
        self.assertEqual(worker.lock_capacity(a), {'brae_gpu': 3, 'brae_bigmesh': 2})
        a.mps_env = {}
        self.assertEqual(worker.lock_capacity(a), {}, 'no lock is shared without MPS')
        a.mps_env, a.lock_share = {'CUDA_MPS_PIPE_DIRECTORY': '/tmp/x'}, ['brae_bigmesh']
        self.assertRaises(ValueError, worker.lock_capacity, a)



class RefsAfter(unittest.TestCase):
    """A batch that needs records another batch's pack carries unpacks that pack first (coord.py refs_after)."""

    def serve(self, spec, packs_ok=True):
        calls = []
        a = argparse.Namespace(name='w', refs='/refs', dir='/nowhere')
        machine = types.SimpleNamespace(acquire=lambda *x: calls.append('acquire'), release=lambda h: None)

        def ensure(a_, bid, n, wait=900):
            calls.append((bid, n))
            return packs_ok

        def run(a_, slot_dir, bid, spec_):
            calls.append('run')
            return {n: {'status': 'passed'} for n in spec_['tests']}
        with mock.patch.object(worker, 'ensure_refs', ensure), mock.patch.object(worker, 'run_batch', run):
            return worker.serve_batch(a, 7, machine, '/slot', 'b00003', spec), calls

    def test_the_shared_packs_first_then_its_own(self):
        doc, calls = self.serve({'tests': ['t'], 'refs': 'replay', 'refs_after': {'b00002': 3, 'b00001': 2},
                                 'refs_parts': 1})
        self.assertEqual(calls, [('b00001', 2), ('b00002', 3), ('b00003', 1), 'acquire', 'run'])
        self.assertEqual((doc['slot'], doc['tests']), (7, {'t': {'status': 'passed'}}))

    def test_a_shared_pack_that_failed_fails_the_batch(self):
        doc, calls = self.serve({'tests': ['t'], 'refs': 'replay', 'refs_after': {'b00001': 2}}, packs_ok=False)
        self.assertIn('shares with batch b00001', doc['error'])
        self.assertNotIn('run', calls)

    def test_a_strange_refs_after_is_not_a_batch(self):
        for after in (['b00001'], {'b00003': 1}, {'x': 1}, {'b00001': 0}, {'b00001': '2'}):
            doc, calls = self.serve({'tests': ['t'], 'refs': 'replay', 'refs_after': after})
            self.assertEqual(doc.get('error'), 'not a batch', after)
            self.assertEqual(calls, [], after)



class UsageSamples(unittest.TestCase):
    def test_cpu_from_proc_stat_deltas_and_gpu_from_nvidia_smi(self):
        u = worker.Usage(every=10)
        stats = iter([(1000, 900), (2000, 1150), (3000, 2150)])     # 75 % busy, then idle
        smi = subprocess.CompletedProcess([], 0, stdout='97, 41, 30123, 412.50\n')
        with mock.patch.object(worker.Usage, 'cpu_times', staticmethod(lambda: next(stats))), \
                mock.patch.object(worker.subprocess, 'run', return_value=smi):
            u.sample(100.0)
            u.sample(105.0)                     # under `every` since the last: no sample
            u.sample(110.0)
            u.sample(120.0)
        self.assertEqual(u.take(), [[100.0, None, 97.0, 41.0, 30123.0, 412.5],
                                    [110.0, 75.0, 97.0, 41.0, 30123.0, 412.5],
                                    [120.0, 0.0, 97.0, 41.0, 30123.0, 412.5]])
        self.assertEqual(u.take(), [], 'each sample goes to one batch')

    def test_no_gpu_reading_is_none(self):
        u = worker.Usage(every=0)
        with mock.patch.object(worker.Usage, 'cpu_times', staticmethod(lambda: (10, 5))), \
                mock.patch.object(worker.subprocess, 'run', side_effect=OSError('no nvidia-smi')):
            u.sample(1.0)
        with mock.patch.object(worker.Usage, 'cpu_times', staticmethod(lambda: (10, 5))), \
                mock.patch.object(worker.subprocess, 'run',
                                  return_value=subprocess.CompletedProcess([], 0, stdout='[N/A], 3, 10, [N/A]\n')):
            u.sample(2.0)
        self.assertEqual(u.take(), [[1.0, None, None, None, None, None], [2.0, None, None, 3.0, 10.0, None]])


if __name__ == '__main__':
    unittest.main()
