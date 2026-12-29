#!/usr/bin/env python3
"""tools/dist/worker.py: a slot survives a batch another slot claimed under it, and a batch that raises comes back as
an error the coordinator runs again, never as a slot that silently stops. A failure on a machine whose GPU no longer
answers is never a verdict."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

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
        worker.mirror_testfiles = lambda build, dest: os.makedirs(dest, exist_ok=True)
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
        worker.mirror_testfiles = lambda build, dest: os.makedirs(dest, exist_ok=True)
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


if __name__ == '__main__':
    unittest.main()
