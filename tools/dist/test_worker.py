#!/usr/bin/env python3
"""tools/dist/worker.py: a slot survives a batch another slot claimed under it, and a batch that raises comes back as
an error the coordinator runs again, never as a slot that silently stops."""
import json
import os
import shutil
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


if __name__ == '__main__':
    unittest.main()
