#!/usr/bin/env python3
"""Failure-injection tests for tools/of_refs/ofrefs.py, with a stand-in OpenFOAM program (no OpenFOAM, no GPU).

    python3 tools/of_refs/test_ofrefs.py        (needs strace, as recording does, and Open MPI's mpirun)

Each test records the condition and its wrong form of a small case, publishes them as a trusted run would, then
breaks the store or the inputs and checks the shim refuses or recomputes, never replays the wrong thing.
"""
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
OFREFS = os.path.join(HERE, 'ofrefs.py')
sys.path.insert(0, HERE)
import ofrefs  # noqa: E402

# reads the case's boundary value and writes a "solution" from it; its banner changes on every run, like OpenFOAM's
FAKE_SOLVER = r'''#!/usr/bin/env python3
import os, sys, time
case = sys.argv[sys.argv.index('-case') + 1] if '-case' in sys.argv else '.'
v = float(open(os.path.join(case, '0', 'U')).read().split('value')[1].split(';')[0])
os.makedirs(os.path.join(case, '1'), exist_ok=True)
open(os.path.join(case, '1', 'U'), 'w').write('internalField uniform %.17g;\n' % (v * 2.5))
print('Time = %.6f (banner)' % time.time())
print('solved value %.17g' % (v * 2.5))
'''


class Env:
    def __init__(self, root):
        self.root = root
        self.appbin = os.path.join(root, 'appbin')
        os.makedirs(self.appbin)
        prog = os.path.join(self.appbin, 'fakeFoam')
        open(prog, 'w').write(FAKE_SOLVER)
        os.chmod(prog, 0o755)
        self.shims = os.path.join(root, 'shims')
        self.base = dict(os.environ, FOAM_APPBIN=self.appbin, PATH=self.appbin + ':' + os.environ['PATH'],
                         HOME=os.path.join(root, 'home'))
        self.base.pop('BRAE_OF_REFS_MANIFEST', None)
        os.makedirs(self.base['HOME'])
        subprocess.run([sys.executable, OFREFS, 'shims', self.shims], env=self.base, check=True,
                       capture_output=True)
        self.base['PATH'] = self.shims + ':' + self.base['PATH']
        self.base['BRAE_OF_REFS_SHIMS'] = self.shims

    def case(self, name, value):
        d = os.path.join(self.root, 'cases', name)
        os.makedirs(os.path.join(d, '0'), exist_ok=True)
        os.makedirs(os.path.join(d, 'system'), exist_ok=True)
        open(os.path.join(d, 'system', 'controlDict'), 'w').write('application fakeFoam;\n')
        open(os.path.join(d, '0', 'U'), 'w').write('boundary { inlet { type fixedValue; value %s; } }\n' % value)
        return d

    def run(self, case, mode, store, manifest=None, test=None, log=None):
        env = dict(self.base, BRAE_OF_REFS=mode, BRAE_OF_REFS_STORE=store)
        if manifest:
            env['BRAE_OF_REFS_MANIFEST'] = manifest
        if test:
            env['BRAE_TEST_NAME'] = test
        if log:
            env['BRAE_OF_REFS_LOG'] = log
        p = subprocess.run(['fakeFoam', '-case', case], env=env, capture_output=True, text=True,
                           stdin=subprocess.DEVNULL)
        return p.returncode, p.stdout, p.stderr

    def tool(self, *args):
        p = subprocess.run([sys.executable, OFREFS] + list(args), env=self.base, capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr


def solution(case):
    p = os.path.join(case, '1', 'U')
    return open(p).read() if os.path.exists(p) else None


def records(store):
    return sorted(ofrefs.iter_entries(store))


@unittest.skipUnless(shutil.which('strace'), 'recording needs strace')
class Refs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='ofrefs-test-')
        self.e = Env(self.tmp)
        self.staging = os.path.join(self.tmp, 'staging')
        self.store = os.path.join(self.tmp, 'store')
        self.manifest = os.path.join(self.tmp, 'manifest.txt')
        self.log = os.path.join(self.tmp, 'gen.log')
        self.right = self.e.case('right', '1')       # the condition
        self.wrong = self.e.case('wrong', '2')       # its wrong form
        for c, t in ((self.right, 'row_right'), (self.wrong, 'row_wrong')):
            rc, out, err = self.e.run(c, 'generate', self.staging, test=t, log=self.log)
            self.assertEqual(rc, 0, err)
        self.fresh = {c: solution(c) for c in (self.right, self.wrong)}
        rc, out = self.e.tool('publish', self.staging, self.store, self.manifest)
        self.assertEqual(rc, 0, out)
        self.assertIn('2 added', out)
        self.reset()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def reset(self):
        for c in (self.right, self.wrong):
            shutil.rmtree(os.path.join(c, '1'), ignore_errors=True)

    def replay(self, case, mode='replay', manifest=True):
        return self.e.run(case, mode, self.store, self.manifest if manifest else None)

    def test_replay_matches_fresh(self):
        for c in (self.right, self.wrong):
            rc, out, err = self.replay(c, 'strict')
            self.assertEqual(rc, 0, err)
            self.assertEqual(solution(c), self.fresh[c])
        self.assertNotEqual(self.fresh[self.right], self.fresh[self.wrong])

    def test_replay_needs_a_manifest(self):
        rc, out, err = self.replay(self.right, manifest=False)
        self.assertEqual(rc, 2)
        self.assertIn('needs BRAE_OF_REFS_MANIFEST', err)
        self.assertIsNone(solution(self.right))

    def test_stale_input_recomputes(self):
        open(os.path.join(self.right, '0', 'U'), 'w').write('boundary { inlet { type fixedValue; value 3; } }\n')
        rc, out, err = self.replay(self.right)
        self.assertEqual(rc, 0, err)
        self.assertIn('%.17g' % 7.5, solution(self.right))       # computed from the new input, not the record
        rc, out, err = self.replay(self.right, 'strict')
        self.assertEqual(rc, ofrefs.EXIT_STRICT_MISS)

    def test_corrupt_blob_fails_before_the_case_changes(self):
        e = json.load(open(records(self.store)[0]))
        h = [v[0] for v in e['changed'].values()][0]
        p = ofrefs.Store(self.store).blob_path(h)
        os.chmod(p, 0o644)
        data = bytearray(open(p, 'rb').read())
        data[-3] ^= 0xFF
        open(p, 'wb').write(bytes(data))
        failed = 0
        for c in (self.right, self.wrong):
            rc, out, err = self.replay(c)
            if rc == ofrefs.EXIT_CORRUPT:
                failed += 1
                self.assertIsNone(solution(c))
                self.assertFalse([f for f in os.listdir(c) if f.endswith('.ofrefs-tmp')])
            else:
                self.assertEqual(rc, 0, err)
        self.assertEqual(failed, 1)
        rc, out = self.e.tool('check', self.store)
        self.assertEqual(rc, 1, out)

    def test_missing_blob_fails(self):
        e = json.load(open(records(self.store)[0]))
        os.unlink(ofrefs.Store(self.store).blob_path(e['output'][0][1]))
        codes = sorted(self.replay(c)[0] for c in (self.right, self.wrong))
        self.assertEqual(codes, [0, ofrefs.EXIT_CORRUPT])

    def test_swapped_controls_fail(self):
        a, b = records(self.store)
        for p in (a, b):
            os.chmod(p, 0o644)
        ra, rb = open(a, 'rb').read(), open(b, 'rb').read()
        open(a, 'wb').write(rb)
        open(b, 'wb').write(ra)
        for c in (self.right, self.wrong):
            rc, out, err = self.replay(c)
            self.assertEqual(rc, ofrefs.EXIT_CORRUPT, err)
            self.assertIsNone(solution(c))

    def test_swapped_controls_with_a_rewritten_manifest_still_fail(self):
        # even a manifest regenerated over the swapped store: each record names where it belongs
        a, b = records(self.store)
        for p in (a, b):
            os.chmod(p, 0o644)
        ra, rb = open(a, 'rb').read(), open(b, 'rb').read()
        open(a, 'wb').write(rb)
        open(b, 'wb').write(ra)
        rc, out = self.e.tool('manifest', self.store)
        os.chmod(self.manifest, 0o644)
        open(self.manifest, 'w').write(out)
        for c in (self.right, self.wrong):
            rc, out, err = self.replay(c)
            self.assertEqual(rc, ofrefs.EXIT_CORRUPT, err)
            self.assertIn('says it belongs at', err)

    def test_record_not_in_manifest_fails(self):
        os.chmod(self.manifest, 0o644)
        lines = open(self.manifest).read().splitlines()
        open(self.manifest, 'w').write(lines[0] + '\n')
        codes = sorted(self.replay(c)[0] for c in (self.right, self.wrong))
        self.assertEqual(codes, [0, ofrefs.EXIT_CORRUPT])

    def test_tampered_pathset_fails(self):
        p = os.path.join(os.path.dirname(os.path.dirname(records(self.store)[0])), 'pathset.json')
        os.chmod(p, 0o644)
        ps = json.load(open(p))
        ps['files'] = [f for f in ps['files'] if not f.endswith('/0/U')]   # drop the input that differs
        open(p, 'w').write(ofrefs.canon(ps))
        codes = sorted(self.replay(c)[0] for c in (self.right, self.wrong))
        self.assertIn(ofrefs.EXIT_CORRUPT, codes)

    def test_bad_manifest_fails(self):
        os.chmod(self.manifest, 0o644)
        open(self.manifest, 'a').write('not-a-hash somewhere\n')
        rc, out, err = self.replay(self.right)
        self.assertEqual(rc, ofrefs.EXIT_CORRUPT)

    def test_publish_refuses_a_corrupt_record(self):
        e = json.load(open(records(self.staging)[0]))
        p = ofrefs.Store(self.staging).blob_path(e['output'][0][1])
        open(p, 'wb').write(b'garbage')
        store2, man2 = os.path.join(self.tmp, 'store2'), os.path.join(self.tmp, 'manifest2.txt')
        rc, out = self.e.tool('publish', self.staging, store2, man2)
        self.assertEqual(rc, 1)
        self.assertIn('REFUSED', out)
        self.assertEqual(len(ofrefs.read_manifest(man2)), 1)

    def test_verify_agrees_with_the_record(self):
        log = os.path.join(self.tmp, 'verify.log')
        for c in (self.right, self.wrong):
            rc, out, err = self.e.run(c, 'verify', self.store, self.manifest, log=log)
            self.assertEqual(rc, 0, err)
        results = [json.loads(line)['result'] for line in open(log)]
        self.assertEqual(results, ['verify_same', 'verify_same'])

    def test_pack_ships_only_the_tests_records(self):
        idx = os.path.join(self.tmp, 'index.json')
        rc, out = self.e.tool('index', self.manifest, self.log)
        self.assertEqual(rc, 0, out)
        open(idx, 'w').write(out)
        self.assertEqual(sorted(json.loads(out)), ['row_right', 'row_wrong'])
        p = subprocess.run([sys.executable, OFREFS, 'pack', self.store, self.manifest, idx, 'row_right'],
                           env=self.e.base, capture_output=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        local = os.path.join(self.tmp, 'local')
        with tarfile.open(fileobj=io.BytesIO(p.stdout)) as t:
            t.extractall(local)
        self.assertEqual(len(records(local)), 1)
        rc, out, err = self.e.run(self.right, 'strict', local, self.manifest)
        self.assertEqual(rc, 0, err)
        self.assertEqual(solution(self.right), self.fresh[self.right])
        rc, out, err = self.e.run(self.wrong, 'strict', local, self.manifest)
        self.assertEqual(rc, ofrefs.EXIT_STRICT_MISS)

    @unittest.skipUnless(shutil.which('mpirun'), 'needs Open MPI')
    def test_mpirun_run_is_recorded_and_replayed(self):
        case = self.e.case('par', '4')
        st = os.path.join(self.tmp, 'mpi-staging')
        env = dict(self.e.base, BRAE_OF_REFS='generate', BRAE_OF_REFS_STORE=st, OMPI_MCA_hwloc_base_binding_policy='none',
                   BRAE_OF_REFS_LOG=os.path.join(self.tmp, 'mpi.log'))
        cmd = ['mpirun', '-np', '2', '--oversubscribe', 'fakeFoam', '-case', case]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        self.assertEqual(p.returncode, 0, p.stderr)
        fresh = solution(case)
        ev = [json.loads(line) for line in open(env['BRAE_OF_REFS_LOG'])]
        self.assertEqual([e['result'] for e in ev], ['recorded'], ev)
        self.assertEqual(ev[0]['app'], 'mpirun')
        store, man = os.path.join(self.tmp, 'mpi-store'), os.path.join(self.tmp, 'mpi-man.txt')
        self.assertEqual(self.e.tool('publish', st, store, man)[0], 0)
        shutil.rmtree(os.path.join(case, '1'))
        env.update(BRAE_OF_REFS='strict', BRAE_OF_REFS_STORE=store, BRAE_OF_REFS_MANIFEST=man)
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(solution(case), fresh)

    def test_only_openfoam_programs_are_routed(self):
        other = os.path.join(self.tmp, 'brae-like')
        open(other, 'w').write('#!/bin/sh\n')
        os.chmod(other, 0o755)
        os.environ['FOAM_APPBIN'] = self.e.appbin
        try:
            self.assertIsNone(ofrefs.mpirun_program(['mpirun', '-np', '2', other], self.e.shims))
            self.assertEqual(ofrefs.mpirun_program(['mpirun', '-np', '2', os.path.join(self.e.appbin, 'fakeFoam')],
                                                   self.e.shims), 3)
        finally:
            del os.environ['FOAM_APPBIN']
        self.assertFalse(os.path.exists(os.path.join(self.e.shims, 'brae-like')))


if __name__ == '__main__':
    if '--require-tools' in sys.argv:
        sys.argv.remove('--require-tools')
        missing = [t for t in ('strace', 'mpirun') if not shutil.which(t)]
        if missing:
            print('of_refs tests need %s on PATH' % ' and '.join(missing))
            sys.exit(1)
    unittest.main(verbosity=2)
