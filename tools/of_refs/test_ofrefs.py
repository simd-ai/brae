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
from unittest import mock
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
OFREFS = os.path.join(HERE, 'ofrefs.py')
sys.path.insert(0, HERE)
import ofrefs  # noqa: E402

# reads the case's boundary value and writes a "solution" from it; its banner changes on every run, like OpenFOAM's
FAKE_SOLVER = r'''#!/usr/bin/env python3
import os, sys, time
case = sys.argv[sys.argv.index('-case') + 1] if '-case' in sys.argv else '.'
v = float(open(os.path.join(case, '0', 'U')).read().split('value')[1].split(';')[0])
v += int(os.environ.get('BRAE_K_PASSES', '0'))      # read from the environment, as dumpInterfaceK does
opt = os.path.join(case, 'system', 'fvOptions')   # optional, as OpenFOAM's: absent here
if os.path.exists(opt):
    v += 0.5
os.makedirs(os.path.join(case, '1'), exist_ok=True)
open(os.path.join(case, '1', 'U'), 'w').write('internalField uniform %.17g;\n' % (v * 2.5))
print('Time = %.6f (banner)' % time.time())
print('solved value %.17g' % (v * 2.5))
'''

FAKE_MESHER = r'''#!/usr/bin/env python3
import os, shutil, sys
case = sys.argv[sys.argv.index('-case') + 1] if '-case' in sys.argv else '.'
sets = os.path.join(case, 'sets')
shutil.rmtree(sets, ignore_errors=True)        # as snappyHexMesh -overwrite clears the old mesh's sets
assert not os.path.exists(sets)                # and then looks for them
old = os.path.join(case, 'old')
if os.path.isdir(old):
    os.rmdir(old)                              # removed unlisted (empty), then looked for
assert not os.path.exists(old)
stamp = os.path.join(case, 'stamp')
if os.path.isfile(stamp):
    os.unlink(stamp)                           # a file removed unread, then looked for
assert not os.path.exists(stamp)
v = open(os.path.join(case, '0', 'U')).read()
os.makedirs(os.path.join(case, 'mesh'), exist_ok=True)
open(os.path.join(case, 'mesh', 'points'), 'w').write('meshed from %d bytes\\n' % len(v))
'''


class Env:
    def __init__(self, root):
        self.root = root
        self.appbin = os.path.join(root, 'appbin')
        os.makedirs(self.appbin)
        prog = os.path.join(self.appbin, 'fakeFoam')
        open(prog, 'w').write(FAKE_SOLVER)
        os.chmod(prog, 0o755)
        mesher = os.path.join(self.appbin, 'fakeMesher')
        open(mesher, 'w').write(FAKE_MESHER)
        os.chmod(mesher, 0o755)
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

    def run(self, case, mode, store, manifest=None, test=None, log=None, extra=None):
        env = dict(self.base, BRAE_OF_REFS=mode, BRAE_OF_REFS_STORE=store, **(extra or {}))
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


def corrupt_part(p):
    """Flips a byte in the middle of the part's largest member: a tar ends in zero padding, which a change can hit
    without touching a record, and how much padding there is depends on the paths the records hold."""
    data = bytearray(open(p, 'rb').read())
    with tarfile.open(fileobj=io.BytesIO(bytes(data)), mode='r:') as tar:
        m = max(tar.getmembers(), key=lambda m: m.size)
    data[m.offset_data + m.size // 2] ^= 0xff
    open(p, 'wb').write(bytes(data))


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

    def test_a_brae_variable_the_program_reads_is_in_the_key(self):
        """the same case run with another value of a variable the program reads is a new run, in generate as in replay"""
        c = self.e.case('passes', '1')
        outs = []
        for n in ('1', '2'):
            shutil.rmtree(os.path.join(c, '1'), ignore_errors=True)
            rc, out, err = self.e.run(c, 'generate', self.staging, log=self.log, extra={'BRAE_K_PASSES': n})
            self.assertEqual(rc, 0, err)
            outs.append(solution(c))
        self.assertNotEqual(outs[0], outs[1], 'the second run is not the first one replayed')
        rc, out = self.e.tool('publish', self.staging, self.store, self.manifest)
        self.assertEqual(rc, 0, out)
        for n, want in (('2', outs[1]), ('1', outs[0])):
            shutil.rmtree(os.path.join(c, '1'), ignore_errors=True)
            rc, out, err = self.e.run(c, 'strict', self.store, self.manifest, extra={'BRAE_K_PASSES': n})
            self.assertEqual((rc, solution(c)), (0, want), err)
        shutil.rmtree(os.path.join(c, '1'), ignore_errors=True)
        rc, out, err = self.e.run(c, 'strict', self.store, self.manifest, extra={'BRAE_K_PASSES': '3'})
        self.assertEqual(rc, 3, 'no record for a value never run')

    def test_a_miss_says_why(self):
        """a replay that runs OpenFOAM fresh says why no record matched: the input that differs from the nearest
        record, a path the record found missing that is there now, or no record of the command at all"""
        log = os.path.join(self.tmp, 'replay.log')

        def miss(case, *extra):
            env = dict(self.e.base, BRAE_OF_REFS='replay', BRAE_OF_REFS_STORE=self.store,
                       BRAE_OF_REFS_MANIFEST=self.manifest, BRAE_OF_REFS_LOG=log)
            p = subprocess.run(['fakeFoam', '-case', case] + list(extra), env=env, capture_output=True, text=True,
                               stdin=subprocess.DEVNULL)
            self.assertEqual(p.returncode, 0, p.stderr)
            e = [json.loads(line) for line in open(log)][-1]
            self.assertEqual((e['result'], e['why']), ('fresh', 'no reference'))
            return e['miss']
        open(os.path.join(self.right, '0', 'U'), 'w').write('boundary { inlet { type fixedValue; value 3; } }\n')
        self.assertEqual(miss(self.right), '1 recorded: inputs differ in @/0/U')
        open(os.path.join(self.right, '0', 'U'), 'w').write('boundary { inlet { type fixedValue; value 1; } }\n')
        self.reset()
        ps = [json.load(open(os.path.join(r, 'pathset.json'))) for r, _, fs in os.walk(self.store)
              if 'pathset.json' in fs]
        self.assertIn('@/system/fvOptions', ps[0]['missing'])
        os.makedirs(os.path.join(self.right, 'system'), exist_ok=True)
        open(os.path.join(self.right, 'system', 'fvOptions'), 'w').write('{}\n')
        self.assertEqual(miss(self.right), '1 recorded: there @/system/fvOptions')
        self.assertEqual(miss(self.wrong, '-noFunctionObjects'), 'no record of this command')

    def test_a_run_that_removes_what_it_later_looks_for_matches_again(self):
        """snappyHexMesh -overwrite removes the old mesh's sets, then looks for them: the record needs them as they
        were at the start, not absent, or it never matches the next run that meets them"""
        def mesh(case, mode, store, manifest=None, log=None):
            env = dict(self.e.base, BRAE_OF_REFS=mode, BRAE_OF_REFS_STORE=store)
            if manifest:
                env['BRAE_OF_REFS_MANIFEST'] = manifest
            if log:
                env['BRAE_OF_REFS_LOG'] = log
            return subprocess.run(['fakeMesher', '-case', case], env=env, capture_output=True, text=True,
                                  stdin=subprocess.DEVNULL)

        def with_sets(text):
            shutil.rmtree(os.path.join(self.right, 'mesh'), ignore_errors=True)
            os.makedirs(os.path.join(self.right, 'sets'), exist_ok=True)
            os.makedirs(os.path.join(self.right, 'old'), exist_ok=True)
            open(os.path.join(self.right, 'stamp'), 'w').write('a\n')
            open(os.path.join(self.right, 'sets', 'c0'), 'w').write(text)
        staging, store, manifest = (os.path.join(self.tmp, n) for n in ('mstaging', 'mstore', 'mmanifest.txt'))
        with_sets('cells 1 2 3\n')
        p = mesh(self.right, 'generate', staging)
        self.assertEqual(p.returncode, 0, p.stderr)
        rc, out = self.e.tool('publish', staging, store, manifest)
        self.assertEqual(rc, 0, out)
        ps = [json.load(open(os.path.join(r, 'pathset.json'))) for r, _, fs in os.walk(store) if 'pathset.json' in fs]
        self.assertNotIn('@/sets', ps[0]['missing'])
        with_sets('cells 1 2 3\n')
        p = mesh(self.right, 'strict', store, manifest)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.right, 'sets')), 'the replay removes them as the run did')
        self.assertTrue(os.path.exists(os.path.join(self.right, 'mesh', 'points')))
        with_sets('cells 4 5\n')
        p = mesh(self.right, 'strict', store, manifest)
        self.assertEqual(p.returncode, 0, 'a file the run removed unread cannot change what it computes')
        with_sets('cells 1 2 3\n')
        open(os.path.join(self.right, 'sets', 'c1'), 'w').write('cells 9\n')
        p = mesh(self.right, 'strict', store, manifest)
        self.assertEqual(p.returncode, ofrefs.EXIT_STRICT_MISS, 'it listed the sets it removed: other names, no match')
        shutil.rmtree(os.path.join(self.right, 'sets'))
        p = mesh(self.right, 'strict', store, manifest)
        self.assertEqual(p.returncode, ofrefs.EXIT_STRICT_MISS, 'nor with no sets at all')
        with_sets('cells 1 2 3\n')
        open(os.path.join(self.right, 'stamp'), 'w').write('b\n')
        p = mesh(self.right, 'strict', store, manifest)
        self.assertEqual(p.returncode, ofrefs.EXIT_STRICT_MISS, 'a file it looked for again is kept as it was')
        with_sets('cells 1 2 3\n')
        os.rmdir(os.path.join(self.right, 'old'))
        p = mesh(self.right, 'strict', store, manifest)
        self.assertEqual(p.returncode, ofrefs.EXIT_STRICT_MISS, 'nor without the directory it removed unlisted')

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

    def pack_of(self, test):
        idx = os.path.join(self.tmp, 'index.json')
        rc, out = self.e.tool('index', self.manifest, self.log)
        self.assertEqual(rc, 0, out)
        open(idx, 'w').write(out)
        p = subprocess.run([sys.executable, OFREFS, 'pack', self.store, self.manifest, idx, test],
                           env=self.e.base, capture_output=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout

    def unpack(self, data, local, man):
        src = os.path.join(self.tmp, 'pack.tar')
        open(src, 'wb').write(data)
        p = subprocess.run([sys.executable, OFREFS, 'unpack', local, man, src], env=self.e.base,
                           capture_output=True, text=True)
        return p.returncode, p.stderr

    def retar(self, data, change):
        """the same pack with change(name, bytes) -> (name, bytes) applied to each member"""
        out = io.BytesIO()
        with tarfile.open(fileobj=io.BytesIO(data)) as src, tarfile.open(fileobj=out, mode='w') as dst:
            for m in src:
                name, body = change(m.name, src.extractfile(m).read())
                info = tarfile.TarInfo(name)
                info.size = len(body)
                dst.addfile(info, io.BytesIO(body))
        return out.getvalue()

    def test_unpack_gives_an_empty_machine_what_one_test_needs(self):
        local, man = os.path.join(self.tmp, 'm1'), os.path.join(self.tmp, 'm1.manifest')
        rc, err = self.unpack(self.pack_of('row_right'), local, man)
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(open(man).read().splitlines()), 1)
        rc, out, err = self.e.run(self.right, 'strict', local, man)
        self.assertEqual(rc, 0, err)
        self.assertEqual(solution(self.right), self.fresh[self.right])
        rc, out, err = self.e.run(self.wrong, 'strict', local, man)
        self.assertEqual(rc, ofrefs.EXIT_STRICT_MISS)
        rc, err = self.unpack(self.pack_of('row_right'), local, man)        # again: nothing changes
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(open(man).read().splitlines()), 1)

    def test_a_run_beside_an_unpack_sees_whole_records(self):
        """a machine unpacks one batch's pack while another batch's run looks records up: a run that read the manifest
        before the pack came finds the pack's records sound, and no record is in the store before the manifest
        lists it; a record no manifest lists is still refused"""
        local, man = os.path.join(self.tmp, 'm7'), os.path.join(self.tmp, 'm7.manifest')
        open(man, 'w').close()
        os.makedirs(local)
        old = os.environ.get('BRAE_OF_REFS_MANIFEST')
        os.environ['BRAE_OF_REFS_MANIFEST'] = man
        try:
            early = ofrefs.Store(local)            # read the (empty) manifest before the pack arrived
        finally:
            if old is None:
                os.environ.pop('BRAE_OF_REFS_MANIFEST')
            else:
                os.environ['BRAE_OF_REFS_MANIFEST'] = old
        src = os.path.join(self.tmp, 'pack7.tar')
        open(src, 'wb').write(self.pack_of('row_right'))
        seen = []
        real = ofrefs.write_file

        def watch(dst, data):
            if dst.endswith('/entry.json'):
                rel = os.path.relpath(dst, local)
                seen.append((rel, rel in ofrefs.read_manifest(man)))
            real(dst, data)
        with mock.patch.object(ofrefs, 'write_file', watch), mock.patch.object(ofrefs, 'say', lambda *a: None):
            self.assertEqual(ofrefs.cmd_unpack(local, man, src), 0)
        self.assertTrue(seen and all(listed for _, listed in seen), seen)
        for rel, _ in seen:
            prekey, psid, digest = rel.split('/')[2:5]
            entry, eid = early.entry(prekey, psid, digest)
            self.assertEqual(eid, ofrefs.read_manifest(man)[rel])
        # a record planted beside them, listed nowhere: refused, the manifest read again or not
        rel = seen[0][0]
        prekey, psid, _ = rel.split('/')[2:5]
        planted = os.path.join(local, *rel.split('/')[:5])[:-64] + 'f' * 64
        os.makedirs(planted)
        shutil.copy(os.path.join(local, rel), os.path.join(planted, 'entry.json'))
        with self.assertRaises(ofrefs.Corrupt):
            early.entry(prekey, psid, 'f' * 64)

    def test_unpack_refuses_a_path_outside_the_store(self):
        local, man = os.path.join(self.tmp, 'm2'), os.path.join(self.tmp, 'm2.manifest')
        for evil in ('../escaped', 'blobs/ab/notahash.z', '/etc/x', 'ofrefs-1/x/entry.json'):
            bad = self.retar(self.pack_of('row_right'),
                             lambda n, b, evil=evil: (evil, b) if n.startswith('blobs/') else (n, b))
            rc, err = self.unpack(bad, local, man)
            self.assertEqual(rc, ofrefs.EXIT_CORRUPT, evil)
            self.assertIn('refused member', err)
        self.assertFalse(os.path.exists(man))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, 'escaped')))

    def test_unpack_refuses_a_changed_blob_and_lists_nothing(self):
        local, man = os.path.join(self.tmp, 'm3'), os.path.join(self.tmp, 'm3.manifest')
        def flip(n, b):
            if n.startswith('blobs/'):
                d = bytearray(zlib.decompress(b))
                d[len(d) // 2] ^= 1
                return n, zlib.compress(bytes(d))
            return n, b
        rc, err = self.unpack(self.retar(self.pack_of('row_right'), flip), local, man)
        self.assertEqual(rc, ofrefs.EXIT_CORRUPT, err)
        self.assertFalse(os.path.exists(man))

    def test_unpack_refuses_a_line_that_contradicts_the_machine(self):
        local, man = os.path.join(self.tmp, 'm4'), os.path.join(self.tmp, 'm4.manifest')
        data = self.pack_of('row_right')
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            line = t.extractfile('manifest.part').read().decode().split()
        open(man, 'w').write('%s %s\n' % ('0' * 64, line[1]))
        rc, err = self.unpack(data, local, man)
        self.assertEqual(rc, ofrefs.EXIT_CORRUPT, err)
        self.assertEqual(open(man).read().split()[0], '0' * 64)

    def test_unpack_refuses_a_record_its_manifest_part_does_not_vouch_for(self):
        local, man = os.path.join(self.tmp, 'm5'), os.path.join(self.tmp, 'm5.manifest')
        part = lambda n, b: (n, ('%s %s\n' % ('1' * 64, b.decode().split()[1])).encode()) if n == 'manifest.part' \
            else (n, b)                                                                         # noqa: E731
        rc, err = self.unpack(self.retar(self.pack_of('row_right'), part), local, man)
        self.assertEqual(rc, ofrefs.EXIT_CORRUPT, err)
        self.assertFalse(os.path.exists(man))

    def test_a_batch_takes_its_records_from_the_coordinator_to_the_worker(self):
        """tools/dist: the coordinator packs a batch's records into parts in the machine's queue, the worker joins and
        unpacks them, and the test then replays strictly from the machine's own store; a part that was changed makes
        the batch an error and the coordinator forgets it sent those records"""
        import argparse
        import types
        sys.path.insert(0, os.path.join(HERE, '..', 'dist'))
        import coord
        import worker
        idx = os.path.join(self.tmp, 'index.json')
        rc, out = self.e.tool('index', self.manifest, self.log)
        open(idx, 'w').write(out)
        mdir, refs = os.path.join(self.tmp, 'machine'), os.path.join(self.tmp, 'mrefs')
        os.makedirs(os.path.join(mdir, 'queue'))
        os.makedirs(os.path.join(mdir, 'done'))
        os.makedirs(refs)
        c = types.SimpleNamespace(a=argparse.Namespace(refs='strict'), refs_failed=[], refs_bytes=0, batch_rels={},
                                  log=lambda *x, **k: None,
                                  refs={'x86': {'store': self.store, 'manifest': self.manifest, 'index': json.loads(out)}})
        m = coord.Machine('m', mdir, 'x86')
        t = types.SimpleNamespace(name='row_right')
        n = coord.Coordinator.ship_refs(c, m, 'b00001', [t])
        self.assertGreaterEqual(n, 1)
        self.assertEqual(coord.Coordinator.ship_refs(c, m, 'b00002', [t]), 0, 'sent twice')
        # b00002 may run before b00001 (a lock shared under MPS): it names b00001's pack while that is in flight
        m.inflight['b00001'] = {}
        self.assertEqual(coord.Coordinator.refs_after(c, m, 'b00002', [t]), {'b00001': n})
        self.assertEqual(coord.Coordinator.refs_after(c, m, 'b00001', [t]), {}, 'its own pack')
        m.inflight.clear()
        self.assertEqual(coord.Coordinator.refs_after(c, m, 'b00002', [t]), {}, 'b00001 done: its records are there')
        w = argparse.Namespace(dir=mdir, refs=refs, src_root=os.path.join(HERE, '..', '..'))
        worker.PACKS.clear()
        self.assertTrue(worker.ensure_refs(w, 'b00001', n, wait=5), 'b00002 unpacks b00001\'s pack')
        self.assertEqual(os.listdir(os.path.join(mdir, 'queue')), [], 'parts left behind')
        self.assertTrue(worker.ensure_refs(w, 'b00001', n, wait=5), 'then b00001 finds it unpacked')
        rc, out_, err = self.e.run(self.right, 'strict', os.path.join(refs, 'store'), os.path.join(refs, 'manifest.txt'))
        self.assertEqual(rc, 0, err)
        self.assertEqual(solution(self.right), self.fresh[self.right])
        # a changed part: the worker refuses the batch
        t2 = types.SimpleNamespace(name='row_wrong')
        n2 = coord.Coordinator.ship_refs(c, m, 'b00003', [t2])
        p0 = os.path.join(mdir, 'queue', 'b00003.a000.tar')
        corrupt_part(p0)
        self.assertFalse(worker.ensure_refs(w, 'b00003', n2, wait=5))
        self.assertFalse(worker.ensure_refs(w, 'b00003', n2, wait=5), 'every batch that needs it fails')
        self.assertIn('unpack', open(os.path.join(mdir, 'done', 'b00003.d', 'refs-unpack.log')).read())
        self.assertEqual(len(open(os.path.join(refs, 'manifest.txt')).read().splitlines()), 1, 'listed a bad record')

    def test_a_record_worth_less_than_its_bytes_stays_behind(self):
        """tools/dist --refs-min-gain: a record goes only when its OpenFOAM run took at least that many seconds per GiB
        it carries; one that stays behind runs OpenFOAM on the machine, as with records off, and the summary counts it"""
        import argparse
        import types
        sys.path.insert(0, os.path.join(HERE, '..', 'dist'))
        import coord
        rc, out = self.e.tool('index', self.manifest, self.log)
        index = json.loads(out)
        rel = index['row_right'][0]
        e = json.load(open(os.path.join(self.store, rel)))
        size = sum(os.path.getsize(f) for f in [os.path.join(self.store, rel),
                                                 os.path.join(self.store, *rel.split('/')[:4], 'pathset.json')]
                   + [os.path.join(self.store, 'blobs', h[:2], h + '.z') for h in set(ofrefs.record_blobs(e))])
        worth = e['secs'] * 2**30 / size          # its seconds per GiB
        short = types.SimpleNamespace(name='row_right', est={'x86': 10.0})
        long_ = types.SimpleNamespace(name='row_right', est={'x86': 500.0})
        # a long test's batch is judged by --refs-min-gain-long, the others by --refs-min-gain
        for k, (t, gain, gain_long, sent) in enumerate(((short, worth * 1.01, 0, False), (short, worth * 0.99, 0, True),
                                                        (short, worth * 1.01, worth * 0.99, False),
                                                        (long_, worth * 1.01, worth * 0.99, True),
                                                        (long_, worth * 1.01, 0, False))):
            mdir = os.path.join(self.tmp, 'gain%d' % k)
            os.makedirs(os.path.join(mdir, 'queue'))
            c = types.SimpleNamespace(a=argparse.Namespace(refs='replay', refs_min_gain=gain, long_s=400,
                                                           refs_min_gain_long=gain_long), refs_failed=[],
                                      refs_bytes=0, batch_rels={}, costs={}, unshipped={}, log=lambda *x, **k: None,
                                      refs={'x86': {'store': self.store, 'manifest': self.manifest, 'index': index}})
            c.record_cost = lambda root, r, c=c: coord.Coordinator.record_cost(c, root, r)
            m = coord.Machine('m', mdir, 'x86')
            n = coord.Coordinator.ship_refs(c, m, 'b00001', [t])
            self.assertEqual(n > 0, sent, (k, gain, gain_long))
            self.assertEqual(c.costs[rel], (e['secs'], size))
            self.assertEqual(c.unshipped, {} if sent else {('m', rel): (e['secs'], size)})
            self.assertEqual(rel in m.shipped, sent)
        # the machine that was not sent it replays nothing and runs OpenFOAM: the same solution as fresh
        local, man = os.path.join(self.tmp, 'm9'), os.path.join(self.tmp, 'm9.manifest')
        os.makedirs(local)
        open(man, 'w').close()
        rc, out_, err = self.e.run(self.right, 'replay', local, man)
        self.assertEqual(rc, 0, err)
        self.assertEqual(solution(self.right), self.fresh[self.right])
        # a record that cannot be read is sent, so that its pack names what is wrong with it
        c.costs.clear()
        self.assertEqual(coord.Coordinator.record_cost(c, self.store, 'ofrefs-1/00/nothing/here/entry.json'),
                         (float('inf'), 0))

    def test_records_a_generate_batch_made_come_back_and_publish(self):
        """tools/dist the other way: a machine's generate batch packs what it recorded beside its logs, the coordinator
        unpacks it into a collection store, publish puts it in a trusted store, and a strict run elsewhere replays it.
        A changed part is refused and the batch named; its verdicts stand."""
        import argparse
        import types
        sys.path.insert(0, os.path.join(HERE, '..', 'dist'))
        import coord
        import worker
        mdir, refs = os.path.join(self.tmp, 'gm'), os.path.join(self.tmp, 'grefs')
        out = os.path.join(mdir, 'done', 'b00007.d')
        os.makedirs(out)
        case = self.e.case('fresh', '5')
        rc, _, err = self.e.run(case, 'generate', os.path.join(refs, 'staging'), test='row_fresh',
                                log=os.path.join(out, 't000.refs.jsonl'))
        self.assertEqual(rc, 0, err)
        fresh = solution(case)
        w = argparse.Namespace(dir=mdir, refs=refs, src_root=os.path.join(HERE, '..', '..'))
        parts, n = worker.send_records(w, 'b00007', 1)
        self.assertEqual((n, parts >= 1), (1, True))
        coll = os.path.join(self.tmp, 'collect')
        c = types.SimpleNamespace(a=argparse.Namespace(refs_collect=coll), refs_failed=[], refs_bytes=0,
                                  refs_collected=0, log=lambda *x, **k: None)
        m = coord.Machine('x86-a', mdir, 'x86')
        coord.Coordinator.collect_refs(c, m, 'b00007', {'refs_parts': parts, 'refs_records': n, 'tests': {}})
        self.assertEqual((c.refs_failed, c.refs_collected), ([], 1))
        trusted, tman = os.path.join(self.tmp, 'trusted'), os.path.join(self.tmp, 'trusted.txt')
        rc, out_ = self.e.tool('publish', os.path.join(coll, 'x86', 'store'), trusted, tman)
        self.assertEqual(rc, 0, out_)
        self.assertIn('1 added', out_)
        shutil.rmtree(os.path.join(case, '5'), ignore_errors=True)
        rc, _, err = self.e.run(case, 'strict', trusted, tman)
        self.assertEqual(rc, 0, err)
        self.assertEqual(solution(case), fresh)
        # a part changed on the way: refused and named
        os.makedirs(os.path.join(mdir, 'done', 'b00008.d'))
        shutil.copy(os.path.join(out, 't000.refs.jsonl'), os.path.join(mdir, 'done', 'b00008.d', 't000.refs.jsonl'))
        parts, n = worker.send_records(w, 'b00008', 1)
        p0 = os.path.join(mdir, 'done', 'b00008.d', 'refs.a000.tar')
        corrupt_part(p0)
        coord.Coordinator.collect_refs(c, m, 'b00008', {'refs_parts': parts, 'refs_records': n, 'tests': {'t': {}}})
        self.assertEqual([f['batch'] for f in c.refs_failed], ['b00008'])
        # a worker that sent nothing while asked to collect is named too
        coord.Coordinator.collect_refs(c, m, 'b00009', {'tests': {}})
        self.assertEqual([f['batch'] for f in c.refs_failed], ['b00008', 'b00009'])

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


class EnvKey(unittest.TestCase):
    def test_the_tools_variables_are_keyed_and_the_harness_ones_are_not(self):
        places = mock.Mock(text=lambda v: v)
        env = {'BRAE_K_PASSES': '3', 'BRAE_DUMP_ITER': '5', 'BRAE_TEST_NAME': 't', 'BRAE_OF_REFS_LOG': '/x',
               'BRAE_BIN': '/b', 'BRAE_SIMPLE_CASE_SOLVER': '1', 'GITHUB_RUN_ID': '1', 'FOAM_APPBIN': '/a'}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(sorted(ofrefs.env_key(places)), ['BRAE_DUMP_ITER', 'BRAE_K_PASSES', 'FOAM_APPBIN'])

    def test_no_openfoam_side_source_reads_a_variable_left_out_of_the_key(self):
        import re
        root = os.path.dirname(os.path.dirname(HERE))
        read = set()
        for d, _, files in os.walk(root):
            if '.git' in d.split(os.sep):
                continue
            for f in files:
                if f.endswith(('.C', '.H')) or (d.startswith(os.path.join(root, 'tools')) and f.endswith(('.cpp', '.h'))):
                    text = open(os.path.join(d, f), errors='replace').read()
                    read |= set(re.findall(r'(?:getenv|getEnv)\s*\(\s*"(BRAE_[A-Z0-9_]+)"', text))
        self.assertTrue({'BRAE_K_PASSES', 'BRAE_DUMP_ITER'} <= read, read)
        self.assertEqual(sorted(read - set(ofrefs.ENV_TOOL_NAMES)), [], 'add these to ENV_TOOL_NAMES')


class MissWhy(unittest.TestCase):
    def test_a_miss_names_the_inputs_of_the_nearest_record(self):
        d = tempfile.mkdtemp(prefix='ofrefs-why-')
        self.addCleanup(shutil.rmtree, d, True)
        for n in 'abcde':
            open(os.path.join(d, n), 'w').write(n)
        places = ofrefs.Places(d)
        ps = {'files': ['@/' + n for n in 'abcde'], 'missing': [], 'listed': [], 'env': []}
        now = ofrefs.input_hashes(places, ps)
        far = dict(now, **{'@/' + n: 'other' for n in 'abcde'})
        near = dict(now, **{'@/b': 'other'})
        store = mock.Mock()
        store.input_hashes.return_value = [far, near]
        self.assertEqual(ofrefs.miss_why(store, places, 'k', [('p', ps)]), '1 recorded: inputs differ in @/b')
        store.input_hashes.return_value = [far]
        self.assertEqual(ofrefs.miss_why(store, places, 'k', [('p', ps)]),
                         '1 recorded: inputs differ in @/a, @/b, @/c (+2)')
        store.input_hashes.return_value = []          # records made before input hashes were kept
        self.assertEqual(ofrefs.miss_why(store, places, 'k', [('p', ps), ('q', ps)]), '2 recorded: inputs differ (x2)')


if __name__ == '__main__':
    if '--require-tools' in sys.argv:
        sys.argv.remove('--require-tools')
        missing = [t for t in ('strace', 'mpirun') if not shutil.which(t)]
        if missing:
            print('of_refs tests need %s on PATH' % ' and '.join(missing))
            sys.exit(1)
    unittest.main(verbosity=2)
