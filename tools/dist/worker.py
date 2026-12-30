#!/usr/bin/env python3
"""worker.py -- run the batches tools/dist/coord.py hands this machine, one ctest run per test.

    worker.py --build BUILD --dir DIR --slots N [--units U] [--name NAME]

DIR/queue/<id>.json is a batch: {"id", "tests": [names], "units": n, "exclusive": bool, "locks": [names]}. Each of N
slots claims the oldest batch (an atomic rename into claimed/), runs its tests one after another and writes
done/<id>.json; the k-th test's JUnit file and log are done/<id>.d/t<k>.xml and .log. A free slot takes the next batch at once. DIR/queue/STOP
ends the worker when the queue is empty; DIR/heartbeat is touched every 2 s while it runs.

Each test runs as `ctest -R '^<name>$'` (escaped for CMake) with BRAE_TEST_NAME set, in the slot's copy of the build tree's
CTestTestfile.cmake files: the commands, properties and environment are ctest's own, only ctest's Testing/ files are
per slot. ctest's TIMEOUT, SKIP_RETURN_CODE, WILL_FAIL and the pass and fail expressions apply as in the build tree.

Resources on this machine: a batch holds `units` of U (its tests' MPI ranks) while it runs; it waits while another
batch holds one of its `locks` (ctest's RESOURCE_LOCK, and a fixed scratch path two tests write); an exclusive batch
(RUN_SERIAL) runs alone. With --gpu-lanes N, at most N brae runs use the GPU at once (install_gpu_lanes); the
rest of a test (OpenFOAM, its references, the comparison) is not held back. With --gpu-mps, every CUDA process of a
test shares one MPS server this worker starts and stops (start_mps); if it cannot start, the tests run without it.
With --gpu-share N and the MPS server running, N batches may hold brae_gpu at once (the identity's lock_capacity).
"""
import argparse
import glob
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET

FORMAT = 'brae-dist-1'
NAME = re.compile(r'[^\s/\\]+')        # a ctest test name: no whitespace and no path separator


def ctest_regex(name):
    """a ctest -R expression that selects exactly this name (CMake's regular expressions, not Python's)"""
    return '^' + re.sub(r'([\^$.\[\]*+?|()\\])', r'\\\1', name) + '$'


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def run(*cmd, **kw):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120, **kw).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ''


def identity(build, src):
    """what this worker runs: commit, build (CMakeCache.txt and every test executable in the tree), machine"""
    show = json.loads(run('ctest', '--test-dir', build, '--show-only=json-v1') or '{"tests": []}')
    h = hashlib.sha256(sha_file(os.path.join(build, 'CMakeCache.txt')).encode())
    for e in sorted({t['command'][0] for t in show['tests'] if t.get('command')
                     and t['command'][0].startswith(build + '/')}):
        if os.path.isfile(e):
            h.update(('%s %s\n' % (os.path.relpath(e, build), sha_file(e))).encode())
    gpu = run('nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader').splitlines()
    try:        # x86 results follow the host CPU, not the GPU: a result is only comparable with the CPU named
        cpu = next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), '')
    except OSError:
        cpu = ''
    return {'format': FORMAT, 'commit': run('git', '-C', src, 'rev-parse', 'HEAD'),
            'dirty': bool(run('git', '-C', src, 'status', '--porcelain', '--untracked-files=no')),
            'build': h.hexdigest(), 'tests': sorted(t['name'] for t in show['tests']),
            'arch': os.uname().machine, 'gpu': gpu[0] if gpu else '', 'host': socket.gethostname(),
            'cpus': os.cpu_count(), 'cpu': cpu, 'of_refs': os.environ.get('BRAE_OF_REFS', 'off')}


OUTPUT_BYTES = 4 * 2**20      # a test's output kept in its JUnit file, passed or failed


def mirror_testfiles(build, dest, lanes_bin=None):
    """the build tree's CTestTestfile.cmake files, and nothing else, under dest, and a CTestCustom.cmake that keeps up to
    OUTPUT_BYTES of each test's output. With lanes_bin (install_gpu_lanes), every path to a brae executable in them
    names its lane wrapper instead; returns how many paths were changed."""
    wrapped = set()
    if lanes_bin:
        wrapped = {e for e in os.listdir(lanes_bin) if not os.path.islink(os.path.join(lanes_bin, e))}
    roots = sorted({os.path.realpath(build), os.path.abspath(build)}, key=len, reverse=True)
    path = re.compile('(?:%s)/(brae(?:_\\w+)?)(?=[";) ]|$)' % '|'.join(re.escape(r) for r in roots), re.M)
    changed = [0]

    def lane(m):
        if m.group(1) not in wrapped:
            return m.group(0)
        changed[0] += 1
        return os.path.join(lanes_bin, m.group(1))
    for top, ds, fs in os.walk(build):
        ds[:] = [d for d in ds if d not in ('Testing', 'CMakeFiles', '_deps') and not d.startswith('.')]
        if 'CTestTestfile.cmake' in fs:
            rel = os.path.relpath(top, build)
            os.makedirs(os.path.join(dest, rel), exist_ok=True)
            src, dst = os.path.join(top, 'CTestTestfile.cmake'), os.path.join(dest, rel, 'CTestTestfile.cmake')
            shutil.copy2(src, dst)
            if wrapped:
                with open(src) as f:
                    text = path.sub(lane, f.read())
                with open(dst, 'w') as f:
                    f.write(text)
    for f in ('DartConfiguration.tcl', 'CTestCustom.cmake'):
        if os.path.exists(os.path.join(build, f)):
            shutil.copy2(os.path.join(build, f), os.path.join(dest, f))
    # a passed test's whole output in its JUnit file (ctest keeps 1,024 bytes): its GATE lines, compared across machines
    with open(os.path.join(dest, 'CTestCustom.cmake'), 'a') as f:
        f.write('\nset(CTEST_CUSTOM_MAXIMUM_PASSED_TEST_OUTPUT_SIZE %d)\nset(CTEST_CUSTOM_MAXIMUM_FAILED_TEST_OUTPUT_SIZE %d)\n'
                % (OUTPUT_BYTES, OUTPUT_BYTES))
    return changed[0]


# GPU lanes. brae runs that share one GPU slow each other far more than their number: on a GH200 held to 20 cores,
# four runs of a 640-cell case took 256 s at once against 11.7 s each alone, whatever CUDA wait mode; 48 boundary
# rows at 16 slots ran their brae 13x faster one at a time (wall 180 s -> 131 s, the same verdicts).
LANE_WRAPPER = r'''#!/bin/bash
# tools/dist GPU lane (worker.py --gpu-lanes): this brae runs once one of @N@ lanes is free. An MPI rank goes ahead
# without one (its ranks need each other), and so does a run that waited @WAIT@ s. Exec keeps brae's process, exit
# status and signals; the lane is held by the open lock file until brae exits.
real=@REAL@
dir=@DIR@
if [ -z "${OMPI_COMM_WORLD_SIZE:-}${PMIX_RANK:-}${PMI_RANK:-}${PMI_SIZE:-}" ]; then
    t0=${EPOCHREALTIME/./}
    log=$dir/waits/${BRAE_TEST_NAME:--}.log
    while :; do
        for ((i = 0; i < @N@; i++)); do
            exec {fd}>> "$dir/lane.$i"
            if flock -n "$fd"; then
                printf 'lane %d wait_us %d\n' "$i" "$(( ${EPOCHREALTIME/./} - t0 ))" >> "$log"
                exec "$real" "$@"
            fi
            exec {fd}>&-
        done
        if (( ${EPOCHREALTIME/./} - t0 > @WAIT@ * 1000000 )); then
            printf 'lane none wait_us %d\n' "$(( ${EPOCHREALTIME/./} - t0 ))" >> "$log"
            exec "$real" "$@"
        fi
        sleep 0.05
    done
fi
exec "$real" "$@"
'''


def install_gpu_lanes(build, root, lanes, wait):
    """root/bin: the build directory's top level as symlinks, but each brae executable (brae, brae_<solver>) a lane
    wrapper, so a test that finds a sibling by the binary's directory still finds it; root/lane.<i> the locks,
    root/waits/<test>.log each run's wait. Returns root/bin."""
    b = os.path.join(root, 'bin')
    os.makedirs(os.path.join(root, 'waits'), exist_ok=True)
    os.makedirs(b, exist_ok=True)
    for i in range(lanes):
        open(os.path.join(root, 'lane.%d' % i), 'a').close()
    build = os.path.realpath(build)
    for e in sorted(os.listdir(build)):
        src, dst = os.path.join(build, e), os.path.join(b, e)
        if os.path.lexists(dst):
            continue
        if re.fullmatch(r'brae(_\w+)?', e) and os.path.isfile(src) and os.access(src, os.X_OK):
            with open(dst + '.tmp', 'w') as f:
                f.write(LANE_WRAPPER.replace('@N@', str(int(lanes))).replace('@WAIT@', str(int(wait)))
                        .replace('@DIR@', shlex.quote(os.path.realpath(root))).replace('@REAL@', shlex.quote(src)))
            os.chmod(dst + '.tmp', 0o755)
            os.rename(dst + '.tmp', dst)
        else:
            os.symlink(src, dst)
    return b


def gpu_waits(root, name):
    """(runs, seconds waited, runs that went ahead without a lane) of a test's brae runs, from its wait log"""
    try:
        lines = open(os.path.join(root, 'waits', name + '.log')).read().split('\n')
    except OSError:
        return 0, 0.0, 0
    runs = [l.split() for l in lines if l.startswith('lane ')]
    return (len(runs), round(sum(int(r[3]) for r in runs if len(r) == 4) / 1e6, 3),
            sum(1 for r in runs if r[1] == 'none'))


# CUDA MPS. Separate processes on one GPU take turns (a GPU round trip: 5 us alone, 251 us with two processes, the
# kernels themselves unchanged); under one MPS server they share it: 16 runs of a 640-cell case in 41 s against 169 s
# one at a time on a GH200, every output byte-identical.
MPS_CONTROL = 'nvidia-cuda-mps-control'
CUDA_PROBE = r'''
import ctypes, sys
c = ctypes.CDLL('libcuda.so.1')
d, x = ctypes.c_int(), ctypes.c_void_p()
for f, args in (('cuInit', (0,)), ('cuDeviceGet', (ctypes.byref(d), 0)), ('cuDevicePrimaryCtxRetain', (ctypes.byref(x), d))):
    r = getattr(c, f)(*args)
    if r:
        sys.exit('%s: CUDA error %d' % (f, r))
c.cuDevicePrimaryCtxRelease(d)
'''


def cuda_probe(env, timeout=120):
    """'' once a child process opens a CUDA context on device 0 with env added (so through MPS when env names its
    pipe directory), else what failed; the worker itself never holds a context"""
    try:
        p = subprocess.run([sys.executable, '-I', '-c', CUDA_PROBE], env=dict(os.environ, **env), stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return 'CUDA probe: %s' % e
    out = p.stdout.decode(errors='replace').strip()
    return 'CUDA probe: exit %d: %s' % (p.returncode, out.splitlines()[-1][:200] if out else '') if p.returncode else ''


def mps_control(env, command, timeout=60):
    """(exit status, output) of one command to the MPS control daemon env names; (-1, why) if it cannot run"""
    exe = shutil.which(MPS_CONTROL)
    if not exe:
        return -1, 'no ' + MPS_CONTROL
    try:
        p = subprocess.run([exe], input=(command + '\n').encode(), env=dict(os.environ, **env), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, str(e)
    return p.returncode, p.stdout.decode(errors='replace').strip()


def start_mps(log_dir, probe=cuda_probe):
    """one MPS control daemon for this worker's tests: (the environment that sends a CUDA process to it, '') once a
    probe's context went through it, else ({}, why not) with the daemon stopped"""
    exe = shutil.which(MPS_CONTROL)
    if not exe:
        return {}, 'no ' + MPS_CONTROL
    # the pipe directory holds unix sockets, whose paths may not pass 107 bytes: a short directory of its own
    pipe = tempfile.mkdtemp(prefix='brae-mps.', dir='/tmp' if os.path.isdir('/tmp') else None)
    os.makedirs(log_dir, exist_ok=True)
    env = {'CUDA_MPS_PIPE_DIRECTORY': pipe, 'CUDA_MPS_LOG_DIRECTORY': os.path.realpath(log_dir)}
    try:
        p = subprocess.run([exe, '-d'], env=dict(os.environ, **env), stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        why = '%s -d: exit %d: %s' % (MPS_CONTROL, p.returncode, p.stdout.decode(errors='replace').strip()[:200]) \
            if p.returncode else ''
    except (OSError, subprocess.TimeoutExpired) as e:
        why = '%s -d: %s' % (MPS_CONTROL, e)
    if not why:
        why = probe(env)
    if not why:
        try:
            log = open(os.path.join(log_dir, 'control.log'), errors='replace').read()
        except OSError:
            log = ''
        if 'NEW CLIENT' not in log:
            why = "the probe's CUDA context did not go through the MPS daemon (no client in its control.log)"
    if why:
        stop_mps(env)
        return {}, why
    return env, ''


def stop_mps(env):
    """quit the MPS control daemon env names (and its server); nothing if env is empty"""
    if env:
        mps_control(env, 'quit')


MPS_SERVER = 'nvidia-cuda-mps-server'


def kill_mps(env, names=(MPS_SERVER,), proc='/proc'):
    """SIGKILL this user's processes whose program is one of names (the container holds only this worker's MPS
    daemon); by default its server alone, whose control daemon starts a fresh one for the next client. pkill -x cannot
    match these names: the kernel keeps 15 characters of them."""
    if not env:
        return []
    me, killed = os.getuid(), []
    for pid in os.listdir(proc):
        if not pid.isdigit():
            continue
        try:
            if os.stat(os.path.join(proc, pid)).st_uid != me:
                continue
            argv0 = open(os.path.join(proc, pid, 'cmdline'), 'rb').read().split(b'\0')[0].decode(errors='replace')
        except OSError:
            continue
        if os.path.basename(argv0) in names:
            try:
                os.kill(int(pid), signal.SIGKILL)
                killed.append(int(pid))
            except OSError:
                pass
    return killed


def client_test(pid, proc='/proc'):
    """the test a process belongs to and its program, or why not. The test is the BRAE_TEST_NAME its run set, read from
    the process or else its nearest parent that shows it: a faulted MPS client's environ was refused (Permission
    denied) on a rental while its command line, open to all, could still be read."""
    def read(p, f):
        return open(os.path.join(proc, str(p), f), 'rb').read()
    try:
        argv0 = os.path.basename(read(pid, 'cmdline').split(b'\0')[0].decode(errors='replace'))
    except OSError as e:
        return 'process %s: %s' % (pid, e.strerror)
    p, why = str(pid), None
    for _ in range(16):
        try:
            name = next((v[15:].decode(errors='replace') for v in read(p, 'environ').split(b'\0')
                         if v.startswith(b'BRAE_TEST_NAME=')), None)
            if name:
                return 'process %s is test %s (%s)%s' % (pid, name, argv0, '' if p == str(pid) else ', from process %s' % p)
        except OSError as e:
            why = why or 'environ of %s: %s' % (p, e.strerror)
        try:
            p = next(x.split()[1] for x in read(p, 'status').decode(errors='replace').splitlines()
                     if x.startswith('PPid:'))
        except (OSError, StopIteration, IndexError):
            break
        if p in ('0', '1'):
            break
    return 'process %s (%s): no test name%s' % (pid, argv0, ' (%s)' % why if why else '')


class MpsGuard:
    """After a fatal GPU error the MPS server tears its clients down and refuses new ones until all have gone, and a
    client that connects meanwhile can wait on it for good (an H200: 16 tests blocked on its socket, the GPU idle;
    killing the server freed them, and the control daemon started a fresh server for the next client). So at a fault
    new tests run without MPS; after `grace` s the server is killed, which counts as a fault (MpsFaults.bump): a test
    whose run spans it runs again without MPS. New tests then use MPS again, through a fresh server, at most
    `restarts` times; after that the daemon is stopped and the tests run without it."""

    def __init__(self, env, faults, grace=30, restarts=2, stop=None, kill=None, sleep=time.sleep):
        self.env = env                  # what a test started now runs under: {} while the server recovers
        self.faults, self.grace, self.left = faults, grace, restarts
        self.stop, self.kill, self.sleep = stop or stop_mps, kill or kill_mps, sleep
        self.seen, self.busy, self.lock, self.thread = 0, False, threading.Lock(), None
        self.events = []

    def check(self):
        """often (the heartbeat loop): a fault not handled yet starts the recovery"""
        n = self.faults.count()
        with self.lock:
            if n <= self.seen or self.busy:
                return
            self.seen, self.busy = n, True
            old, self.env = self.env, {}
            self.events.append((round(time.time(), 1), 'fault: tests now start without MPS'))
            for line in self.faults.lines[-3:]:      # whose client it was, while it may still be there
                for pid in re.findall(r'PID: (\d+)', line)[:1]:
                    self.events.append((round(time.time(), 1), 'fault: %s; %s' % (line, client_test(pid))))
        self.thread = threading.Thread(target=self._recover, args=(old,), daemon=True)
        self.thread.start()

    def _recover(self, old):
        self.sleep(self.grace)
        self.kill(old)
        self.faults.bump()
        env = {}
        if self.left > 0:
            self.left -= 1
            env = old
        else:
            self.stop(old)
            self.kill(old, names=(MPS_SERVER, MPS_CONTROL))
        with self.lock:
            self.env = env
            self.seen = self.faults.count()
            self.busy = False
            self.events.append((round(time.time(), 1), 'MPS server restarted' if env else 'MPS off: no restarts left'))


# CUDA's own messages (cudaGetErrorString 805-810) for a client the MPS server refused or dropped: a test that printed
# one did not run, whatever its verdict. The server refuses new clients (807) while it tears down after a fatal error.
MPS_REFUSED = (b'MPS client failed to connect to the MPS control daemon or the MPS server',
               b'the remote procedural call between the MPS server and the MPS client failed',
               b'MPS server is not ready to accept new MPS client requests',
               b'the hardware resources required to create MPS client have been exhausted',
               b'the hardware resources required to support device connections have been exhausted',
               b'the MPS client has been terminated by the server')


def mps_refused(log):
    """the first of CUDA's MPS client errors in a test's output, or ''"""
    try:
        data = open(log, 'rb').read()
    except OSError:
        return ''
    return next((m.decode() for m in MPS_REFUSED if m in data), '')


class MpsFaults:
    """How many fatal GPU errors the MPS server has logged so far. One client's fatal error tears down every client
    on the device (measured: the other client's context is torn down with a sticky error), so a test whose run spans
    one is run again without MPS, and that run decides."""
    MARK = b'encountered a fatal GPU error'

    def __init__(self, log_dir):
        self.path = os.path.join(log_dir, 'server.log')
        self.pos, self.n, self.part = 0, 0, b''
        self.lock = threading.Lock()
        self.lines = []                 # the last fault lines: they name the client (PID) that had the error

    def bump(self):
        """the worker itself ended the server (MpsGuard): as a fault"""
        with self.lock:
            self.n += 1

    def count(self):
        with self.lock:
            try:
                with open(self.path, 'rb') as f:
                    f.seek(self.pos)
                    data = f.read()
            except OSError:
                return self.n
            self.pos += len(data)
            lines = (self.part + data).split(b'\n')
            self.part = lines.pop()             # a line still being written: counted once it is whole
            hits = [line for line in lines if self.MARK in line]
            self.n += len(hits)
            self.lines = (self.lines + [h.decode(errors='replace')[:300] for h in hits])[-20:]
            return self.n


def junit_case(path, name):
    """(status, seconds, ctest's own status) of the test in ctest's JUnit file: passed, failed, skipped or missing"""
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return 'missing', 0.0, ''
    for c in root.iter('testcase'):
        if c.get('name') != name:
            continue
        secs = float(c.get('time') or 0)
        if c.find('failure') is not None or c.find('error') is not None:
            return 'failed', secs, c.get('status') or ''
        if c.find('skipped') is not None or c.get('status') in ('notrun', 'disabled'):
            return 'skipped', secs, c.get('status') or ''
        return 'passed', secs, c.get('status') or ''
    return 'missing', 0.0, ''


def gpu_problem(timeout=60):
    """'' while the GPU answers nvidia-smi -L (or there is no nvidia-smi), else what is wrong. A container can lose
    its GPU while the host keeps it (a host daemon-reload drops the device rule the NVIDIA hook added), and a GPU can
    fall off the bus: every test after that fails, and its failure says nothing about the code."""
    exe = shutil.which('nvidia-smi')
    if not exe:
        return ''
    try:
        p = subprocess.run([exe, '-L'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                           timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return 'nvidia-smi -L: %s' % e
    out = p.stdout.decode(errors='replace').strip()
    if p.returncode != 0 or not out.startswith('GPU '):
        return 'nvidia-smi -L: exit %d: %s' % (p.returncode, out.splitlines()[0][:200] if out else '')
    return ''


class Machine:
    """this machine's CPU units, its locks, and exclusive batches"""

    def __init__(self, units, capacity=None):
        self.lost = ''              # why the GPU is unusable: no batch is claimed and the worker ends
        self.units = units
        self.free = units
        self.running = 0
        self.capacity = dict(capacity or {})      # batches that may hold a lock at once; 1 for any lock not named
        self.locks = {}                           # lock -> batches holding it
        self.waiting = []           # batches waiting, in the order they asked
        self.cv = threading.Condition()

    def acquire(self, units, exclusive, locks):
        """Units in the order batches ask for them: a batch that needs many waits only for running ones to end, never
        for later, smaller ones (they took the units first before, and a 10-unit gate claimed at the start ran last).
        A batch waiting for a lock does not hold the line."""
        units = self.units if exclusive else min(max(1, units), self.units)
        locks = set(locks)
        me = object()
        with self.cv:
            self.waiting.append((me, units, exclusive, locks))

            def my_turn():
                for w, u, ex, lk in self.waiting:
                    if any(self.locks.get(x, 0) >= self.capacity.get(x, 1) for x in lk):
                        continue
                    return w is me and (self.running == 0 if ex else self.free >= u)
                return False
            self.cv.wait_for(my_turn)
            self.waiting = [x for x in self.waiting if x[0] is not me]
            self.free -= units
            self.running += 1
            for x in locks:
                self.locks[x] = self.locks.get(x, 0) + 1
            self.cv.notify_all()        # the next in line may fit too
        return units, locks

    def release(self, held):
        units, locks = held
        with self.cv:
            self.free += units
            self.running -= 1
            for x in locks:
                self.locks[x] -= 1
                if not self.locks[x]:
                    del self.locks[x]
            self.cv.notify_all()


def records_here(d, p):
    """every record part the queued batch p needs is here (its own pack, and the packs it shares, unless taken)"""
    try:
        spec = json.load(open(p))
        packs = [(os.path.basename(p)[:-5], int(spec.get('refs_parts') or 0))]
        packs += [(b, int(n)) for b, n in (spec.get('refs_after') or {}).items()]
    except (OSError, ValueError, TypeError, AttributeError):
        return False
    with PACKS_LOCK:
        taken = set(PACKS)
    return all(b in taken or all(os.path.exists(os.path.join(d, 'queue', '%s.a%03d.tar' % (b, k))) for k in range(n))
               for b, n in packs)


def claim(d, slot):
    """the oldest queued batch whose records are all here, else the oldest: a slot does not wait for one pack to cross
    while another batch is ready"""
    queued = []
    for p in glob.glob(os.path.join(d, 'queue', '*.json')):
        try:
            queued.append((os.path.getmtime(p), p))
        except OSError:
            continue                    # claimed meanwhile by another slot
    queued.sort()
    ready = [x for x in queued if records_here(d, x[1])]
    for _, p in ready + [x for x in queued if x not in ready]:
        bid = os.path.basename(p)[:-5]
        dst = os.path.join(d, 'claimed', '%s.%d.json' % (bid, slot))
        try:
            os.rename(p, dst)
        except OSError:
            continue
        try:
            return bid, json.load(open(dst)), dst
        except (OSError, ValueError):
            return bid, None, dst
    return None


PART_BYTES = 16 << 20       # as the coordinator's: the relay holds a whole file in memory
REFS_MODES = ('off', 'generate', 'replay', 'strict')


def refs_env(a, mode):
    """The environment tools/of_refs needs for a batch's mode (the coordinator names it): generate records into
    REFS/staging; replay and strict read REFS/store through its trusted manifest; off runs OpenFOAM fresh. The gates'
    own result cache stays off in every mode but off, so each test's OpenFOAM runs are its own or a reference."""
    if mode in (None, 'off'):
        return {}
    if not a.refs:
        raise ValueError('reference mode %s asked of a machine with no reference directory' % mode)
    env = {'BRAE_OF_REFS': mode, 'BRAE_OF_REFS_SHIMS': os.path.join(a.refs, 'shims'),
           'BRAE_OF_REFS_HASHES': os.path.join(a.refs, 'hashes'), 'BRAE_OF_REFS_ROOT': a.src_root,
           'BRAE_OF_CACHE': 'off'}
    if mode == 'generate':
        env['BRAE_OF_REFS_STORE'] = os.path.join(a.refs, 'staging')
    else:
        env['BRAE_OF_REFS_STORE'] = os.path.join(a.refs, 'store')
        env['BRAE_OF_REFS_MANIFEST'] = os.path.join(a.refs, 'manifest.txt')
    return env


UNPACK = threading.Lock()


def take_refs(a, bid, n, wait=900):
    """The batch's records, sent by the coordinator as queue/<batch>.a<k>.tar parts: joined and unpacked into REFS/store
    and REFS/manifest.txt (tools/of_refs unpack checks every path, line and record), one batch at a time."""
    parts = [os.path.join(a.dir, 'queue', '%s.a%03d.tar' % (bid, k)) for k in range(n)]
    t0 = time.time()
    while not all(os.path.exists(p) for p in parts):
        if time.time() - t0 > wait:
            return False
        time.sleep(0.5)
    logs = os.path.join(a.dir, 'done', bid + '.d')       # the unpack's report comes back with the batch's logs
    os.makedirs(logs, exist_ok=True)
    tar = os.path.join(a.refs, '.%s.tar' % bid)
    with open(tar, 'wb') as out:
        for p in parts:
            with open(p, 'rb') as f:
                shutil.copyfileobj(f, out)
    with UNPACK:
        rc = subprocess.run([sys.executable, os.path.join(a.src_root, 'tools', 'of_refs', 'ofrefs.py'), 'unpack',
                             os.path.join(a.refs, 'store'), os.path.join(a.refs, 'manifest.txt'), tar],
                            stdout=subprocess.DEVNULL, stderr=open(os.path.join(logs, 'refs-unpack.log'), 'w'),
                            stdin=subprocess.DEVNULL).returncode
    for p in parts + [tar]:
        os.unlink(p)
    return rc == 0


PACKS, PACKS_LOCK, PACK_LOCKS = {}, threading.Lock(), {}


def ensure_refs(a, bid, n, wait=900):
    """take_refs once per pack, by whichever batch needs it first: the batch that carries it or one that runs beside
    it and needs some of its records (the coordinator's refs_after). The outcome stays: a pack that failed fails
    every batch that needs it, and the coordinator sends their records again."""
    with PACKS_LOCK:
        lk = PACK_LOCKS.setdefault(bid, threading.Lock())
    with lk:
        if bid not in PACKS:
            PACKS[bid] = take_refs(a, bid, n, wait)
        return PACKS[bid]


def run_test(slot_dir, n, env, junit, log):
    """one ctest run of test n: (status, seconds, ctest's exit status, ctest's own status)"""
    with open(log, 'wb') as f:
        rc = subprocess.run(['ctest', '--test-dir', slot_dir, '-R', ctest_regex(n), '--no-tests=error',
                             '--output-on-failure', '--output-junit', junit], stdout=f, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, env=dict(env, BRAE_TEST_NAME=n)).returncode
    st, secs, raw = junit_case(junit, n)
    if st != 'missing' and (rc == 0) != (st in ('passed', 'skipped')):
        st = 'inconsistent'            # ctest's exit status and its JUnit disagree: neither is believed
    return st, secs, rc, raw


def no_mps(env):
    return {e: v for e, v in env.items() if not e.startswith('CUDA_MPS_')}


def run_batch(a, slot_dir, bid, spec):
    out = os.path.join(a.dir, 'done', bid + '.d')
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, **refs_env(a, spec.get('refs')))
    faults = getattr(a, 'mps_faults', None)
    guard = getattr(a, 'mps_guard', None)
    res = {}
    own = set(spec.get('no_mps') or [])
    for k, n in enumerate(spec['tests']):
        if guard:                       # the daemon of the moment, or none while it recovers
            env = dict(no_mps(env), **guard.env)
        junit, log = os.path.join(out, 't%03d.xml' % k), os.path.join(out, 't%03d.log' % k)
        t0 = time.time()
        if env.get('BRAE_OF_REFS'):
            env['BRAE_OF_REFS_LOG'] = os.path.join(out, 't%03d.refs.jsonl' % k)
        if getattr(a, 'lanes_bin', None) and os.path.exists(os.path.join(a.lanes_root, 'waits', n + '.log')):
            os.unlink(os.path.join(a.lanes_root, 'waits', n + '.log'))     # a test run here before: this run's only
        before = faults.count() if faults else 0
        # a fatal GPU error it causes on purpose would end every client of the server
        st, secs, rc, raw = run_test(slot_dir, n, no_mps(env) if n in own else env, junit, log)
        shared_fault = ''
        refused = mps_refused(log) if faults else ''
        if faults and n not in own and (faults.count() > before or refused):
            # a fatal GPU error on the shared server while it ran, its own or another test's, or the server refused it:
            # this result is not the test's, whatever it says (a test meant to fail would pass on a torn-down brae).
            # Its own context decides.
            shared_fault = st
            for f in (junit, log):
                if os.path.exists(f):
                    os.rename(f, f[:-4] + '.mpsfault' + f[-4:])
            if env.get('BRAE_OF_REFS'):
                env['BRAE_OF_REFS_LOG'] = os.path.join(out, 't%03d.rerun.refs.jsonl' % k)
            st, secs, rc, raw = run_test(slot_dir, n, no_mps(env), junit, log)
        res[n] = {'status': st, 'secs': secs, 'ctest_rc': rc, 'wall': round(time.time() - t0, 3),
                  'started': round(t0, 3), 'junit_status': raw}
        if n in own:
            res[n]['mps'] = 'off'
        if shared_fault:
            res[n]['mps_fault'] = shared_fault          # the first run's status; the run without MPS gave the verdict
            if refused:
                res[n]['mps_refused'] = refused
        if getattr(a, 'lanes_bin', None):
            res[n]['gpu_runs'], res[n]['gpu_wait'], res[n]['gpu_nolane'] = gpu_waits(a.lanes_root, n)
    return res


def send_records(a, bid, n_tests):
    """In generate mode: what the batch's runs recorded in REFS/staging, packed (tools/of_refs pack_staging) into
    done/<batch>.d/refs.a<k>.tar parts, which go back with the batch's logs. Returns (parts, records), or an error."""
    sys.path.insert(0, os.path.join(a.src_root, 'tools', 'of_refs'))
    import ofrefs
    out = os.path.join(a.dir, 'done', bid + '.d')
    logs = [os.path.join(out, 't%03d.refs.jsonl' % k) for k in range(n_tests)]
    buf = io.BytesIO()
    try:
        rc, n = ofrefs.pack_staging(os.path.join(a.refs, 'staging'), logs, buf)
    except Exception as e:      # noqa: BLE001 - reported with the batch, its verdicts stand
        return 'pack failed: %s' % e
    if rc != 0:
        return 'pack failed: exit %s' % rc
    data, k = buf.getvalue(), 0
    for k0 in range(0, len(data) if n else 0, PART_BYTES):
        with open(os.path.join(out, '.refs.tmp'), 'wb') as f:
            f.write(data[k0:k0 + PART_BYTES])
        os.rename(os.path.join(out, '.refs.tmp'), os.path.join(out, 'refs.a%03d.tar' % k))
        k += 1
    return k, n


class Usage:
    """The machine's CPU and GPU use every `every` seconds: [time, CPU busy %, GPU %, GPU memory-controller %, GPU
    memory MiB, GPU W] (None where nvidia-smi gave nothing). Each batch's result takes the samples since the last."""
    QUERY = 'utilization.gpu,utilization.memory,memory.used,power.draw'

    def __init__(self, every=10.0):
        self.every, self.last, self.samples, self.lock, self.cpu = every, 0.0, [], threading.Lock(), None

    @staticmethod
    def cpu_times():
        with open('/proc/stat') as f:
            v = [int(x) for x in f.readline().split()[1:]]
        return sum(v[:8]), v[3] + (v[4] if len(v) > 4 else 0)     # all (guest is inside user), idle + iowait

    def sample(self, t=None):
        t = time.time() if t is None else t
        if t - self.last < self.every:
            return
        self.last = t
        try:
            tot, idle = self.cpu_times()
        except (OSError, ValueError, IndexError):
            tot = idle = None
        busy = None
        if self.cpu and tot is not None and tot > self.cpu[0]:
            busy = round(100.0 * (1 - (idle - self.cpu[1]) / (tot - self.cpu[0])), 1)
        self.cpu = (tot, idle) if tot is not None else None
        gpu = [None] * 4
        try:
            out = subprocess.run(['nvidia-smi', '--query-gpu=' + self.QUERY, '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True, timeout=10, stdin=subprocess.DEVNULL).stdout
            line = out.splitlines()[0].split(',')
            gpu = [float(x) if x.strip().replace('.', '', 1).isdigit() else None for x in line[:4]]
        except (OSError, subprocess.SubprocessError, IndexError, ValueError):
            pass
        with self.lock:
            self.samples.append([round(t, 1), busy] + gpu)

    def take(self):
        with self.lock:
            out, self.samples = self.samples, []
        return out


USAGE = Usage()


def slot_loop(a, k, machine):
    slot_dir = os.path.join(a.dir, 'slots', str(k))
    mirror_testfiles(a.build, slot_dir, getattr(a, 'lanes_bin', None))
    while not machine.lost:
        got = claim(a.dir, k)
        if got is None:
            if os.path.exists(os.path.join(a.dir, 'queue', 'STOP')) or os.path.exists(os.path.join(a.dir, 'STOP')):
                return
            time.sleep(0.5)
            continue
        bid, spec, claimed = got
        try:
            doc = serve_batch(a, k, machine, slot_dir, bid, spec)
        except Exception as e:      # noqa: BLE001 - the batch is reported, so the coordinator runs it again
            doc = {'id': bid, 'worker': a.name, 'error': 'worker exception: %s: %s' % (type(e).__name__, e)}
        doc['usage'] = USAGE.take()
        if getattr(a, 'mps_guard', None) and a.mps_guard.events:
            doc['mps_events'] = list(a.mps_guard.events)
        tmp = os.path.join(a.dir, 'done', '.%s.json' % bid)
        with open(tmp, 'w') as f:
            json.dump(doc, f)
        os.rename(tmp, os.path.join(a.dir, 'done', bid + '.json'))
        os.unlink(claimed)
        if doc.get('gpu'):
            machine.lost = machine.lost or doc['gpu']


def serve_batch(a, k, machine, slot_dir, bid, spec):
    """the result document of one claimed batch"""
    t0 = time.time()
    if not spec or not isinstance(spec.get('tests'), list) or not all(
            isinstance(n, str) and NAME.fullmatch(n) for n in spec['tests']) \
            or spec.get('refs', 'off') not in REFS_MODES:
        return {'id': bid, 'worker': a.name, 'error': 'not a batch'}
    if spec.get('refs', 'off') != 'off' and not a.refs:
        return {'id': bid, 'worker': a.name, 'error': 'no reference directory on this machine'}
    after = spec.get('refs_after') or {}
    if not isinstance(after, dict) or not all(isinstance(d, str) and re.fullmatch(r'b\d{5,9}', d) and d != bid
                                              and isinstance(n, int) and 0 < n < 100000 for d, n in after.items()):
        return {'id': bid, 'worker': a.name, 'error': 'not a batch'}
    for d, n in sorted(after.items()):
        if not ensure_refs(a, d, n):
            return {'id': bid, 'worker': a.name,
                    'error': 'the OpenFOAM records it shares with batch %s did not come or did not check' % d}
    if spec.get('refs_parts') and not ensure_refs(a, bid, int(spec['refs_parts'])):
        return {'id': bid, 'worker': a.name, 'error': 'its OpenFOAM records did not come or did not check'}
    held = machine.acquire(int(spec.get('units') or 1), bool(spec.get('exclusive')), spec.get('locks') or [])
    t1 = time.time()
    try:
        tests = run_batch(a, slot_dir, bid, spec)
    finally:
        machine.release(held)
    if any(r['status'] not in ('passed', 'skipped') for r in tests.values()):
        why = gpu_problem()
        if why:                 # the coordinator runs the batch again elsewhere; this machine is done
            return {'id': bid, 'worker': a.name, 'error': 'the GPU is unusable here: ' + why, 'gpu': why}
    doc = {'id': bid, 'worker': a.name, 'slot': k, 'tests': tests, 'claimed': round(t0, 3),
           'waited': round(t1 - t0, 3), 'wall': round(time.time() - t1, 3)}
    if spec.get('refs') == 'generate' and spec.get('collect'):
        got = send_records(a, bid, len(spec['tests']))
        if isinstance(got, tuple):
            doc['refs_parts'], doc['refs_records'] = got
        else:
            doc['refs_error'] = got
    return doc


def failed(a, why, rc):
    """tools/dist/serve.sh's failed file, for the machine's owner; returns rc"""
    print(why, file=sys.stderr)
    with open(os.path.join(a.dir, 'failed.tmp'), 'w') as f:
        f.write(why + '\n')
    os.rename(os.path.join(a.dir, 'failed.tmp'), os.path.join(a.dir, 'failed'))
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', required=True)
    ap.add_argument('--dir', required=True)
    ap.add_argument('--slots', type=int, required=True)
    ap.add_argument('--units', type=int, default=os.cpu_count())
    ap.add_argument('--name', default=socket.gethostname())
    ap.add_argument('--src')
    ap.add_argument('--refs', help='tools/of_refs directory (shims, hashes, staging, store, manifest.txt) for batches '
                                   'that name a reference mode')
    ap.add_argument('--gpu-lanes', type=int, default=0,
                    help='at most this many brae runs use the GPU at once (0: no limit)')
    ap.add_argument('--gpu-lane-wait', type=float, default=60,
                    help='seconds a brae run waits for a lane before it goes ahead without one')
    ap.add_argument('--gpu-mps', action='store_true',
                    help="run the tests' CUDA processes under one MPS server (without it if it cannot start)")
    # 12 brae_gpu tests on a GH200, OpenFOAM replayed: one at a time 621 s, three at once 813 s without MPS and 238 s
    # under it, every verdict and GATE line the same
    ap.add_argument('--gpu-share', type=int, default=1,
                    help='with the MPS server running, this many batches may hold brae_gpu at once')
    ap.add_argument('--lock-share', action='append', default=[], metavar='LOCK=N',
                    help='with the MPS server running, N batches may hold LOCK at once (resources.json mps_share)')
    a = ap.parse_args()
    a.build = os.path.realpath(a.build)
    a.src_root = os.path.realpath(a.src or os.path.dirname(a.build))
    for sub in ('queue', 'claimed', 'done', 'slots'):
        os.makedirs(os.path.join(a.dir, sub), exist_ok=True)
    why = gpu_problem()
    if why:
        return failed(a, 'the GPU is unusable: ' + why, 1)
    a.lanes_root = os.path.join(a.dir, 'gpu-lanes')
    a.lanes_bin = install_gpu_lanes(a.build, a.lanes_root, a.gpu_lanes, a.gpu_lane_wait) if a.gpu_lanes > 0 else None
    a.mps_env, a.mps_why = start_mps(os.path.join(a.dir, 'mps-log')) if a.gpu_mps else ({}, '')
    if a.mps_why:
        print('worker: running without MPS: ' + a.mps_why, flush=True)
    os.environ.update(a.mps_env)            # every ctest a slot starts inherits it
    a.mps_faults = MpsFaults(a.mps_env['CUDA_MPS_LOG_DIRECTORY']) if a.mps_env else None
    a.mps_guard = MpsGuard(a.mps_env, a.mps_faults) if a.mps_env else None
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))     # through the finally below: the daemon is stopped
    try:
        return serve(a)
    finally:
        stop_mps(a.mps_guard.env if a.mps_guard else a.mps_env)


def lock_capacity(a):
    """batches that may hold a lock at once here, only on a running MPS server: brae_gpu --gpu-share times, and each
    --lock-share LOCK=N"""
    if not a.mps_env:
        return {}
    cap = {'brae_gpu': a.gpu_share} if a.gpu_share > 1 else {}
    for x in getattr(a, 'lock_share', None) or []:
        k, _, v = x.partition('=')
        if not k or not v.isdigit():
            raise ValueError('--lock-share %r: LOCK=N' % x)
        if int(v) > 1:
            cap[k] = int(v)
    return cap


def serve(a):
    ident = identity(a.build, a.src or os.path.dirname(a.build))
    ident.update(name=a.name, slots=a.slots, units=a.units, started=time.time(), refs=bool(a.refs),
                 gpu_lanes=a.gpu_lanes if a.lanes_bin else 0,
                 gpu_lane_paths=mirror_testfiles(a.build, os.path.join(a.dir, 'slots', '0'), a.lanes_bin),
                 gpu_mps=bool(a.mps_env), gpu_mps_off=a.mps_why, lock_capacity=lock_capacity(a))
    try:                                    # serve.sh's build times and compiler-cache counts, when it wrote them
        ident['build_info'] = json.load(open(os.environ['BRAE_DIST_BUILD_INFO']))
    except (KeyError, OSError, ValueError):
        pass
    tmp = os.path.join(a.dir, '.identity.json')
    with open(tmp, 'w') as f:
        json.dump(ident, f)
    os.rename(tmp, os.path.join(a.dir, 'identity.json'))
    machine = Machine(a.units, ident['lock_capacity'])
    threads = [threading.Thread(target=slot_loop, args=(a, k, machine), daemon=True) for k in range(a.slots)]
    for t in threads:
        t.start()
    hb = os.path.join(a.dir, 'heartbeat')
    while any(t.is_alive() for t in threads) and not machine.lost:
        with open(hb + '.tmp', 'w') as f:
            f.write('%.0f\n' % time.time())
        os.rename(hb + '.tmp', hb)
        USAGE.sample()
        if getattr(a, 'mps_guard', None):
            a.mps_guard.check()
        time.sleep(2)
    if machine.lost:
        # no heartbeat from now: the coordinator loses this machine and runs what it holds elsewhere; the tests still
        # running here end with the container (or the job)
        sys.stdout.flush()
        rc = failed(a, 'the GPU became unusable: ' + machine.lost, 3)
        stop_mps(a.mps_guard.env if getattr(a, 'mps_guard', None) else a.mps_env)
        os._exit(rc)
    with open(os.path.join(a.dir, 'finished'), 'w') as f:
        f.write('%.0f\n' % time.time())
    return 0


if __name__ == '__main__':
    sys.exit(main())
