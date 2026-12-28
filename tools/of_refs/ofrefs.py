#!/usr/bin/env python3
"""ofrefs.py -- record OpenFOAM's runs once and replay them, byte for byte, where every input is the same.

The suite runs OpenFOAM v2412 as the reference brae is compared against: the condition and its wrong form in every
row gate, the oracle run of every *_vs_openfoam gate. Those runs depend only on their inputs and on OpenFOAM, so a
run recorded once can stand in for the same run later. brae is never recorded or replayed: only programs found in
OpenFOAM's application directories (and mpirun when it launches one) go through here.

    BRAE_OF_REFS=<mode> OFBASHRC=tools/of_refs/bashrc ...   a test, with OpenFOAM's programs routed through here
    ofrefs.py shims <dir>               write the shim directory (one link per OpenFOAM program, and mpirun)
    ofrefs.py stats <log>               hits, misses and time saved, from BRAE_OF_REFS_LOG
    ofrefs.py manifest <store>          the store's manifest: every entry's id and the SHA-256 of its record
    ofrefs.py check <store>             every entry and blob against the manifest (exit 1 on any difference)

MODES (BRAE_OF_REFS)
  off       every program runs as if this did not exist (the default)
  generate  replay what is recorded; run the rest under strace and record it in BRAE_OF_REFS_STORE
  replay    replay what is recorded; run the rest fresh, unrecorded
  strict    replay what is recorded; a run with no record fails (exit 3) instead of running
  verify    run everything fresh; where a record exists, compare the fresh outputs with it (BRAE_OF_REFS_LOG)

A RECORD is keyed by everything the run read. Under strace the run's every file access is seen: the files it read (by
their bytes), the names it looked up and did not find, the directories it listed (by their names), the programs it
executed and the libraries it loaded. Its command line, the part of its environment OpenFOAM and Open MPI read, its
stdin, and every variable its dictionaries name go in too. A replay happens only when every one of those is the same
now; any difference is a miss and OpenFOAM runs. The record holds what the run changed in its case directory (files
written, files and directories removed), its stdout and stderr in order, and its exit status. A run that writes
outside its case directory, reads a pipe, or ends on a signal is never recorded.

INTEGRITY. Blobs are stored by the SHA-256 of their bytes and checked when read. With BRAE_OF_REFS_MANIFEST set, a
record is used only when its SHA-256 is in that manifest; a record present but not listed, or a blob whose bytes do
not match, fails the run (exit 4): a corrupt or untrusted reference is never replayed and never skipped silently.
"""
import errno
import hashlib
import json
import os
import re
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zlib

FORMAT = 'ofrefs-1'
MODES = ('off', 'generate', 'replay', 'strict', 'verify')
EXIT_STRICT_MISS = 3
EXIT_CORRUPT = 4
# environment OpenFOAM, Open MPI and libc read: these and every variable a dictionary names are in the key
ENV_PREFIXES = ('WM_', 'FOAM_', 'MPI_', 'OMPI_', 'OPAL_', 'PMIX_', 'HWLOC_', 'OMP_', 'LC_', 'APPTAINERENV_',
                'SINGULARITYENV_')
ENV_NAMES = ('LANG', 'LANGUAGE', 'TZ', 'LD_PRELOAD', 'LD_LIBRARY_PATH', 'BRAE_TIME_PIN')
# paths whose reads say nothing about a run's result (the kernel's views, MPI's session files, user and host lookups)
IGNORED_PREFIXES = ('/proc/', '/sys/', '/dev/', '/run/', '/var/run/', '/tmp/ompi', '/tmp/openmpi', '/tmp/pmix',
                    '/etc/passwd', '/etc/group', '/etc/nsswitch.conf', '/etc/hosts', '/etc/resolv.conf',
                    '/etc/host.conf', '/etc/gai.conf', '/etc/hostname')
# writes outside the case a run may make without changing what it computes: MPI's shared memory and session files
EPHEMERAL_WRITES = ('/dev/', '/proc/', '/tmp/ompi', '/tmp/openmpi', '/tmp/pmix', '/run/user/')
MAX_ENTRY_BYTES = 4 * 2**30
# a reference is kept only when fetching it is no slower than running OpenFOAM again: its bytes at most the run's
# seconds times this rate (BRAE_OF_REFS_RATE, bytes per second), or under KEEP_BYTES whatever the run took
KEEP_RATE = 50e6
KEEP_BYTES = 4 * 2**20


def env_bool(name):
    return os.environ.get(name, '') not in ('', '0')


def test_ident():
    """the test this run belongs to: BRAE_TEST_NAME, else the command line of the process ctest started (the
    ancestor just below ctest), which tools/dist maps to the test's name"""
    name = os.environ.get('BRAE_TEST_NAME')
    if name:
        return name
    pid, below = os.getpid(), None
    for _ in range(64):
        try:
            stat = open('/proc/%d/stat' % pid).read()
            comm = stat[stat.index('(') + 1:stat.rindex(')')]
            ppid = int(stat[stat.rindex(')') + 2:].split()[1])
        except (OSError, ValueError):
            return ''
        if comm == 'ctest':
            if below is None:
                return ''
            try:
                return 'cmd:' + open('/proc/%d/cmdline' % below, 'rb').read().rstrip(b'\0').replace(b'\0', b' ').decode(
                    'utf-8', 'replace')
            except OSError:
                return ''
        if ppid <= 1:
            return ''
        below, pid = pid, ppid
    return ''


def log_event(**kw):
    path = os.environ.get('BRAE_OF_REFS_LOG')
    if not path:
        return
    kw.setdefault('t', round(time.time(), 3))
    kw.setdefault('test', test_ident())
    line = (json.dumps(kw, sort_keys=True) + '\n').encode()
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def say(msg):
    os.write(2, ('of_refs: %s\n' % msg).encode())


# ---------------------------------------------------------------------------------------------------------- hashing
_hash_cache = {}
RACY_NS = 2 * 10**9


def file_hash(path):
    """SHA-256 of a file's bytes, remembered by (device, inode, size, mtime, ctime): for this process, and across
    processes in BRAE_OF_REFS_HASHES when set. A file changed within RACY_NS of being hashed is not remembered."""
    st = os.stat(path)
    stamp = '%d %d %d %d %d' % (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    hit = _hash_cache.get(path)
    if hit and hit[0] == stamp:
        return hit[1]
    cdir = os.environ.get('BRAE_OF_REFS_HASHES')
    cfile = os.path.join(cdir, sha(path)[:40]) if cdir else None
    if cfile:
        try:
            got = open(cfile).read().split('\n')
            if got[0] == stamp and len(got) > 1 and len(got[1]) == 64:
                _hash_cache[path] = (stamp, got[1])
                return got[1]
        except OSError:
            pass
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    d = h.hexdigest()
    _hash_cache[path] = (stamp, d)
    if cfile and time.time_ns() - max(st.st_mtime_ns, st.st_ctime_ns) > RACY_NS:
        try:
            os.makedirs(cdir, exist_ok=True)
            tmp = '%s.%d' % (cfile, os.getpid())
            open(tmp, 'w').write(stamp + '\n' + d)
            os.replace(tmp, cfile)
        except OSError:
            pass
    return d


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'))


# ------------------------------------------------------------------------------------------------------ normalising
class Places:
    """Turns an absolute path into the name a record keeps for it: '@/x' inside the case (the anchor), '$ROOT/x' in the
    repository, '~/x' in the home directory, else the path itself. A path inside a temporary directory other than the
    case keeps its random name, so a run that reads one is recorded but never matches again: safe, only slower."""

    def __init__(self, anchor):
        self.anchor = os.path.realpath(anchor)
        root = os.environ.get('BRAE_OF_REFS_ROOT', '')
        self.root = os.path.realpath(root) if root else ''
        home = os.environ.get('HOME', '')
        self.home = os.path.realpath(home) if home else ''

    def name(self, path):
        p = os.path.normpath(path)
        for base, tag in ((self.anchor, '@'), (self.root, '$ROOT'), (self.home, '~')):
            if base and (p == base or p.startswith(base + '/')):
                return tag + p[len(base):]
        return p

    def path(self, name):
        for tag, base in (('@', self.anchor), ('$ROOT', self.root), ('~', self.home)):
            if name == tag or name.startswith(tag + '/'):
                return base + name[len(tag):]
        return name

    def in_anchor(self, path):
        p = os.path.normpath(path)
        return p == self.anchor or p.startswith(self.anchor + '/')

    def text(self, s):
        """a command-line word or an environment value with the places above replaced, longest first"""
        out = s
        for base, tag in sorted(((self.anchor, '@'), (self.root, '$ROOT'), (self.home, '~')),
                                key=lambda x: -len(x[0])):
            if base:
                out = out.replace(base, tag)
        return out


SESSION_NAMES = ('ompi', 'openmpi', 'pmix', 'prte', 'orte')


def is_session(path):
    """a file of an MPI job's session directory, in /tmp or TMPDIR"""
    for t in {'/tmp', os.path.realpath(tempfile.gettempdir())}:
        if path.startswith(t + '/') and path[len(t) + 1:].startswith(SESSION_NAMES):
            return True
    return False


def ignored(path):
    return path.startswith(IGNORED_PREFIXES) or path in ('/dev', '/proc', '/sys', '/tmp') or is_session(path)


def platform_tag():
    """the machine's architecture and the CPU features that select a libm or libstdc++ code path"""
    flags = set()
    try:
        for line in open('/proc/cpuinfo'):
            k = line.split(':', 1)[0].strip().lower()
            if k in ('flags', 'features'):
                flags = set(line.split(':', 1)[1].split())
                break
    except OSError:
        pass
    keep = sorted(flags & {'fma', 'avx', 'avx2', 'avx512f', 'avx512dq', 'asimd', 'fphp', 'sve', 'sve2'})
    return os.uname().machine + ':' + ','.join(keep)


# ------------------------------------------------------------------------------------------------------ the program
def real_program(name, shims):
    """the program `name` resolves to on PATH with the shim directory left out"""
    for d in os.environ.get('PATH', '').split(':'):
        if not d or os.path.realpath(d) == shims:
            continue
        p = os.path.join(d, name)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def foam_dirs():
    return [os.path.realpath(d) for d in (os.environ.get(v) for v in
            ('FOAM_APPBIN', 'FOAM_USER_APPBIN', 'FOAM_SITE_APPBIN')) if d and os.path.isdir(d)]


def is_foam_program(word, shims):
    if '/' in word:
        p = os.path.realpath(word)
    else:
        p = real_program(word, shims)
        p = os.path.realpath(p) if p else None
    return bool(p) and any(p.startswith(d + '/') for d in foam_dirs())


def anchor_of(argv, cwd):
    """the case directory a command works in: its -case argument, else the working directory"""
    for i, w in enumerate(argv[:-1]):
        if w == '-case':
            return os.path.normpath(os.path.join(cwd, argv[i + 1]))
    return cwd


def mpirun_program(argv, shims):
    """index of the OpenFOAM program an mpirun command line launches, or None (brae, or anything else)"""
    for i, w in enumerate(argv[1:], 1):
        if w.startswith('-'):
            continue
        if is_foam_program(w, shims):
            return i
        return None
    return None


# ------------------------------------------------------------------------------------------------------ the anchor
def snapshot(anchor, skip):
    """every file under the case directory: {relative path: (sha256, mode)}, every directory, and each directory's
    listing as a replay will see it (stdout's file included: the shell made it before the program started)"""
    files, dirs, lists = {}, set(), {}
    for top, ds, fs in os.walk(anchor):
        rel = os.path.relpath(top, anchor)
        rel = '' if rel == '.' else rel
        dirs.add(rel)
        lists[rel] = sha('\n'.join(sorted(ds + fs)))
        for f in fs:
            p = os.path.join(top, f)
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if (st.st_dev, st.st_ino) in skip:
                continue
            r = os.path.normpath(os.path.join(rel, f))
            if os.path.islink(p):
                files[r] = ('link:' + os.readlink(p), 0)
            elif os.path.isfile(p):
                files[r] = (file_hash(p), st.st_mode & 0o7777)
    return files, dirs, lists


def listing(path):
    try:
        return sha('\n'.join(sorted(os.listdir(path))))
    except OSError:
        return 'absent'


# ------------------------------------------------------------------------------------------------------ the trace
_ARG = re.compile(r'"((?:[^"\\]|\\.)*)"|(AT_FDCWD|-?\d+)<((?:[^>\\]|\\.)*)>')


def unescape(s):
    return s.encode('latin-1', 'backslashreplace').decode('unicode_escape').encode('latin-1').decode('utf-8', 'replace')


def parse_trace(path):
    """the accesses in an strace -f -y log: reads, missing names, listed dirs, writes, executed programs"""
    reads, missing, listed, writes, execs = set(), set(), set(), set(), set()
    cwd = {}
    pending = {}
    line_re = re.compile(r'^(\d+)\s+(.*)$')
    for raw in open(path, errors='replace'):
        m = line_re.match(raw.rstrip('\n'))
        if not m:
            continue
        pid, rest = m.group(1), m.group(2)
        if rest.endswith('<unfinished ...>'):
            pending[pid] = rest[:-len('<unfinished ...>')]
            continue
        if rest.startswith('<... '):
            k = rest.find('resumed>')
            rest = pending.pop(pid, '') + rest[k + len('resumed>'):]
        mm = re.match(r'^(\w+)\((.*)\)\s+=\s+(\S+)(.*)$', rest)
        if not mm:
            continue
        call, args, ret, tail = mm.groups()
        toks = [(None, unescape(c)) if b else (unescape(a), None) for a, b, c in _ARG.findall(args)]
        ok = not ret.startswith('-1') and ret != '?'
        enoent = 'ENOENT' in tail or 'ENOTDIR' in tail

        def resolve(i):
            """the absolute path of the i-th quoted argument, resolved against the dirfd token before it"""
            q = [t for t in toks]
            n = -1
            base = cwd.get(pid)
            for s, d in q:
                if d is not None:
                    base = d
                    continue
                n += 1
                if n == i:
                    return os.path.normpath(s if s.startswith('/') else os.path.join(base or '/', s))
            return None

        fdpath = None
        r = re.match(r'^-?\d+<((?:[^>\\]|\\.)*)>', ret)
        if r:
            fdpath = unescape(r.group(1))
        if call in ('clone', 'clone3', 'fork', 'vfork') and ok and ret.isdigit():
            cwd[ret] = cwd.get(pid)
        elif call == 'chdir' and ok:
            cwd[pid] = resolve(0)
        elif call == 'fchdir' and ok and toks and toks[0][1]:
            cwd[pid] = toks[0][1]
        elif call == 'execve' and ok:
            p = resolve(0)
            if p:
                execs.add(p)
        elif call in ('openat', 'open', 'creat', 'openat2'):
            p = fdpath or resolve(0)
            if not p:
                continue
            flags = args
            if not ok:
                if enoent:
                    missing.add(p)
                continue
            if call == 'creat' or re.search(r'O_WRONLY|O_RDWR|O_CREAT|O_TRUNC', flags):
                writes.add(p)
                if 'O_RDWR' in flags:
                    reads.add(p)
            else:
                reads.add(p)
        elif call in ('newfstatat', 'fstatat64', 'statx', 'stat', 'lstat', 'stat64', 'lstat64', 'access',
                      'faccessat', 'faccessat2', 'readlink', 'readlinkat'):
            p = resolve(0)
            if p is None:
                continue
            if not ok and enoent:
                missing.add(p)
        elif call == 'getdents64' or call == 'getdents':
            if toks and toks[0][1]:
                listed.add(os.path.normpath(toks[0][1]))
        elif call in ('mkdir', 'mkdirat', 'unlink', 'unlinkat', 'rmdir', 'truncate', 'symlink', 'symlinkat',
                      'utimensat', 'chmod', 'fchmodat'):
            p = resolve(0) if call not in ('symlink', 'symlinkat') else resolve(1)
            if p and ok:
                writes.add(p)
        elif call in ('rename', 'renameat', 'renameat2', 'link', 'linkat'):
            for i in (0, 1):
                p = resolve(i)
                if p and ok:
                    writes.add(p)
    return reads, missing, listed, writes, execs


# ------------------------------------------------------------------------------------------------------ the store
class Store:
    def __init__(self, root):
        self.root = root
        self.v = os.path.join(root, FORMAT)
        man = os.environ.get('BRAE_OF_REFS_MANIFEST')
        self.manifest = None
        if man:
            self.manifest = set()
            for line in open(man):
                line = line.strip()
                if line:
                    self.manifest.add(line.split()[0])

    def blob_path(self, h):
        return os.path.join(self.root, 'blobs', h[:2], h + '.z')

    def put_blob(self, data):
        h = sha(data)
        p = self.blob_path(h)
        if not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            tmp = '%s.%d.tmp' % (p, os.getpid())
            with open(tmp, 'wb') as f:
                f.write(zlib.compress(data, 6))
            os.replace(tmp, p)
        return h

    def get_blob(self, h):
        with open(self.blob_path(h), 'rb') as f:
            data = zlib.decompress(f.read())
        if sha(data) != h:
            raise Corrupt('blob %s does not hash to its name' % h)
        return data

    def prekey_dir(self, prekey):
        return os.path.join(self.v, prekey[:2], prekey)

    def pathsets(self, prekey):
        d = self.prekey_dir(prekey)
        try:
            names = sorted(os.listdir(d))
        except OSError:
            return []
        out = []
        for n in names:
            p = os.path.join(d, n, 'pathset.json')
            if os.path.exists(p):
                out.append((n, json.load(open(p))))
        return out

    def entry(self, prekey, psid, digest):
        p = os.path.join(self.prekey_dir(prekey), psid, digest, 'entry.json')
        if not os.path.exists(p):
            return None, None
        raw = open(p, 'rb').read()
        eid = sha(raw)
        if self.manifest is not None and eid not in self.manifest:
            raise Corrupt('record %s/%s/%s (%s) is not in the trusted manifest' % (prekey[:12], psid[:12],
                                                                                    digest[:12], eid[:12]))
        return json.loads(raw), eid

    def publish(self, prekey, psid, pathset, digest, entry):
        d = self.prekey_dir(prekey)
        ps_dir = os.path.join(d, psid)
        os.makedirs(ps_dir, exist_ok=True)
        ps_file = os.path.join(ps_dir, 'pathset.json')
        if not os.path.exists(ps_file):
            tmp = '%s.%d.tmp' % (ps_file, os.getpid())
            open(tmp, 'w').write(canon(pathset))
            os.replace(tmp, ps_file)
        final = os.path.join(ps_dir, digest)
        tmpdir = tempfile.mkdtemp(prefix='.new-', dir=ps_dir)
        raw = canon(entry).encode()
        open(os.path.join(tmpdir, 'entry.json'), 'wb').write(raw)
        try:
            os.rename(tmpdir, final)
        except OSError:
            shutil.rmtree(tmpdir, ignore_errors=True)   # recorded meanwhile by another run with the same inputs
            return None
        return sha(raw)


class Corrupt(Exception):
    pass


# ------------------------------------------------------------------------------------------------------ keys
def env_key(places, extra_names=()):
    out = {}
    for k, v in os.environ.items():
        if k.startswith(ENV_PREFIXES) or k in ENV_NAMES or k in extra_names:
            if k.startswith('OMPI_COMM_WORLD') or k.startswith('OMPI_MCA_ess') or k.startswith('PMIX_RANK'):
                continue
            if k == 'LD_PRELOAD':
                v = ' '.join(('sha256:' + file_hash(p)) if os.path.isfile(p) else p for p in v.split())
            out[k] = places.text(v)
    return out


def stdin_kind():
    try:
        st = os.fstat(0)
    except OSError:
        return 'closed'
    import stat as S
    if S.S_ISCHR(st.st_mode):
        if os.path.realpath('/proc/self/fd/0') == '/dev/null':
            return 'null'
        return 'tty' if os.isatty(0) else None
    if S.S_ISREG(st.st_mode):
        return 'file:' + file_hash('/proc/self/fd/0')
    return None


def output_targets():
    """(device, inode) of what stdout and stderr write to, and whether they are the same file"""
    out = []
    for fd in (1, 2):
        try:
            st = os.fstat(fd)
            out.append((st.st_dev, st.st_ino))
        except OSError:
            out.append(None)
    return out, out[0] is not None and out[0] == out[1]


def dict_vars(places, files):
    """every $NAME or ${NAME} the case's text files read by the run name (OpenFOAM expands them from the
    environment)"""
    names = set()
    for name in files:
        if not name.startswith('@'):
            continue
        p = places.path(name)
        try:
            if os.path.getsize(p) > 4 << 20:
                continue
            text = open(p, 'rb').read().decode('latin-1')
        except OSError:
            continue
        names.update(re.findall(r'\$\{?([A-Za-z_][A-Za-z0-9_]*)', text))
    return sorted(n for n in names if n in os.environ)


def pathset_digest(places, pathset, env_extra):
    """the digest of the current state of a pathset's inputs, or None when one of its files is gone"""
    h = hashlib.sha256()
    for name in pathset['files']:
        p = places.path(name)
        try:
            h.update(('%s=%s\n' % (name, file_hash(p))).encode())
        except OSError:
            return None
    for name in pathset['missing']:
        if os.path.lexists(places.path(name)):
            return None
        h.update(('!%s\n' % name).encode())
    for name in pathset['listed']:
        h.update(('%s/=%s\n' % (name, listing(places.path(name)))).encode())
    for k in pathset['env']:
        h.update(('$%s=%s\n' % (k, places.text(os.environ.get(k, '\0unset')))).encode())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------ running
class Child:
    """the real command, with stdout and stderr through pipes the shim forwards and records, in order"""

    def __init__(self, cmd, same_stream, env):
        self.same = same_stream
        r1, w1 = os.pipe()
        if same_stream:
            r2, w2 = r1, w1
        else:
            r2, w2 = os.pipe()
        self.p = subprocess.Popen(cmd, stdout=w1, stderr=w2, env=env, start_new_session=True, close_fds=True,
                                  pass_fds=())
        os.close(w1)
        if not same_stream:
            os.close(w2)
        self.fds = {r1: 1} if same_stream else {r1: 1, r2: 2}
        self.chunks = []
        self.size = 0

    def pump(self):
        sel = selectors.DefaultSelector()
        for fd in self.fds:
            sel.register(fd, selectors.EVENT_READ)
        open_fds = set(self.fds)
        while open_fds:
            for key, _ in sel.select():
                data = os.read(key.fd, 1 << 16)
                if not data:
                    sel.unregister(key.fd)
                    os.close(key.fd)
                    open_fds.discard(key.fd)
                    continue
                to = self.fds[key.fd]
                _write_all(to, data)
                if self.chunks and self.chunks[-1][0] == to:
                    self.chunks[-1][1].append(data)
                else:
                    self.chunks.append((to, [data]))
                self.size += len(data)
        return self.p.wait()

    def kill(self, sig):
        try:
            os.killpg(self.p.pid, sig)
        except OSError:
            pass


def _write_all(fd, data):
    view = memoryview(data)
    while view:
        try:
            n = os.write(fd, view)
        except OSError as e:
            if e.errno == errno.EPIPE:
                return
            raise
        view = view[n:]


def run_traced(cmd, same, places, skip):
    """run cmd under strace: (exit status, signal, record parts) or (status, signal, None) when not recordable"""
    tdir = tempfile.mkdtemp(prefix='ofrefs-trace-')
    trace = os.path.join(tdir, 'trace')
    before_files, before_dirs, before_lists = snapshot(places.anchor, skip)
    strace = shutil.which('strace') or '/usr/bin/strace'
    full = [strace, '-f', '-qq', '-y', '-s', '4096', '-e', 'trace=%file,%process,getdents64,fchdir', '-o', trace,
            '--'] + cmd
    env = dict(os.environ)
    env['PATH'] = ':'.join(d for d in env.get('PATH', '').split(':') if os.path.realpath(d) != SHIMS)
    t0 = time.time()
    child = Child(full, same, env)
    holder['child'] = child
    rc = child.pump()
    secs = time.time() - t0
    holder['child'] = None
    sig = -rc if rc < 0 else 0
    if sig or holder['signalled']:
        shutil.rmtree(tdir, ignore_errors=True)
        return rc, sig or holder['signalled'], None, secs, child
    reads, missing, listed, writes, execs = parse_trace(trace)
    shutil.rmtree(tdir, ignore_errors=True)
    # writes outside the case make the run unrecordable (its effect could not be replayed)
    outside = sorted(w for w in writes if not places.in_anchor(w) and not w.startswith(EPHEMERAL_WRITES)
                     and not is_session(w) and not w.startswith(tempfile.gettempdir() + '/ofrefs-trace-'))
    if outside:
        return rc, 0, {'unrecordable': 'writes outside the case: ' + ', '.join(outside[:3])}, secs, child
    after_files, after_dirs, _ = snapshot(places.anchor, skip)
    files = {}
    for p in sorted(reads | execs):
        if ignored(p) or not os.path.exists(p) or os.path.isdir(p):
            continue
        name = places.name(p)
        if places.in_anchor(p):
            rel = os.path.relpath(p, places.anchor)
            if rel not in before_files:
                continue   # created by the run itself
            files[name] = before_files[rel][0]
        else:
            files[name] = file_hash(p)
    miss = sorted({places.name(p) for p in missing if not ignored(p)
                   and (places.in_anchor(p) or places.name(p)[:1] in ('$', '~') or p.startswith('/usr/lib/openfoam'))
                   and not (places.in_anchor(p) and os.path.relpath(p, places.anchor) in set(after_files) | after_dirs)
                   and not is_session(p)})
    lists = {}
    for d in sorted(listed):
        if ignored(d) or d.startswith(tempfile.gettempdir() + '/') and not places.in_anchor(d):
            continue
        if places.in_anchor(d):
            rel = os.path.relpath(d, places.anchor)
            rel = '' if rel == '.' else rel
            if rel not in before_lists:
                continue   # a directory the run made
            lists[places.name(d)] = before_lists[rel]
        else:
            lists[places.name(d)] = listing(d)
    changed = {r: v for r, v in after_files.items() if before_files.get(r) != v}
    removed = sorted(r for r in before_files if r not in after_files)
    new_dirs = sorted(d for d in after_dirs - before_dirs)
    gone_dirs = sorted(d for d in before_dirs - after_dirs)
    return rc, 0, {'files': files, 'missing': miss, 'listed': lists, 'changed': changed, 'removed': removed,
                   'new_dirs': new_dirs, 'gone_dirs': gone_dirs}, secs, child


holder = {'child': None, 'signalled': 0}
SHIMS = ''


def on_signal(sig, frame):
    holder['signalled'] = sig
    c = holder['child']
    if c:
        c.kill(sig)


def replay(store, places, entry, skip):
    """put a record's effect in place and write its output: its exit status"""
    for d in entry['gone_dirs']:
        shutil.rmtree(os.path.join(places.anchor, d), ignore_errors=True)
    for r in entry['removed']:
        try:
            os.unlink(os.path.join(places.anchor, r))
        except OSError:
            pass
    for d in entry['new_dirs']:
        os.makedirs(os.path.join(places.anchor, d), exist_ok=True)
    for r, (h, mode) in sorted(entry['changed'].items()):
        p = os.path.join(places.anchor, r)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if h.startswith('link:'):
            if os.path.lexists(p):
                os.unlink(p)
            os.symlink(h[5:], p)
            continue
        data = store.get_blob(h)
        tmp = p + '.ofrefs-tmp'
        with open(tmp, 'wb') as f:
            f.write(data)
        os.chmod(tmp, mode or 0o644)
        os.replace(tmp, p)
    for fd, h in entry['output']:
        _write_all(fd, store.get_blob(h))
    return entry['status']


def main_shim(argv):
    global SHIMS
    name = os.path.basename(argv[0])
    SHIMS = os.path.realpath(os.environ.get('BRAE_OF_REFS_SHIMS', os.path.dirname(os.path.abspath(argv[0]))))
    mode = os.environ.get('BRAE_OF_REFS', 'off')
    real = real_program(name, SHIMS)
    if real is None:
        say('%s: not found on PATH outside the shims' % name)
        return 127
    cmd = [name] + argv[1:]

    def passthrough(why=None):
        if why:
            log_event(result='fresh', why=why, app=name)
        env = dict(os.environ)
        env['PATH'] = ':'.join(d for d in env.get('PATH', '').split(':') if os.path.realpath(d) != SHIMS)
        os.execve(real, cmd, env)

    # an MPI rank, or mode off: the program itself, untouched
    if mode == 'off' or 'OMPI_COMM_WORLD_SIZE' in os.environ or 'PMIX_RANK' in os.environ:
        passthrough()
    if mode not in MODES:
        say('BRAE_OF_REFS=%s is not one of %s' % (mode, ', '.join(MODES)))
        return 2
    if name in ('mpirun', 'mpiexec'):
        k = mpirun_program(cmd, SHIMS)
        if k is None:
            passthrough()      # brae, or anything that is not an OpenFOAM program
        prog_args = cmd[k:]
    else:
        prog_args = cmd
    cwd = os.getcwd()
    anchor = anchor_of(prog_args, cwd)
    if not os.path.isdir(anchor) or '-wdir' in cmd or '--wdir' in cmd:
        passthrough('no case directory')
    places = Places(anchor)
    sk = stdin_kind()
    if sk is None:
        passthrough('stdin is a pipe')
    targets, same = output_targets()
    skip = {t for t in targets if t}
    root = os.environ.get('BRAE_OF_REFS_STORE')
    if not root:
        say('BRAE_OF_REFS=%s needs BRAE_OF_REFS_STORE' % mode)
        return 2
    store = Store(root)
    prekey = sha(canon({'format': FORMAT, 'platform': platform_tag(), 'argv': [places.text(w) for w in cmd],
                        'cwd': os.path.relpath(cwd, anchor), 'env': env_key(places), 'stdin': sk,
                        'same_stream': same}))
    t0 = time.time()
    found = None
    if mode != 'verify':
        try:
            for psid, ps in store.pathsets(prekey):
                d = pathset_digest(places, ps, ())
                if d is None:
                    continue
                entry, eid = store.entry(prekey, psid, d)
                if entry is not None:
                    found = (entry, eid)
                    break
            if found:
                entry, eid = found
                rc = replay(store, places, entry, skip)
                log_event(result='hit', app=name, entry=eid, secs=round(time.time() - t0, 3),
                          saved=entry.get('secs'))
                return rc
        except Corrupt as e:
            say('CORRUPT reference for %s: %s' % (name, e))
            log_event(result='corrupt', app=name, why=str(e))
            return EXIT_CORRUPT
        except (OSError, zlib.error, ValueError, KeyError) as e:
            say('CORRUPT reference for %s: %s' % (name, e))
            log_event(result='corrupt', app=name, why=repr(e))
            return EXIT_CORRUPT
    if mode == 'strict':
        say('no reference for `%s` in %s (strict: OpenFOAM does not run)' % (' '.join(cmd), places.name(cwd)))
        log_event(result='strict_miss', app=name, prekey=prekey)
        return EXIT_STRICT_MISS
    if mode == 'replay':
        passthrough('no reference')
    # generate or verify: run it under strace
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT):
        signal.signal(s, on_signal)
    rc, sig, rec, secs, child = run_traced(cmd, same, places, skip)
    if sig:
        log_event(result='killed', app=name, signal=sig)
        return 128 + sig
    if rec is None or 'unrecordable' in rec:
        log_event(result='unrecordable', app=name, why=(rec or {}).get('unrecordable', 'no trace'),
                  secs=round(secs, 3))
        return rc
    env_extra = dict_vars(places, rec['files'])
    pathset = {'files': sorted(rec['files']), 'missing': rec['missing'], 'listed': sorted(rec['listed']),
               'env': env_extra}
    psid = sha(canon(pathset))
    h = hashlib.sha256()
    for name_ in pathset['files']:
        h.update(('%s=%s\n' % (name_, rec['files'][name_])).encode())
    for name_ in pathset['missing']:
        h.update(('!%s\n' % name_).encode())
    for name_ in pathset['listed']:
        h.update(('%s/=%s\n' % (name_, rec['listed'][name_])).encode())
    for k in env_extra:
        h.update(('$%s=%s\n' % (k, places.text(os.environ.get(k, '\0unset')))).encode())
    digest = h.hexdigest()
    changed = {}
    total = child.size
    for r, (hh, mode_) in rec['changed'].items():
        if hh.startswith('link:'):
            changed[r] = (hh, 0)
            continue
        p = os.path.join(places.anchor, r)
        total += os.path.getsize(p)
        changed[r] = (hh, mode_)
    if total > MAX_ENTRY_BYTES:
        log_event(result='unrecordable', app=name, why='%d bytes of output' % total)
        return rc
    rate = float(os.environ.get('BRAE_OF_REFS_RATE') or KEEP_RATE)
    if mode == 'generate' and total > KEEP_BYTES and total > secs * rate:
        log_event(result='not_kept', app=name, secs=round(secs, 3), bytes=total)
        return rc
    output = [(fd, sha(b''.join(parts))) for fd, parts in child.chunks]
    if mode == 'verify':
        entry, eid = store.entry(prekey, psid, digest) if os.path.isdir(store.prekey_dir(prekey)) else (None, None)
        if entry is None:
            log_event(result='verify_none', app=name, secs=round(secs, 3))
        else:
            diff = sorted(r for r in set(entry['changed']) | set(changed)
                          if (entry['changed'].get(r) or [None])[0] != (changed.get(r) or [None])[0])
            same_rc = entry['status'] == rc
            log_event(result='verify_same' if not diff and same_rc else 'verify_diff', app=name, entry=eid,
                      differ=diff[:20], status=[entry['status'], rc], secs=round(secs, 3))
        return rc
    for r, (hh, _) in changed.items():
        if not hh.startswith('link:'):
            data = open(os.path.join(places.anchor, r), 'rb').read()
            if sha(data) != hh:
                log_event(result='unrecordable', app=name, why='%s changed while being recorded' % r)
                return rc
            store.put_blob(data)
    for (fd, parts), (_, hh) in zip(child.chunks, output):
        store.put_blob(b''.join(parts))
    entry = {'format': FORMAT, 'app': name, 'argv': [places.text(w) for w in cmd], 'status': rc,
             'secs': round(secs, 3), 'changed': changed, 'removed': rec['removed'], 'new_dirs': rec['new_dirs'],
             'gone_dirs': rec['gone_dirs'], 'output': output, 'inputs': len(pathset['files']),
             'recorded': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    eid = store.publish(prekey, psid, pathset, digest, entry)
    log_event(result='recorded' if eid else 'recorded_twice', app=name, entry=eid, secs=round(secs, 3),
              bytes=total)
    return rc


# ------------------------------------------------------------------------------------------------------ commands
def cmd_shims(d):
    """one link per program in OpenFOAM's application directories, and mpirun/mpiexec, all to this file"""
    os.makedirs(d, exist_ok=True)
    me = os.path.abspath(__file__)
    names = set()
    for bdir in foam_dirs():
        for n in os.listdir(bdir):
            if os.access(os.path.join(bdir, n), os.X_OK):
                names.add(n)
    names |= {'mpirun', 'mpiexec'}
    for n in sorted(names):
        p = os.path.join(d, n)
        if os.path.lexists(p):
            os.unlink(p)
        os.symlink(me, p)
    print('%d shims in %s' % (len(names), d))
    return 0


def cmd_stats(path):
    from collections import Counter, defaultdict
    c = Counter()
    saved = 0.0
    spent = defaultdict(float)
    for line in open(path):
        e = json.loads(line)
        c[e['result']] += 1
        if e['result'] == 'hit':
            saved += e.get('saved') or 0
        spent[e['result']] += e.get('secs') or 0
    for k, v in sorted(c.items()):
        print('%-16s %6d  %9.1f s' % (k, v, spent[k]))
    hits, misses = c['hit'], c['recorded'] + c['fresh'] + c['strict_miss'] + c['recorded_twice']
    print('hit rate %.1f%% (%d of %d); OpenFOAM time replayed %.0f s' % (
        100.0 * hits / max(1, hits + misses), hits, hits + misses, saved))
    return 0


def iter_entries(root):
    v = os.path.join(root, FORMAT)
    for top, ds, fs in os.walk(v):
        if 'entry.json' in fs:
            yield os.path.join(top, 'entry.json')


def cmd_manifest(root):
    for p in sorted(iter_entries(root)):
        print('%s %s' % (sha(open(p, 'rb').read()), os.path.relpath(p, root)))
    return 0


def cmd_check(root):
    store = Store(root)
    bad = 0
    n = 0
    for p in sorted(iter_entries(root)):
        n += 1
        raw = open(p, 'rb').read()
        if store.manifest is not None and sha(raw) not in store.manifest:
            print('NOT IN MANIFEST %s' % os.path.relpath(p, root))
            bad += 1
            continue
        e = json.loads(raw)
        for h in [v[0] for v in e['changed'].values() if not v[0].startswith('link:')] + [h for _, h in e['output']]:
            try:
                store.get_blob(h)
            except (OSError, zlib.error, Corrupt) as ex:
                print('BAD BLOB %s in %s: %s' % (h[:12], os.path.relpath(p, root), ex))
                bad += 1
    print('%d records, %d problems' % (n, bad))
    return 1 if bad else 0


def main(argv):
    if os.path.basename(argv[0]) not in ('ofrefs.py', 'ofrefs'):
        return main_shim(argv)
    if len(argv) >= 3 and argv[1] == 'shims':
        return cmd_shims(argv[2])
    if len(argv) >= 3 and argv[1] == 'stats':
        return cmd_stats(argv[2])
    if len(argv) >= 3 and argv[1] == 'manifest':
        return cmd_manifest(argv[2])
    if len(argv) >= 3 and argv[1] == 'check':
        return cmd_check(argv[2])
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
