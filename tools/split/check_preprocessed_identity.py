#!/usr/bin/env python3
"""check_preprocessed_identity.py: prove a mechanical header split changed no translation unit.

A split that only moves text into included files leaves what the compiler sees, the preprocessed translation unit,
unchanged. This checks that for EVERY compile command of a build (compile_commands.json): it preprocesses each one with
the build's exact flags, before and after, and compares the outputs. A .cu file is compiled twice by nvcc, the host pass
and one device pass per architecture; both preprocessing steps are taken from nvcc's own trajectory (`nvcc --dryrun`,
the `gcc ... -E` commands it would run) and compared. A C++ file is preprocessed by its own command with -E for -c.

WHAT IS COMPARED. The preprocessed text without its line tracking: GCC keeps the output's line in step with the source's
either by a line marker (`# 123 "file" 2`) or, for a gap of fewer than eight lines, by that many empty lines
(c-ppoutput.cc, maybe_print_line), and an #include, a `#pragma once` or a moved comment changes both. So line markers
and lines holding only white space are dropped, and every other line must be byte-identical and in the same order. What
is dropped holds no token, with one exception this cannot see: a line of white space inside a multi-line raw string
literal. The split moves no such literal (split_fv_patch_field.py proves, separately, that its files reassemble to the
original byte for byte).

ONE DEFINE IS NEUTRALISED. The brae target is compiled with -DBRAE_GIT_COMMIT="<HEAD>" (src/applications/solvers/
CMakeLists.txt), which a new commit changes whatever it touches; its value is replaced by a fixed string in both
snapshots (--fixed-define, repeatable) so that the comparison is of the source, not of the commit's name.

usage:
  check_preprocessed_identity.py snapshot --build BUILD --out DIR [-j N] [--fixed-define NAME=VALUE ...] [--only RE]
      preprocess every compile command of BUILD/compile_commands.json; DIR gets one gzipped normalised output per pass
      and manifest.json (the source tree's commit and status, the include of fv_patch_field.cuh and of family files)
  check_preprocessed_identity.py compare BEFORE AFTER
      compare two snapshots, pass by pass; exit 1 on any difference, missing pass or failed preprocessing, or if the
      AFTER snapshot shows no translation unit reading a family file (the split was not in the tree it read)
Python standard library only.
"""
import argparse
import concurrent.futures
import difflib
import gzip
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time

LINE_MARKER = re.compile(rb'^# \d+ "')
BLANK = re.compile(rb'^[ \t\r\f\v]*$')
HEADER = 'src/finiteVolume/fields/fv_patch_field.cuh'
FAMILY_DIR = 'patchFieldFamilies'


def normalise(raw):
    """(normalised bytes, the set of files its line markers name)."""
    out = []
    files = set()
    for ln in raw.split(b'\n'):
        if LINE_MARKER.match(ln):
            m = re.match(rb'^# \d+ "((?:[^"\\]|\\.)*)"', ln)
            if m:
                files.add(m.group(1).decode('utf-8', 'surrogateescape'))
            continue
        if BLANK.match(ln):
            continue
        out.append(ln)
    return b'\n'.join(out) + b'\n', files


def fix_defines(args, fixed):
    """args with each -DNAME=... of a fixed NAME given the fixed value (both `-DNAME=v` and `-D NAME=v` forms)."""
    out = []
    i = 0
    while i < len(args):
        a = args[i]
        for name, value in fixed.items():
            if a.startswith('-D%s=' % name):
                a = '-D%s=%s' % (name, value)
            elif a == '-D' and i + 1 < len(args) and args[i + 1].startswith('%s=' % name):
                out.append(a)
                i += 1
                a = '%s=%s' % (name, value)
        out.append(a)
        i += 1
    return out


def replace_output(args, path):
    if '-o' not in args:
        raise RuntimeError('no -o in %s' % ' '.join(args[:3]))
    k = len(args) - 1 - args[::-1].index('-o')
    return args[:k + 1] + [path] + args[k + 2:]


def passes_of(entry, fixed, tmp):
    """[(pass name, argv, env)] of the preprocessing steps the entry's compile runs."""
    args = fix_defines(argv_of(entry), fixed)
    if os.path.basename(args[0]) == 'nvcc':
        dry = [args[0], '--dryrun'] + replace_output(args[1:], os.path.join(tmp, 'dryrun.o'))
        r = subprocess.run(dry, cwd=entry['directory'], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError('nvcc --dryrun failed: %s' % r.stderr[-2000:])
        env = dict(os.environ)
        steps = []
        for ln in r.stderr.splitlines():
            if not ln.startswith('#$ '):
                continue
            cmd = ln[3:].strip()
            m = re.match(r'^(PATH|LD_LIBRARY_PATH)=(.*)$', cmd)
            if m:
                env[m.group(1)] = m.group(2)
                continue
            argv = shlex.split(cmd)
            if not argv or os.path.basename(argv[0]) not in ('gcc', 'g++', 'c++', 'cc') or '-E' not in argv:
                continue
            if any('$' in a for a in argv):
                raise RuntimeError('unexpanded variable in nvcc step: %s' % cmd[:200])
            arch = [a.split('=', 1)[1] for a in argv if a.startswith('-D__CUDA_ARCH__=')]
            steps.append(('device-%s' % arch[0] if arch else 'host', argv, dict(env)))
        names = [s[0] for s in steps]
        if 'host' not in names or len(steps) < 2 or len(set(names)) != len(names):
            raise RuntimeError('unexpected nvcc preprocessing steps: %s' % names)
        return steps
    argv = [a for a in args if a != '-c'] + ['-E']
    return [('host', argv, dict(os.environ))]


def key_of(entry):
    args = argv_of(entry)
    out = args[len(args) - 1 - args[::-1].index('-o') + 1] if '-o' in args else entry['file']
    return os.path.normpath(os.path.join(entry['directory'], out))


def snapshot_one(entry, fixed, outdir, header, family_dir):
    key = key_of(entry)
    name = hashlib.sha256(key.encode()).hexdigest()[:20]
    rec = {'key': key, 'file': entry['file'], 'passes': {}}
    with tempfile.TemporaryDirectory(prefix='ppid-') as tmp:
        try:
            steps = passes_of(entry, fixed, tmp)
        except Exception as e:      # recorded, and fails the comparison
            rec['error'] = str(e)
            return rec
        for pname, argv, env in steps:
            raw_path = os.path.join(tmp, 'out.ii')
            argv = replace_output(argv, raw_path)
            r = subprocess.run(argv, cwd=entry['directory'], env=env, capture_output=True)
            if r.returncode != 0:
                rec['passes'][pname] = {'error': r.stderr.decode('utf-8', 'replace')[-2000:]}
                continue
            with open(raw_path, 'rb') as f:
                raw = f.read()
            norm, files = normalise(raw)
            gz = '%s.%s.ii.gz' % (name, pname)
            with gzip.open(os.path.join(outdir, gz), 'wb', compresslevel=1) as f:
                f.write(norm)
            rec['passes'][pname] = {
                'sha256': hashlib.sha256(norm).hexdigest(),
                'lines': norm.count(b'\n'),
                'raw_sha256': hashlib.sha256(raw).hexdigest(),
                'reads_header': any(p.endswith('/' + header) for p in files),
                'family_files': sorted({p for p in files if ('/%s/' % family_dir) in p}),
                'gz': gz,
            }
    return rec


def argv_of(entry):
    return entry['arguments'] if 'arguments' in entry else shlex.split(entry['command'])


def tool_version(path):
    """the line of `path --version` that names the release (nvcc's last line, gcc's first)"""
    out = subprocess.run([path, '--version'], capture_output=True, text=True).stdout.strip().split('\n')
    return out[-1] if os.path.basename(path) == 'nvcc' else out[0]


def git(root, *args):
    r = subprocess.run(['git', '-C', root] + list(args), capture_output=True, text=True)
    return r.stdout.strip()


def snapshot(a):
    build = os.path.abspath(a.build)
    cc = json.load(open(os.path.join(build, 'compile_commands.json')))
    if a.only:
        cc = [e for e in cc if re.search(a.only, e['file'])]      # a trial on a few files; a proof takes them all
    fixed = dict(d.split('=', 1) for d in a.fixed_define)
    os.makedirs(a.out, exist_ok=False)
    src_root = os.path.abspath(a.source) if a.source else None
    if src_root is None:
        cache = open(os.path.join(build, 'CMakeCache.txt')).read()
        m = re.search(r'^CMAKE_HOME_DIRECTORY:INTERNAL=(.*)$', cache, re.M)
        src_root = m.group(1) if m else ''
    t0 = time.time()
    recs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(snapshot_one, e, fixed, a.out, HEADER, FAMILY_DIR) for e in cc]
        for n, f in enumerate(concurrent.futures.as_completed(futs), 1):
            recs.append(f.result())
            if n % 50 == 0 or n == len(futs):
                print('  %d/%d compile commands preprocessed (%.0f s)' % (n, len(futs), time.time() - t0), flush=True)
    recs.sort(key=lambda r: r['key'])
    hdr = os.path.join(src_root, HEADER)
    meta = {
        'build': build,
        'source': src_root,
        'commit': git(src_root, 'rev-parse', 'HEAD'),
        'status': git(src_root, 'status', '--porcelain', '--untracked-files=all'),
        'header_sha256': hashlib.sha256(open(hdr, 'rb').read()).hexdigest() if os.path.exists(hdr) else None,
        'fixed_defines': fixed,
        'compilers': {c: tool_version(c) for c in sorted({argv_of(e)[0] for e in cc})},
        'compile_commands': len(cc),
        'only': a.only,
        'seconds': round(time.time() - t0, 1),
        'entries': recs,
    }
    with open(os.path.join(a.out, 'manifest.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    errors = sum(1 for r in recs if 'error' in r) + sum(1 for r in recs for p in r['passes'].values() if 'error' in p)
    npass = sum(len(r['passes']) for r in recs)
    reading = sum(1 for r in recs if any(p.get('reads_header') for p in r['passes'].values()))
    print('snapshot %s: %d compile commands, %d preprocessing passes, %d read %s, %d errors; source %s at %s%s (%.0f s)'
          % (a.out, len(recs), npass, reading, HEADER, errors, src_root, meta['commit'][:12],
             ' (modified)' if meta['status'] else '', meta['seconds']))
    return 1 if errors else 0


def compare(a):
    A = json.load(open(os.path.join(a.before, 'manifest.json')))
    B = json.load(open(os.path.join(a.after, 'manifest.json')))
    ea = {r['key']: r for r in A['entries']}
    eb = {r['key']: r for r in B['entries']}
    print('before: %s  commit %s%s  %s %s' % (a.before, A['commit'][:12], ' (modified)' if A['status'] else '',
                                             HEADER, (A['header_sha256'] or '-')[:16]))
    print('after:  %s  commit %s%s  %s %s' % (a.after, B['commit'][:12], ' (modified)' if B['status'] else '',
                                             HEADER, (B['header_sha256'] or '-')[:16]))
    if A.get('only') or B.get('only'):
        print('note: a snapshot is a trial on part of the build (--only %r / %r)' % (A.get('only'), B.get('only')))
    if A['fixed_defines'] != B['fixed_defines']:
        print('FAIL: the two snapshots fixed different defines: %s / %s' % (A['fixed_defines'], B['fixed_defines']))
        return 1
    problems = []
    same = diff = 0
    tu_reading = set()
    tu_family = set()
    for k in sorted(set(ea) | set(eb)):
        ra, rb = ea.get(k), eb.get(k)
        if ra is None or rb is None:
            problems.append('%s: only in the %s snapshot' % (k, 'after' if ra is None else 'before'))
            continue
        for side, r in (('before', ra), ('after', rb)):
            if 'error' in r:
                problems.append('%s: %s snapshot could not preprocess it: %s' % (k, side, r['error'][:300]))
        if 'error' in ra or 'error' in rb:
            continue
        if set(ra['passes']) != set(rb['passes']):
            problems.append('%s: passes %s before, %s after' % (k, sorted(ra['passes']), sorted(rb['passes'])))
        for pname in sorted(set(ra['passes']) & set(rb['passes'])):
            pa, pb = ra['passes'][pname], rb['passes'][pname]
            if 'error' in pa or 'error' in pb:
                problems.append('%s [%s]: preprocessing failed: %s' % (k, pname, (pa.get('error') or pb.get('error'))[:300]))
                continue
            if pa['reads_header'] or pb['reads_header']:
                tu_reading.add(k)
            if pb['family_files']:
                tu_family.add(k)
            if pa['sha256'] == pb['sha256']:
                same += 1
                continue
            diff += 1
            ta = gzip.open(os.path.join(a.before, pa['gz'])).read().decode('utf-8', 'replace').split('\n')
            tb = gzip.open(os.path.join(a.after, pb['gz'])).read().decode('utf-8', 'replace').split('\n')
            d = list(difflib.unified_diff(ta, tb, 'before', 'after', n=2, lineterm=''))
            problems.append('%s [%s]: DIFFERS (%d / %d lines)\n      %s' % (k, pname, pa['lines'], pb['lines'],
                                                                       '\n      '.join(d[:40])))
    reading_family = len(tu_reading & tu_family)
    print('compile commands: %d before, %d after; preprocessing passes compared: %d, identical: %d, different: %d'
          % (len(ea), len(eb), same + diff, same, diff))
    print('translation units reading %s (directly or not): %d; of them reading family files after: %d'
          % (HEADER, len(tu_reading), reading_family))
    if tu_reading and not tu_family:
        problems.append('no translation unit of the after snapshot reads a %s/ file: the split is not in the tree it '
                        'preprocessed' % FAMILY_DIR)
    elif tu_family and reading_family != len(tu_reading):
        problems.append('%d translation units read %s after the split without reading its family files'
                        % (len(tu_reading) - reading_family, HEADER))
    if B['status'] or A['status']:
        print('note: a snapshot was taken on a tree with local changes (status recorded in its manifest.json)')
    for p in problems:
        print('FAIL: ' + p)
    if problems:
        print('RESULT: NOT IDENTICAL (%d problems)' % len(problems))
        return 1
    print('RESULT: IDENTICAL -- every preprocessing pass of every compile command is byte-identical without line tracking')
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('snapshot')
    s.add_argument('--build', required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--source', help='the source tree (default: the build\'s CMAKE_HOME_DIRECTORY)')
    s.add_argument('-j', '--jobs', type=int, default=6)
    s.add_argument('--fixed-define', action='append', default=['BRAE_GIT_COMMIT="fixed"'])
    s.add_argument('--only', help='only the compile commands whose file matches this regular expression (a trial)')
    c = sub.add_parser('compare')
    c.add_argument('before')
    c.add_argument('after')
    a = ap.parse_args(argv)
    return snapshot(a) if a.cmd == 'snapshot' else compare(a)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
