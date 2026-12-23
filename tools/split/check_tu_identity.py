#!/usr/bin/env python3
"""Is a translation unit the same before and after a mechanical change (an in-place split, a move)?

    check_tu_identity.py --build DIR --before REV [--after REV|WORKTREE|TREE] [--source PATH] [--work DIR]
    check_tu_identity.py --build DIR --before REV --repeat [--source PATH] [--work DIR]
    check_tu_identity.py --build DIR --before REV [--after ...|--repeat] --every [--jobs N] [--work DIR]

compiles ONE source file of a configured build from two trees and compares what each stage of nvcc made. BEFORE is a
git revision; AFTER is a revision, WORKTREE (the working tree's src, as it stands) or TREE, a directory holding a src/
(a scratch copy, for the negative control). --repeat compiles BEFORE twice, which is the check of this checker: two
compiles of one tree must come out IDENTICAL under the comparisons below, or they compare noise.

The compile is the build's own command (compile_commands.json, its --options-file too), with three changes only: the
repository's src/ becomes WORK/tree/src, the object goes to WORK/tu.o, and `--keep --keep-dir WORK/keep` keeps the
intermediates (dependency-file flags are dropped). Each side is staged AT THE SAME PATH, one after the other, so
nothing that names a path can differ between them. A source outside src/ (a test's) is compiled where it is, on both
sides: what it includes from src/ comes from the staged tree.

  preprocessed  every *.ii (the host pass's and the device pass's), with line markers (`# <n> "<file>"`, `#line`) and
                blank lines removed: the token stream the compiler parsed, byte for byte. A marker is where a line
                came from, and a blank run is how the preprocessor steps over lines that hold no token (a comment, a
                header it skipped); neither is code. Reported beside it, not required: the same with blank lines kept.
  ptx, cubin    the PTX text and the cubin's bytes
  sass          cuobjdump -sass of the object
  host          objdump -d -r of the object's host code
  reported      the cudafe1 files (markers and blank lines removed, and the preprocessed line and column cudafe
                writes into a device local's name, `__cuda_local_var_<line>_<column>_`, masked: it moves with the
                text and never reaches the ptx) and the fatbin (compressed: any name changes all of it; its members
                are the ptx and the cubin above)

THE MODULE ID. nvcc names each translation unit by a module id, `_<hash>_<n>_<file>_cu_<first function>` (the
*.module_id intermediate), and builds names from it: an anonymous namespace's `_GLOBAL__N__<hash>_...`, internal
symbols' `_INTERNAL_<hash>_...`, the fatbin's registration. The hash is a digest of the input, comments included, so
a change that only moves text changes it, and every name built from it, and nothing else. AFTER's hash is replaced by
BEFORE's (same length: no offset moves) in every text and byte string compared, and how often is reported. A
difference left after that is DIFFERENT.

EVERY COMPILE COMMAND (--every). The preprocessed stage alone, for each of the build's compile commands: nvcc's own
preprocessing steps for it (the host pass's and each device pass's `gcc -E`, as `nvcc --dryrun` lists them), or a host
compiler's command with -E. A translation unit counts as including an in-place file when AFTER's line markers name a
`.H` under src/; each of those is listed, the rest are counted. The same token stream through the same command makes
the same objects (the --repeat runs above are the check of that); the objects are what the single-source form compares.

Exit 0 when every required comparison is IDENTICAL, 1 when one is DIFFERENT, 2 on a usage or setup error. A side's
results are kept under WORK/cache/<digest of its tree and command> and reused (not with --repeat).
On a machine shared with other work, run it through the build throttle: each side is one nvcc of one file.
Python standard library, git, tar, nvcc, cuobjdump and objdump.
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

DEFAULT_SOURCE = 'src/applications/solvers/simpleFoam/device_simple_foam.cu'
MARKER = re.compile(r'^\s*#\s*(line\s+)?\d+(\s.*)?$')
MODULE_ID = re.compile(r'^_([0-9a-f]{8})_\d+_\w+$')
LOCAL_VAR = re.compile(r'__cuda_local_var_\d+_\d+_')


def fail(msg):
    print('check_tu_identity: %s' % msg, file=sys.stderr)
    sys.exit(2)


def run(cmd, cwd=None):
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        sys.stderr.write(p.stderr.decode(errors='replace')[-8000:])
        fail('failed (%d): %s' % (p.returncode, ' '.join(cmd)[:600]))
    return p.stdout


def stage(repo, side, dest):
    """`src` of `side` (a revision, WORKTREE, or a directory holding src/) at `dest`/src. Returns a description."""
    if os.path.exists(dest):
        shutil.rmtree(dest)
    os.makedirs(dest)
    if side == 'WORKTREE' or os.path.isdir(os.path.join(side, 'src')):
        root = repo if side == 'WORKTREE' else os.path.abspath(side)
        shutil.copytree(os.path.join(root, 'src'), os.path.join(dest, 'src'), symlinks=True,
                        ignore=shutil.ignore_patterns('__pycache__'))
        return 'the working tree' if side == 'WORKTREE' else 'the tree in %s' % root
    sha = run(['git', '-C', repo, 'rev-parse', '--verify', side + '^{commit}']).decode().strip()
    archive = subprocess.Popen(['git', '-C', repo, 'archive', '--format=tar', sha, 'src'], stdout=subprocess.PIPE)
    subprocess.run(['tar', '-x', '-C', dest], stdin=archive.stdout, check=True)
    if archive.wait() != 0:
        fail('git archive %s failed' % sha)
    return '%s (%s)' % (side, sha[:8])


def tree_digest(root):
    h = hashlib.sha256()
    for dp, dns, fns in os.walk(root):
        dns.sort()
        for n in sorted(fns):
            p = os.path.join(dp, n)
            h.update(os.path.relpath(p, root).encode() + b'\0')
            with open(p, 'rb') as f:
                h.update(hashlib.sha256(f.read()).digest())
    return h.hexdigest()


def command(entry, repo, source, work):
    """The build's command for `source`, reading WORK/tree, writing WORK/tu.o and keeping WORK/keep."""
    src, new = os.path.join(repo, 'src'), os.path.join(work, 'tree', 'src')

    def moved(text):
        return text.replace(src + '/', new + '/').replace(src + '"', new + '"')

    args = shlex.split(entry['command'])
    out = []
    i = 0
    while i < len(args):
        a = args[i]
        if a in ('-MD', '-MMD'):
            i += 1
        elif a in ('-MF', '-MT', '-MQ'):
            i += 2
        elif a == '-o':
            out += ['-o', os.path.join(work, 'tu.o')]
            i += 2
        elif a == '--options-file':
            rsp = args[i + 1] if os.path.isabs(args[i + 1]) else os.path.join(entry['directory'], args[i + 1])
            with open(rsp) as f:
                text = f.read()
            mine = os.path.join(work, 'includes.rsp')
            with open(mine, 'w') as f:
                f.write(moved(text))
            out += ['--options-file', mine]
            i += 2
        else:
            out.append(moved(a))
            i += 1
    return out + ['--keep', '--keep-dir', os.path.join(work, 'keep')]


def compile_side(repo, entry, source, work, side, cache):
    what = stage(repo, side, os.path.join(work, 'tree'))
    cmd = command(entry, repo, source, work)
    key = hashlib.sha256((tree_digest(os.path.join(work, 'tree')) + '\0' + '\0'.join(cmd)).encode()).hexdigest()[:20]
    done = os.path.join(work, 'cache', key)
    if cache and os.path.exists(os.path.join(done, 'tu.o')):
        print('[%s] %s: compiled before, cache %s' % (side, what, key), flush=True)
        return dict(what=what, dir=done)
    keep = os.path.join(work, 'keep')
    if os.path.exists(keep):
        shutil.rmtree(keep)
    os.makedirs(keep)
    print('[%s] %s: nvcc %s' % (side, what, os.path.relpath(source, repo)), flush=True)
    run(cmd, cwd=entry['directory'])
    if os.path.exists(done):
        shutil.rmtree(done)
    os.makedirs(done)
    shutil.move(keep, os.path.join(done, 'keep'))
    shutil.move(os.path.join(work, 'tu.o'), os.path.join(done, 'tu.o'))
    with open(os.path.join(done, 'command.txt'), 'w') as f:
        f.write(' '.join(shlex.quote(c) for c in cmd) + '\n')
    return dict(what=what, dir=done)


def rewrite(entry, repo, work, obj, rsp):
    """The build's command for one entry, reading WORK/tree, writing `obj`; its --options-file copied to `rsp`."""
    src, new = os.path.join(repo, 'src'), os.path.join(work, 'tree', 'src')

    def moved(text):
        return text.replace(src + '/', new + '/').replace(src + '"', new + '"')

    args = shlex.split(entry['command'])
    out = []
    i = 0
    while i < len(args):
        a = args[i]
        if a in ('-MD', '-MMD'):
            i += 1
        elif a in ('-MF', '-MT', '-MQ'):
            i += 2
        elif a == '-o':
            out += ['-o', obj]
            i += 2
        elif a == '--options-file' or a.startswith('@'):
            name = args[i + 1] if a == '--options-file' else a[1:]
            path = name if os.path.isabs(name) else os.path.join(entry['directory'], name)
            with open(path) as f:
                text = f.read()
            with open(rsp, 'w') as f:
                f.write(moved(text))
            out += ['--options-file', rsp] if a == '--options-file' else ['@' + rsp]
            i += 2 if a == '--options-file' else 1
        else:
            out.append(moved(a))
            i += 1
    return out


def preprocess_side(repo, db, work, side, jobs, cache):
    """{entry index: [digest of each pass's token stream, in-place files its markers name]}, every command."""
    what = stage(repo, side, os.path.join(work, 'tree'))
    new = os.path.join(work, 'tree', 'src') + '/'
    old = os.path.join(repo, 'src') + '/'
    pp = os.path.join(work, 'pp')
    if os.path.exists(pp):
        shutil.rmtree(pp)
    os.makedirs(pp)
    cmds = []
    for k, e in enumerate(db):
        d = os.path.join(pp, str(k))
        os.makedirs(d)
        cmds.append((e, d, rewrite(e, repo, work, os.path.join(d, 'tu.o'), os.path.join(d, 'includes.rsp'))))
    key = hashlib.sha256((tree_digest(os.path.join(work, 'tree')) + '\0' +
                          '\0'.join('\0'.join(c) for _, _, c in cmds)).encode()).hexdigest()[:20]
    done = os.path.join(work, 'cache', 'every-' + key + '.json')
    if cache and os.path.exists(done):
        print('[%s] %s: preprocessed before, cache %s' % (side, what, key), flush=True)
        with open(done) as f:
            return what, {int(k): v for k, v in json.load(f).items()}
    print('[%s] %s: preprocessing %d compile commands, %d at a time' % (side, what, len(cmds), jobs), flush=True)

    def one(k):
        e, d, cmd = cmds[k]
        if os.path.basename(cmd[0]) == 'nvcc':
            p = subprocess.run(cmd + ['--dryrun', '--keep', '--keep-dir', d], cwd=e['directory'],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            steps = [shlex.split(l[3:]) for l in p.stdout.decode(errors='replace').split('\n')
                     if l.startswith('#$ ') and ' -E ' in l and re.search(r'\.cpp\d\.ii"?(\s|$)', l)]
            if p.returncode != 0 or not steps:
                return k, None, 'nvcc --dryrun gave no preprocessing step (rc %d)' % p.returncode
        else:
            c = [x for x in cmd if x != '-c']
            c[c.index('-o') + 1] = os.path.join(d, 'host.ii')
            steps = [c[:1] + ['-E'] + c[1:]]
        passes = []
        files = set()
        for step in steps:
            q = subprocess.run(step, cwd=e['directory'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            out = step[step.index('-o') + 1]
            if q.returncode != 0 or not os.path.exists(out):
                return k, None, 'preprocessing failed (rc %d): %s' % (q.returncode,
                                                                       q.stderr.decode(errors='replace')[-300:])
            with open(out, 'rb') as f:
                text = f.read().decode(errors='replace')
            os.remove(out)
            for m in re.finditer(r'^\s*#\s*(?:line\s+)?\d+\s+"([^"]+)"', text, re.M):
                if m.group(1).startswith(old):
                    return k, None, 'reads %s, not the staged tree: the comparison would not see it' % m.group(1)
                if m.group(1).startswith(new) and m.group(1).endswith('.H'):
                    files.add(m.group(1)[len(new):])
            passes.append(hashlib.sha256(strip(text, False).encode()).hexdigest())
        return k, [passes, sorted(files)], None

    res, errs = {}, []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for k, r, err in pool.map(one, range(len(cmds))):
            if err:
                errs.append('%s: %s' % (db[k]['file'], err))
            res[k] = r
    if errs:
        fail('%d compile commands did not preprocess:\n  %s' % (len(errs), '\n  '.join(errs[:10])))
    shutil.rmtree(pp)
    os.makedirs(os.path.dirname(done), exist_ok=True)
    with open(done, 'w') as f:
        json.dump(res, f)
    return what, res


def every(a, repo, db, work):
    jobs = max(1, min(a.jobs, 6))
    wb, b = preprocess_side(repo, db, work, a.before, jobs, cache=not a.repeat)
    if a.repeat:
        wx, x = preprocess_side(repo, db, work, a.before, jobs, cache=False)
    else:
        wx, x = preprocess_side(repo, db, work, a.after, jobs, cache=True)
    src = os.path.join(repo, 'src') + '/'
    rows, rest, bad = [], [0, 0], 0
    for k, e in enumerate(db):
        same = b[k][0] == x[k][0]
        bad += not same
        name = os.path.normpath(os.path.join(e['directory'], e['file']))
        name = name[len(src) - 4:] if name.startswith(src) else os.path.relpath(name, repo)
        target = [c[:-4] for c in (e.get('output') or '').split('/') if c.endswith('.dir')]
        if x[k][1]:
            rows.append((name, target[0] if target else '-', len(x[k][1]), len(b[k][0]),
                         'IDENTICAL' if same else 'DIFFERENT'))
        else:
            rest[0 if same else 1] += 1
    print()
    print('%-72s %-34s %9s %6s %s' % ('translation unit including an in-place file', 'target', 'in-place', 'passes',
                                      'preprocessed'))
    for r in sorted(rows):
        print('%-72s %-34s %9d %6d %s' % r)
    n_bad = sum(1 for r in rows if r[4] != 'IDENTICAL')
    print('compile commands: %d; including an in-place file: %d (%d IDENTICAL, %d DIFFERENT); the others: %d '
          '(%d IDENTICAL, %d DIFFERENT)' % (len(db), len(rows), len(rows) - n_bad, n_bad, sum(rest), rest[0], rest[1]))
    print('%s: %s, against %s%s (every compile command, preprocessed)'
          % ('NOT IDENTICAL' if bad else 'IDENTICAL', wb, wx, ' (preprocessed again)' if a.repeat else ''))
    return 1 if bad else 0


def module_hash(keep):
    ids = [n for n in os.listdir(keep) if n.endswith('.module_id')]
    if len(ids) != 1:
        return None
    with open(os.path.join(keep, ids[0])) as f:
        m = MODULE_ID.match(f.read().strip().strip('\0'))
    return m.group(1) if m else None


def strip(text, blanks):
    lines = [l for l in text.split('\n') if not MARKER.match(l)]
    return '\n'.join(lines if blanks else [l for l in lines if l.strip()])


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--build', required=True, help='a configured build directory with compile_commands.json')
    ap.add_argument('--source', default=DEFAULT_SOURCE, help='the translation unit, relative to the repository')
    ap.add_argument('--before', required=True, help='a git revision')
    ap.add_argument('--after', default='WORKTREE', help='a git revision, WORKTREE, or a directory holding src/')
    ap.add_argument('--repeat', action='store_true', help='compile BEFORE twice and compare (checks the checker)')
    ap.add_argument('--every', action='store_true', help="every compile command's preprocessed stage")
    ap.add_argument('--jobs', type=int, default=4, help='with --every: preprocessors at a time (at most 6)')
    ap.add_argument('--work', help='scratch directory (default: BUILD/tu_identity)')
    ap.add_argument('--repo', default=os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
    a = ap.parse_args(argv)

    repo, build = os.path.abspath(a.repo), os.path.abspath(a.build)
    work = os.path.abspath(a.work or os.path.join(build, 'tu_identity'))
    os.makedirs(work, exist_ok=True)
    source = os.path.normpath(os.path.join(repo, a.source))
    try:
        with open(os.path.join(build, 'compile_commands.json')) as f:
            db = json.load(f)
    except OSError as e:
        fail(str(e))
    if a.every:
        return every(a, repo, db, work)
    entries = [e for e in db if os.path.normpath(os.path.join(e['directory'], e['file'])) == source]
    if len(entries) != 1:
        fail('%d compile commands for %s in %s' % (len(entries), source, build))
    entry = entries[0]

    b = compile_side(repo, entry, source, work, a.before, cache=not a.repeat)
    if a.repeat:
        first = os.path.join(work, 'repeat-first')
        if os.path.exists(first):
            shutil.rmtree(first)
        shutil.move(b['dir'], first)
        b['dir'] = first
        x = compile_side(repo, entry, source, work, a.before, cache=False)
    else:
        x = compile_side(repo, entry, source, work, a.after, cache=True)

    kb, kx = os.path.join(b['dir'], 'keep'), os.path.join(x['dir'], 'keep')
    hb, hx = module_hash(kb), module_hash(kx)
    if not hb or not hx:
        fail('no module id among the intermediates (%s, %s)' % (kb, kx))
    subs = {'count': 0}

    def same_id(data):
        """AFTER's bytes with its module hash replaced by BEFORE's."""
        if hb == hx:
            return data
        subs['count'] += data.count(hx.encode())
        return data.replace(hx.encode(), hb.encode())

    rows = []      # (stage, item, identical, required, detail)

    def digest(x):
        return hashlib.sha256(x if isinstance(x, bytes) else x.encode()).hexdigest()[:16]

    def compare(stage_, item, x0, x1, required, detail=None):
        same = x0 == x1
        if detail is None or not same:
            detail = ('%d bytes, sha256 %s' % (len(x0), digest(x0))) if same \
                else 'before %d bytes %s, after %d bytes %s' % (len(x0), digest(x0), len(x1), digest(x1))
        rows.append((stage_, item, same, required, detail))

    def read(path, fix):
        with open(path, 'rb') as f:
            data = f.read()
        return same_id(data) if fix else data

    nb, nx = sorted(os.listdir(kb)), sorted(os.listdir(kx))
    if nb != nx:
        rows.append(('intermediates', 'file names', False, True, 'only before: %s; only after: %s'
                     % (sorted(set(nb) - set(nx)), sorted(set(nx) - set(nb)))))
    for name in nb:
        if name not in nx:
            continue
        pb, px = os.path.join(kb, name), os.path.join(kx, name)
        if name.endswith('.ii'):
            tb, tx = read(pb, False).decode(errors='replace'), read(px, True).decode(errors='replace')
            sb, sx = strip(tb, False), strip(tx, False)
            compare('preprocessed', name, sb, sx, True,
                    '%d lines with a token, sha256 %s' % (sb.count('\n') + 1, digest(sb)))
            compare('preprocessed, blank lines kept', name, strip(tb, True), strip(tx, True), False)
        elif name.endswith('.ptx'):
            compare('ptx', name, read(pb, False), read(px, True), True)
        elif name.endswith('.cubin'):
            compare('cubin', name, read(pb, False), read(px, True), True)
        elif '.cudafe1.' in name:
            tb, tx = read(pb, False).decode(errors='replace'), read(px, True).decode(errors='replace')
            compare('cudafe (reported)', name, LOCAL_VAR.sub('__cuda_local_var_L_C_', strip(tb, False)),
                    LOCAL_VAR.sub('__cuda_local_var_L_C_', strip(tx, False)), False)
        elif name.endswith(('.fatbin', '.fatbin.c')):
            compare('fatbin (reported)', name, read(pb, False), read(px, True), False)
    ob, ox = os.path.join(b['dir'], 'tu.o'), os.path.join(x['dir'], 'tu.o')
    sb = run(['cuobjdump', '-sass', ob])
    sx = same_id(run(['cuobjdump', '-sass', ox]))
    compare('sass', 'cuobjdump -sass', sb, sx, True,
            '%d lines, %d functions, sha256 %s' % (sb.count(b'\n'), sb.count(b'Function : '), digest(sb)))
    # objdump's first lines name the file; both are tu.o in different directories
    db_ = b'\n'.join(run(['objdump', '-d', '-r', '--no-show-raw-insn', ob]).split(b'\n')[3:])
    dx_ = b'\n'.join(same_id(run(['objdump', '-d', '-r', '--no-show-raw-insn', ox])).split(b'\n')[3:])
    compare('host', 'objdump -d -r', db_, dx_, True, '%d lines, sha256 %s' % (db_.count(b'\n'), digest(db_)))

    print()
    print('module id hash: before %s, after %s%s' % (hb, hx, '' if hb == hx else
                                                      " (after's replaced by before's %d times)" % subs['count']))
    print('%-32s %-40s %-11s %s' % ('stage', 'item', 'result', 'detail'))
    for stage_, item, same, req, detail in rows:
        print('%-32s %-40s %-11s %s' % (stage_, item, ('IDENTICAL' if same else 'DIFFERENT') + ('' if req else '*'),
                                         detail))
    print('(* reported, not required)')
    bad = [r for r in rows if r[3] and not r[2]]
    print('%s: %s, against %s%s' % ('NOT IDENTICAL' if bad else 'IDENTICAL', b['what'], x['what'],
                                     ' (compiled again)' if a.repeat else ''))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
