#!/usr/bin/env python3
"""One interpreter for the rhoCentralFoam gates' python3 -c snippets (py in rho_central_gate_lib.sh).

A request on stdin is `<length in bytes>\n<code>`. The code runs as python3 -c runs it: in fresh globals, with its own
stdout and stderr, and its exit status from SystemExit or an uncaught exception. The answer on stdout is
`rcpy <status> <stdout bytes> <stderr bytes>\n<stdout><stderr>`. Code that could leave something behind for the next
snippet, read this process's input, or depends on the caller's directory, is not run: anything that imports more than
sys, uses sys but to call sys.exit or to write to, flush or print to sys.stdout and sys.stderr, assigns or deletes an
attribute, names a dunder, or names a builtin in NAMES. It is answered `rcpy-no`, and py runs python3 -c instead. An
answer holding a NUL byte, which a bash variable cannot, is sent escaped as printf %b reads it: `rcpy ... b`.

A request `R<length>\n<fields>` (each field `<bytes>:<text>`: the caller's directory, a script, its arguments) runs one of
the gates' field and log readers, RUN, as `python3 <script> <arguments>` does: in that directory, with that sys.argv,
sys.path[0] its directory, fresh module globals (runpy), and its siblings imported afresh; numpy and the standard
library stay loaded. Any other script is answered `rcpy-no`. It ends at the end of its input.
"""
import ast
import builtins
import io
import linecache
import os
import runpy
import sys
import traceback

HERE = os.path.dirname(os.path.realpath(__file__))
RUN = {'rho_central_fields.py', 'rho_central_steps.py'}


NAMES = {'open', 'input', 'exec', 'eval', 'compile', 'globals', 'locals', 'vars', 'dir', 'getattr', 'setattr', 'delattr',
         'breakpoint', 'help', 'exit', 'quit'}
STREAM = {'write', 'flush'}


def plain(code):
    """True for code with nothing to leave behind: no import but sys, sys used to exit or to write out only."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    up = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}

    def called(n):
        return isinstance(up.get(n), ast.Call) and up[n].func is n
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) or isinstance(n, ast.Import) and any(a.name != 'sys' or a.asname for a in n.names):
            return False
        if isinstance(n, (ast.Global, ast.Nonlocal)):
            return False
        if isinstance(n, ast.Attribute) and (n.attr.startswith('__') or not isinstance(n.ctx, ast.Load)):
            return False
        if isinstance(n, ast.Name) and (n.id in NAMES or n.id.startswith('__')):
            return False
        if isinstance(n, ast.Name) and n.id == 'sys':
            # sys.exit(...), sys.stdout.write(...), sys.stderr.flush(), print(..., file=sys.stderr): nothing else of sys,
            # and sys itself never handed on
            a = up.get(n)
            if not isinstance(a, ast.Attribute) or a.value is not n:
                return False
            u = up.get(a)
            if a.attr == 'exit' and called(a):
                continue
            if a.attr in ('stdout', 'stderr') and (isinstance(u, ast.Attribute) and u.attr in STREAM and called(u)
                                                   or isinstance(u, ast.keyword) and u.arg == 'file'):
                continue
            return False
    return True


def status(code):
    """The exit status python3 gives SystemExit(code); a non-integer code is printed to stderr, as python3 does."""
    if code is None:
        return 0
    if isinstance(code, int):
        return code & 0xff
    print(code, file=sys.stderr)
    return 1


def run(code):
    out, err = io.StringIO(), io.StringIO()
    keep = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = out, err
    try:
        exec(compile(code, '<string>', 'exec'), {'__name__': '__main__', '__builtins__': builtins})
        rc = 0
    except SystemExit as e:
        rc = status(e.code)
    except BaseException as e:     # noqa: BLE001 - reported as python3 -c reports it
        tb = e.__traceback__.tb_next if e.__traceback__ is not None else None
        if sys.version_info >= (3, 13):     # python3 -c shows its source lines in a traceback from 3.13 on
            linecache.cache['<string>'] = (len(code), None, code.splitlines(True), '<string>')
        traceback.print_exception(type(e), e, tb)
        linecache.cache.pop('<string>', None)
        rc = 1
    finally:
        sys.stdout.flush()
        sys.stdout, sys.stderr = keep
    return rc, out.getvalue(), err.getvalue()


def fields(b):
    """`<bytes>:<text>` fields, back to back"""
    v, i = [], 0
    while i < len(b):
        j = b.index(b':', i)
        n = int(b[i:j])
        v.append(b[j + 1:j + 1 + n].decode('utf-8', 'surrogateescape'))
        i = j + 1 + n
    return v


def script(cwd, path, args):
    """python3 <path> <args> run in this process, in cwd; None when path is not one of RUN beside this file"""
    full = os.path.join(cwd, path)
    if os.path.basename(path) not in RUN or os.path.dirname(os.path.realpath(full)) != HERE:
        return None
    out, err = io.StringIO(), io.StringIO()
    keep = sys.stdout, sys.stderr, sys.argv, list(sys.path), set(sys.modules), os.getcwd()
    sys.stdout, sys.stderr = out, err
    try:
        os.chdir(cwd)
        sys.argv = [path] + args
        sys.path[0] = os.path.dirname(os.path.abspath(path))
        runpy.run_path(path, run_name='__main__')
        rc = 0
    except SystemExit as e:
        rc = status(e.code)
    except BaseException as e:     # noqa: BLE001 - reported as python3 <script> reports it
        tb = e.__traceback__
        while tb is not None and tb.tb_frame.f_code.co_filename != path:
            tb = tb.tb_next
        traceback.print_exception(type(e), e, tb)
        rc = 1
    finally:
        sys.stdout.flush()
        sys.stdout, sys.stderr, sys.argv = keep[0], keep[1], keep[2]
        sys.path[:] = keep[3]
        for m in set(sys.modules) - keep[4]:
            f = getattr(sys.modules[m], '__file__', None)
            if f and os.path.dirname(os.path.realpath(f)) == HERE:
                del sys.modules[m]
        os.chdir(keep[5])
    return rc, out.getvalue(), err.getvalue()


def send(wr, b):
    """all of b: under -u, stdout's buffer is the raw file, whose write may take only part of it"""
    v = memoryview(b)
    while v:
        v = v[wr.write(v):]


def esc(b):
    """b as printf %b prints it back: every backslash doubled, a NUL byte \\0000"""
    return b.replace(b'\\', b'\\\\').replace(b'\0', b'\\0000')


def main():
    sys.argv = ['-c']
    rd, wr = sys.stdin.buffer, sys.stdout.buffer
    while True:
        n = rd.readline()
        if not n:
            return
        if n.startswith(b'R'):
            v = fields(rd.read(int(n[1:])))
            got = script(v[0], v[1], v[2:]) if len(v) >= 2 else None
        else:
            code = rd.read(int(n)).decode('utf-8', 'surrogateescape')
            got = run(code) if plain(code) else None
        if got is None:
            send(wr, b'rcpy-no\n')
            continue
        rc, out, err = got
        o, e, how = out.encode('utf-8', 'surrogateescape'), err.encode('utf-8', 'surrogateescape'), b''
        if b'\0' in o or b'\0' in e:
            o, e, how = esc(o), esc(e), b' b'
        send(wr, b'rcpy %d %d %d%s\n' % (rc, len(o), len(e), how) + o + e)


if __name__ == '__main__':
    main()
