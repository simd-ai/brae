#!/usr/bin/env python3
"""One interpreter for the rhoCentralFoam gates' python3 -c snippets (py in rho_central_gate_lib.sh).

A request on stdin is `<length in bytes>\n<code>`. The code runs as python3 -c runs it: in fresh globals, with its own
stdout and stderr, and its exit status from SystemExit or an uncaught exception. The answer on stdout is
`rcpy <status> <stdout bytes> <stderr bytes>\n<stdout><stderr>`. Code that could leave something behind for the next
snippet, read this process's input, or depends on the caller's directory, is not run: anything that imports more than
sys, uses sys beyond exit, stdout and stderr (and those beyond write and flush), reaches a dunder attribute, or names a
builtin in NAMES. It is answered `rcpy-no`, and py runs python3 -c instead. It ends at the end of its input.
"""
import ast
import builtins
import io
import linecache
import sys
import traceback


SYS = {'exit', 'stdout', 'stderr'}
STREAM = {'write', 'flush'}
NAMES = {'open', 'input', 'exec', 'eval', 'compile', '__import__', '__builtins__', 'globals', 'locals', 'vars', 'getattr',
         'setattr', 'delattr', 'breakpoint', 'help', 'exit', 'quit'}


def plain(code):
    """True for code with nothing to leave behind: no import but sys, sys used for exit, stdout and stderr only."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) or isinstance(n, ast.Import) and any(a.name != 'sys' or a.asname for a in n.names):
            return False
        if isinstance(n, ast.Name) and n.id in NAMES:
            return False
        if isinstance(n, ast.Attribute):
            v = n.value
            if n.attr.startswith('__'):
                return False
            if isinstance(v, ast.Name) and v.id == 'sys' and n.attr not in SYS:
                return False
            if isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name) and v.value.id == 'sys' and n.attr not in STREAM:
                return False
        if isinstance(n, (ast.Global, ast.Nonlocal)):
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


def main():
    sys.argv = ['-c']
    rd, wr = sys.stdin.buffer, sys.stdout.buffer
    while True:
        n = rd.readline()
        if not n:
            return
        code = rd.read(int(n)).decode('utf-8', 'surrogateescape')
        if not plain(code):
            wr.write(b'rcpy-no\n')
            wr.flush()
            continue
        rc, out, err = run(code)
        o, e = out.encode('utf-8', 'surrogateescape'), err.encode('utf-8', 'surrogateescape')
        wr.write(b'rcpy %d %d %d\n' % (rc, len(o), len(e)) + o + e)
        wr.flush()


if __name__ == '__main__':
    main()
