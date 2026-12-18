"""Read and write the internal field of an OpenFOAM field file, ascii or binary, plain or gzipped.

Only what the end-to-end runner needs: the internalField of a vol or surface field as a flat list of floats (a
vector field is 3 per cell), the cell count from the mesh, and a field file rewritten in ascii with a new
internalField. Every list in the file, boundaryField included, is re-emitted in ascii when a binary file is
rewritten, so OpenFOAM reads the rewritten file under its `format ascii` header.
"""

import gzip
import os
import re
import struct

NCOMP = {'scalar': 1, 'vector': 3, 'symmTensor': 6, 'tensor': 9, 'sphericalTensor': 1, 'label': 1}
LIST_RE = re.compile(rb'List<(scalar|vector|symmTensor|tensor|sphericalTensor|label)>\s*(\d+)\s*\(')
NUM_RE = re.compile(rb'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?(?:nan|inf)', re.I)


def read_bytes(path):
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return f.read()
    if os.path.exists(path + '.gz'):
        with gzip.open(path + '.gz', 'rb') as f:
            return f.read()
    raise FileNotFoundError(path)


def exists(path):
    return os.path.exists(path) or os.path.exists(path + '.gz')


def header(data):
    m = re.search(rb'FoamFile\s*\{(.*?)\}', data, re.S)
    h = {}
    if m:
        for k, v in re.findall(rb'(\w+)\s+([^;]+);', m.group(1)):
            h[k.decode()] = v.decode().strip().strip('"')
    return h


def is_binary(data):
    return header(data).get('format', 'ascii') == 'binary'


def _label_bytes(data):
    arch = header(data).get('arch', '')
    m = re.search(r'label=(\d+)', arch)
    return int(m.group(1)) // 8 if m else 4


def _read_list(data, m, binary):
    """The values of the list whose opening parenthesis ends match m; returns (values, end offset)."""
    kind, n = m.group(1).decode(), int(m.group(2))
    nc = NCOMP[kind]
    start = m.end()
    if binary:
        if kind == 'label':
            lb = _label_bytes(data)
            fmt = '<%d%s' % (n, 'i' if lb == 4 else 'q')
            size = n * lb
        else:
            fmt = '<%dd' % (n * nc)
            size = n * nc * 8
        vals = list(struct.unpack(fmt, data[start:start + size]))
        end = data.index(b')', start + size) + 1
        return kind, vals, end
    depth = 1
    i = start
    while depth:
        c = data[i:i + 1]
        if c == b'(':
            depth += 1
        elif c == b')':
            depth -= 1
        i += 1
    body = data[start:i - 1]
    vals = [float(x) for x in NUM_RE.findall(body)]
    if len(vals) != n * nc:
        raise ValueError('list of %d %s read %d numbers' % (n, kind, len(vals)))
    return kind, vals, i


def ncells(case):
    d = read_bytes(os.path.join(case, 'constant', 'polyMesh', 'owner'))
    m = re.search(rb'nCells:\s*(\d+)', d)
    if m:
        return int(m.group(1))
    raise ValueError('no nCells note in %s/constant/polyMesh/owner' % case)


def internal(path):
    """(kind, values, uniform) of the internalField; a uniform value comes back once, uniform=True."""
    data = read_bytes(path)
    binary = is_binary(data)
    m = re.search(rb'\binternalField\s+(uniform|nonuniform)\s*', data)
    if m is None:
        raise ValueError('no internalField in %s' % path)
    if m.group(1) == b'uniform':
        end = data.index(b';', m.end())
        txt = data[m.end():end]
        vals = [float(x) for x in NUM_RE.findall(txt)]
        cls = header(data).get('class', '')
        kind = 'vector' if 'Vector' in cls else ('scalar' if 'Scalar' in cls else 'tensor')
        if b'$' in txt or b'#' in txt:
            raise ValueError('internalField uses a macro: %s' % txt.decode())
        return kind, vals, True
    lm = LIST_RE.match(data, m.end())
    if lm is None:
        z = re.match(rb'List<(\w+)>\s*0\s*\(\s*\)', data[m.end():])
        if z:
            return z.group(1).decode(), [], False
        raise ValueError('cannot read the internalField list of %s' % path)
    kind, vals, _ = _read_list(data, lm, binary)
    return kind, vals, False


def fmt(x):
    return repr(float(x)) if x == x else 'nan'


def ascii_list(kind, vals):
    nc = NCOMP[kind]
    n = len(vals) // nc
    out = ['List<%s> \n%d\n(\n' % (kind, n)]
    if nc == 1:
        conv = (lambda v: '%d' % int(v)) if kind == 'label' else fmt
        out.extend(conv(v) + '\n' for v in vals)
    else:
        for i in range(n):
            out.append('(' + ' '.join(fmt(v) for v in vals[i * nc:(i + 1) * nc]) + ')\n')
    out.append(')\n')
    return ''.join(out)


def rewrite_ascii(path, kind, values, dest=None):
    """Write the field file with internalField nonuniform <values>, every list in ascii, format ascii."""
    data = read_bytes(path)
    binary = is_binary(data)
    pieces = []
    pos = 0
    m = re.search(rb'\binternalField\s+(uniform|nonuniform)\s*', data)
    iend = data.index(b';', m.end()) if m.group(1) == b'uniform' else None
    for lm in LIST_RE.finditer(data):
        if lm.start() < pos:
            continue
        k, vals, end = _read_list(data, lm, binary)
        pieces.append(data[pos:lm.start()].decode('latin-1'))
        pieces.append(ascii_list(k, vals))
        pos = end
    pieces.append(data[pos:].decode('latin-1'))
    text = ''.join(pieces)
    text = re.sub(r'(\bformat\s+)binary\s*;', r'\1ascii;', text, count=1)
    newint = 'internalField   nonuniform ' + ascii_list(kind, values)
    if m.group(1) == b'uniform':
        # a boundary entry that reads `value $internalField;` took the uniform value; a nonuniform list there is a
        # compound token OpenFOAM can expand once only ("compound has already been transferred from token", 0/U of
        # pimpleFoam/laminar/movingCone). Each reference gets the original uniform text instead.
        orig = re.search(r'\binternalField\s+(uniform[^;]*);', text).group(1)
        text = re.sub(r'\$\{?internalField\}?', lambda _m: orig, text)
        # the uniform statement, located again in the re-emitted text (lists before it changed its offset)
        text = re.sub(r'\binternalField\s+uniform[^;]*;', lambda _m: newint.rstrip('\n') + ';', text, count=1)
    else:
        text = re.sub(r'\binternalField\s+nonuniform\s+List<\w+>\s*\n?\d+\n\((?:.|\n)*?\n\)\n?\s*;',
                      lambda _m: newint.rstrip('\n') + ';', text, count=1)
    out = dest or path
    if os.path.exists(out + '.gz'):
        os.remove(out + '.gz')
    with open(out, 'w') as f:
        f.write(text)
