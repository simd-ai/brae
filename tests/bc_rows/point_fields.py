"""The mesh points of a moving-mesh row (tests/bc_rows/rows_point.py), read for row_gate.py's comparison.

row_gate.py compares the fields a spec names with tests/check_fields.py's read(), which takes a field file: a
`<time>/polyMesh/points` file is a bare vectorField (no internalField, no boundaryField) and it cannot read one. A point
row names `polyMesh/points` in its `compare` list and calls install(), which hands read() such a file as one array, the
points' DISPLACEMENT from the case's constant/polyMesh/points (each code's case is meshed by OpenFOAM's blockMesh, so
the two start from the same points): a relative L2 on the positions themselves would weigh a centimetre's error
against the channel's 2 m length. Every other file goes to check_fields.read unchanged.
"""
import os
import re
import sys

import numpy

_READ = None


def _check_fields():
    # tests/check_fields.py, the module row_gate.py compares with (its directory is on the path there; rows.py --list
    # imports this file without it)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if here not in sys.path:
        sys.path.insert(0, here)
    import check_fields
    return check_fields


def bare_points(f):
    """the vectors of a vectorField file (`N ( (x y z) ... )` after the FoamFile header, ascii), or None"""
    s = _check_fields().text(f)
    if s is None:
        return None
    s = re.sub(r'/\*.*?\*/', ' ', s, flags=re.S)
    s = re.sub(r'//[^\n]*', ' ', s)
    head = re.search(r'FoamFile\s*\{[^}]*\}', s)
    if head:
        s = s[head.end():]
    m = re.search(r'(\d+)\s*\(', s)
    if not m:
        raise ValueError('%s holds no list of points' % f)
    n = int(m.group(1))
    e = s.rindex(')')
    nums = numpy.fromstring(s[m.end():e].replace('(', ' ').replace(')', ' '), sep=' ')
    if nums.size != 3 * n:
        raise ValueError('%s: a list of %d points holds %d numbers' % (f, n, nums.size))
    return nums.reshape(n, 3)


def read(f):
    if os.path.basename(f) == 'points' and os.path.basename(os.path.dirname(f)) == 'polyMesh':
        cur = bare_points(f)
        if cur is None:
            return None
        case = os.path.dirname(os.path.dirname(os.path.dirname(f)))
        p0 = bare_points(os.path.join(case, 'constant', 'polyMesh', 'points'))
        if p0 is None or p0.shape != cur.shape:
            raise ValueError('%s: no constant/polyMesh/points of its size to measure the motion from' % f)
        return {'internal': cur - p0}
    return _READ(f)


def install():
    """check_fields.read takes `<time>/polyMesh/points` from now on (idempotent)"""
    global _READ
    cf = _check_fields()
    if _READ is None:
        _READ = cf.read
        cf.read = read
