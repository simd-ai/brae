"""of_refs_break.py <eps>: a broken brae result, for tests/of_refs_broken_brae.sh. Run in the case brae just wrote
(cwd): every floating-point number in the fields of the newest time directory scaled by 1 + eps (integers, list
sizes, dimensions and the FoamFile header left alone). Prints how many numbers it changed."""
import gzip
import os
import re
import sys

eps = float(sys.argv[1])
NUM = re.compile(rb'(?<![\w.+-])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?(?![\w.])')
times = [d for d in os.listdir('.') if os.path.isdir(d) and re.fullmatch(r'\d+(?:\.\d+)?(?:e[-+]?\d+)?', d)]
if not times:
    print('BROKEN: no time directory')
    sys.exit(0)
t = max(times, key=float)
total, files = 0, []


def scale(m):
    s = m.group(0)
    if b'.' not in s and b'e' not in s and b'E' not in s:
        return s
    return repr(float(s) * (1 + eps)).encode()


for f in sorted(os.listdir(t)):
    p = os.path.join(t, f)
    if not os.path.isfile(p):
        continue
    gz = f.endswith('.gz')
    raw = gzip.open(p).read() if gz else open(p, 'rb').read()
    h = re.search(rb'FoamFile\s*\{[^}]*\}', raw)
    if not h or b'format      binary' in raw[:h.end()] or b'binary;' in raw[:h.end()]:
        continue
    head, body = raw[:h.end()], raw[h.end():]
    n = len([1 for m in NUM.finditer(body) if any(c in m.group(0) for c in b'.eE')])
    if not n:
        continue
    out = head + NUM.sub(scale, body)
    (gzip.open(p, 'wb') if gz else open(p, 'wb')).write(out)
    total += n
    files.append(f)
print('BROKEN: %d numbers scaled by 1%+g in %s/{%s}' % (total, eps, t, ','.join(files)))
