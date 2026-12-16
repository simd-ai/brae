#!/usr/bin/env python3
"""THE MESH CACHE ON A MAPPED MESH: a row's case run by brae twice, the mesh cache cold and then warm, against each other
and against serial OpenFOAM v2412.

    defx_mesh_cache.py <row id> ...   rows of tests/bc_rows/rows.py whose mesh carries the mapped entries

A run with BRAE_MESH_CACHE (or a -partition run) writes constant/polyMesh/.brae_meshcache, and every later run on the
case reads its mesh from it, BRAE_MESH_CACHE or not (src/OpenFOAM/meshes/primitive_mesh.cu, PrimitiveMesh::read). The
cache held the patches without their sampling entries (sampleMode, sampleRegion, samplePatch, offsetMode, offset,
offsets, distance, coupleGroup) and without a cyclicAMI's separationVector, so the second run on a mapped case sampled
from the defaults the first had read past (unit DEFX).

EVERY ARM OF EVERY ROW ASSERTS:
  cold      brae with BRAE_MESH_CACHE=1, the cache absent: it runs, and writes the cache
  warm      brae on a copy of that case, its results gone and the cache kept, no BRAE_MESH_CACHE: it runs, and says it
            read its mesh from the cache (the line PrimitiveMesh::read prints)
  same      every file the warm run wrote at the end time byte-identical to the cold run's: the cache holds the mesh
            the ASCII files hold, as far as anything brae computes can see
  OpenFOAM  the cold run and the warm run each within the row's bound of OpenFOAM with the condition, every field and
            patch (row_gate.compare, the row gate's comparison)

CONTROL BRAE_CONTROL_MESH_CACHE_DROP_MAPPED=1 (handed to brae by tests/default_path_run.sh as NAME=VALUE): the cold run
writes the cache without the sampling entries, as before; the warm run then differs from the cold run and from
OpenFOAM, and `same` fails.

Exit 0 when every arm passes, 1 when one fails, 77 when brae or OpenFOAM is not available.
"""
import filecmp
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import fixtures   # noqa: E402
import row_gate   # noqa: E402
import rows       # noqa: E402

WARM_LINE = 'brae: mesh read from its binary cache'


def files_under(d):
    out = []
    for root, _, names in os.walk(d):
        for n in names:
            out.append(os.path.relpath(os.path.join(root, n), d))
    return sorted(out)


def run_brae(case, tag, cache):
    """row_gate's front door, with BRAE_MESH_CACHE set for this run only when `cache`"""
    if cache:
        os.environ['BRAE_MESH_CACHE'] = '1'
    try:
        return row_gate.brae(case, tag)
    finally:
        os.environ.pop('BRAE_MESH_CACHE', None)


def gate_row(rid, W):
    spec = rows.spec(rid)
    fx = fixtures.FIXTURES[spec['fixture']]
    steps = int(spec['steps'])
    dt = fixtures.time_step(fx) if fx['transient'] else 1
    bound = float(spec.get('bound') or row_gate.BOUND)
    base = fixtures.base_fields(fx)
    names = spec.get('compare') or sorted(base.keys())
    t_end = row_gate.time_name(fx, steps, dt)
    print('== mesh cache on row %s: %s on fixture %s (%s), %d steps, bound %g' % (
        rid, spec['type'], spec['fixture'], fx['app'], steps, bound))
    say = row_gate.say
    for arm in spec['arms']:
        tag = arm['name']
        A = os.path.join(W, rid.replace('/', '_'), tag)
        os.makedirs(A, exist_ok=True)
        right, m1 = row_gate.stage(A, 'of', fx, base, arm, spec, steps, [steps], dt)
        cold, m2 = row_gate.stage(A, 'brae_cold', fx, base, arm, spec, steps, [steps], dt)
        say('%s: OpenFOAM meshes both cases' % tag, m1 and m2)
        if not (m1 and m2):
            continue
        cache = os.path.join(cold, 'constant', 'polyMesh', '.brae_meshcache')
        say('%s: no cache before the cold run' % tag, not os.path.exists(cache))
        ok_of = row_gate.foam(right, fx['app'], log=tag + ' OpenFOAM')
        say('%s: OpenFOAM runs the condition to step %d' % (tag, steps), ok_of)
        ok_cold = run_brae(cold, tag + ' brae cold', cache=True)
        say('%s: COLD brae runs, BRAE_MESH_CACHE=1' % tag, ok_cold)
        if not (ok_of and ok_cold):
            continue
        say('%s: COLD the run wrote the mesh cache' % tag, os.path.exists(cache))
        cold_log = open(os.path.join(cold, 'brae.log'), errors='replace').read()
        say('%s: COLD the run parsed the ASCII mesh (no cache line in its log)' % tag, WARM_LINE not in cold_log)
        # the warm case: the cold one as it was before its run (its 0/, constant/ and system/, the cache with its own
        # time stamp, which copy2 keeps newer than owner and boundary), nothing it wrote
        warm = os.path.join(A, 'brae_warm')
        keep = {'0', 'constant', 'system'}
        shutil.copytree(cold, warm, ignore=lambda d, ns: [n for n in ns if d == cold and n not in keep])
        ok_warm = run_brae(warm, tag + ' brae warm', cache=False)
        say('%s: WARM brae runs on the copy, the cache kept' % tag, ok_warm)
        if not ok_warm:
            continue
        warm_log = open(os.path.join(warm, 'brae.log'), errors='replace').read()
        say('%s: WARM the run read its mesh from the cache' % tag, WARM_LINE in warm_log)
        a = os.path.join(cold, t_end)
        b = os.path.join(warm, t_end)
        fa = files_under(a)
        fb = files_under(b)
        differ = [f for f in fa if f in fb and not filecmp.cmp(os.path.join(a, f), os.path.join(b, f), shallow=False)]
        say('%s: SAME the warm run wrote every file the cold run wrote, byte for byte' % tag,
            fa == fb and not differ,
            '%d files%s%s' % (len(fa), (', differ: ' + ' '.join(differ[:6])) if differ else '',
                              '' if fa == fb else ', the lists differ: %s' % sorted(set(fa) ^ set(fb))[:6]))
        for which, case in (('cold', cold), ('warm', warm)):
            d, where, _ = row_gate.compare(os.path.join(case, t_end), os.path.join(right, t_end), names)
            say('%s: OPENFOAM the %s run within the bound of OpenFOAM, every field and patch' % (tag, which),
                d <= bound, 'MEASURED %.3e (%s)' % (d, where))


def main():
    args = sys.argv[1:]
    if not args or any(a not in rows.rows() for a in args):
        print('usage: defx_mesh_cache.py <row id> ...   (tests/bc_rows/rows.py --list)')
        return 2
    if not os.path.exists(row_gate.OFBASHRC):
        print('SKIP: real OpenFOAM not available')
        return 77
    if not os.access(row_gate.BRAE, os.X_OK):
        print('SKIP: no brae at %s' % row_gate.BRAE)
        return 77
    keep = os.environ.get('KEEP_W')
    W = keep or tempfile.mkdtemp(prefix='mesh_cache_')
    if keep:
        shutil.rmtree(W, ignore_errors=True)
        os.makedirs(W)
    for rid in args:
        gate_row(rid, W)
    print('mesh cache: %d failures' % row_gate.failures)
    if not keep:
        shutil.rmtree(W, ignore_errors=True)
    return 1 if row_gate.failures else 0


if __name__ == '__main__':
    sys.exit(main())
