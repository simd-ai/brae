#!/usr/bin/env python3
"""THE WRITE-INDEX RESTART GATE: which iterations a restarted steady run writes under `writeControl timeStep`, brae
against serial OpenFOAM v2412, on simpleFoam's and rhoSimpleFoam's default paths.

    write_index_restart.py [--premise] [solver ...]   simpleFoam and rhoSimpleFoam by default

OpenFOAM's switch is `writeTime_ = !(timeIndex_ % label(writeInterval_))` (Time.C:1111-1112) on runTime.timeIndex(),
which a restart resumes from the start directory's uniform/time `index` (Time.C:302-307), 0 where that file is absent.
Each code runs the bc rows' fixture (tests/bc_rows/fixtures.py) from 0 to 10, writing 10 (writeInterval 10), then the
controlDict is changed to endTime 20 and writeInterval 4 and each code restarts from its OWN write at 10 (startFrom
latestTime). OpenFOAM's index at the restarted iterations is 11 to 20, so it writes 12, 16 and 20; a switch counting
from the restart writes 14 and 18 (and 20, the end, which brae always writes).

EVERY SOLVER ASSERTS:
  premise   OpenFOAM's restarted run wrote 12, 16 and 20, and each carries uniform/time `index` equal to its name: the
            absolute index, which a count from the restart would not give (14, 18). Otherwise the fixture cannot tell.
  write     brae's first run wrote 10/uniform/time with index 10, what its restart and OpenFOAM's would resume from.
  gate      brae's restarted run wrote exactly OpenFOAM's time directories, each with OpenFOAM's uniform/time index.
  control   brae restarted from the same write under BRAE_CONTROL_WRITE_INDEX_FROM_RESTART=1 (the switch counting from
            the restart, as before the port) does NOT write OpenFOAM's directories.

Exit 0 when every assertion passes, 1 when one fails, 77 when brae or OpenFOAM is not available.
"""
import os
import re
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixtures   # noqa: E402
import row_gate   # noqa: E402
import rows       # noqa: E402

FIRST = 10            # the first run's end and only write
END = 20              # the restarted run's endTime
INTERVAL = 4          # ...and its writeInterval
CONTROL = 'BRAE_CONTROL_WRITE_INDEX_FROM_RESTART'


def restart_control(case):
    """the controlDict changed for the restart: endTime END, writeInterval INTERVAL (startFrom latestTime stays)"""
    f = os.path.join(case, 'system', 'controlDict')
    s = open(f).read()
    s, n1 = re.subn(r'(?m)^endTime\s+[^;]*;', 'endTime %d;' % END, s)
    s, n2 = re.subn(r'(?m)^writeInterval\s+[^;]*;', 'writeInterval %d;' % INTERVAL, s)
    if n1 != 1 or n2 != 1:
        raise SystemExit('write_index_restart: %s has no single endTime and writeInterval' % f)
    open(f, 'w').write(s)


def written(case, after):
    """{time name: uniform/time index or None} of the numeric time directories past `after`"""
    out = {}
    for d in os.listdir(case):
        try:
            t = float(d)
        except ValueError:
            continue
        if t <= after:
            continue
        out[d] = uniform_index(os.path.join(case, d))
    return out


def uniform_index(time_dir):
    f = os.path.join(time_dir, 'uniform', 'time')
    if not os.path.exists(f):
        return None
    m = re.search(r'(?m)^\s*index\s+(\d+)\s*;', open(f).read())
    return int(m.group(1)) if m else None


def order(d):
    return sorted(d, key=float)


def run_solver(W, solver, premise_only):
    say = row_gate.say
    fx = fixtures.FIXTURES[rows.FIXTURE['ras'][solver]]
    base = fixtures.base_fields(fx)
    arm = rows.arm('cadence', 'U', None, [], [])
    tag = solver
    print('-- %s on fixture %s: 0 to %d writing %d, then restarted to %d under writeInterval %d'
          % (solver, rows.FIXTURE['ras'][solver], FIRST, FIRST, END, INTERVAL))
    of, m1 = row_gate.stage(W, solver + '_of', fx, base, arm, {}, FIRST, [FIRST], 1)
    say('%s: OpenFOAM meshes the case' % tag, m1)
    if not m1:
        return
    ok = row_gate.foam(of, fx['app'], log=tag + ' OpenFOAM to %d' % FIRST)
    restart_control(of)
    ok = ok and row_gate.foam(of, fx['app'], log=tag + ' OpenFOAM restart')
    say('%s: OpenFOAM runs to %d and restarts to %d' % (tag, FIRST, END), ok)
    if not ok:
        return
    w_of = written(of, FIRST)
    expect = [str(i) for i in range(FIRST + 1, END + 1) if i % INTERVAL == 0]
    say('%s: PREMISE OpenFOAM wrote the absolute index\'s times, each its own index in uniform/time' % tag,
        order(w_of) == expect and all(w_of[t] == int(t) for t in w_of),
        'MEASURED %s (indices %s); from the restart would be %s'
        % (order(w_of), [w_of[t] for t in order(w_of)],
           [str(FIRST + i) for i in range(1, END - FIRST + 1) if i % INTERVAL == 0]))
    if premise_only:
        return
    br, m2 = row_gate.stage(W, solver + '_brae', fx, base, arm, {}, FIRST, [FIRST], 1)
    ok = m2 and row_gate.brae(br, tag + ' brae to %d' % FIRST)
    say('%s: brae runs to %d' % (tag, FIRST), ok)
    if not ok:
        return
    i10 = uniform_index(os.path.join(br, str(FIRST)))
    say('%s: WRITE brae wrote %d/uniform/time with index %d' % (tag, FIRST, FIRST), i10 == FIRST,
        'MEASURED %s' % i10)
    ctl = os.path.join(W, solver + '_brae_control')
    shutil.copytree(br, ctl)
    restart_control(br)
    restart_control(ctl)
    ok = row_gate.brae(br, tag + ' brae restart')
    say('%s: brae restarts from its own write to %d' % (tag, END), ok)
    if ok:
        w_br = written(br, FIRST)
        say('%s: GATE brae wrote OpenFOAM\'s time directories, each with OpenFOAM\'s index' % tag,
            order(w_br) == order(w_of) and all(w_br[t] == w_of[t] for t in w_of),
            'MEASURED %s (indices %s)' % (order(w_br), [w_br[t] for t in order(w_br)]))
    os.environ[CONTROL] = '1'
    try:
        okc = row_gate.brae(ctl, tag + ' brae restart, ' + CONTROL)
    finally:
        del os.environ[CONTROL]
    w_c = written(ctl, FIRST) if okc else {}
    say('%s: CONTROL brae counting from the restart (%s) does not write OpenFOAM\'s' % (tag, CONTROL),
        okc and order(w_c) != order(w_of), 'MEASURED %s' % order(w_c))


def main():
    args = sys.argv[1:]
    premise_only = args[:1] == ['--premise']
    if premise_only:
        args = args[1:]
    solvers = args or ['simpleFoam', 'rhoSimpleFoam']
    if not premise_only and not os.access(row_gate.BRAE, os.X_OK):
        print('SKIP: no brae at %s' % row_gate.BRAE)
        return 77
    if not os.path.exists(row_gate.OFBASHRC):
        print('SKIP: real OpenFOAM not available')
        return 77
    W = tempfile.mkdtemp(prefix='write_index_restart_')
    for solver in solvers:
        run_solver(W, solver, premise_only)
    print('write_index_restart: %d failures' % row_gate.failures)
    if os.environ.get('BRAE_KEEP') is None:
        shutil.rmtree(W, ignore_errors=True)
    else:
        print('kept %s' % W)
    return 1 if row_gate.failures else 0


if __name__ == '__main__':
    sys.exit(main())
