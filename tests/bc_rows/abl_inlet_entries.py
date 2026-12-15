#!/usr/bin/env python3
"""atmBoundaryLayerInlet*'s required entries in brae's reader, on the bc_rows atmBoundaryLayerInletVelocity row's own cases,
against serial OpenFOAM v2412.

    abl_inlet_entries.py [solver ...]     simpleFoam pimpleFoam rhoSimpleFoam interFoam when none is named

atmBoundaryLayer's dictionary constructor reads flowDir, zDir, Uref, Zref (Function1::New) and z0, d (PatchFunction1::New)
with no default (atmBoundaryLayer.C:75-80), so OpenFOAM stops at the read when one is missing. brae's reader stood in 0.1
for z0, 0 for d, Uref and Zref, (1 0 0) for flowDir and (0 0 1) for zDir (foam_field_reader.cuh).

Per solver and per entry:
  PREMISE   the row's U_inlet arm with the entry left out of every atmBoundaryLayerInlet* entry: OpenFOAM stops, and its
            log names the entry.
  REFUSAL   brae stops, and its log names the condition and the entry.
Per solver:
  CONTROL   the row's own arm, every entry present, runs in brae, so each refusal is the missing entry's.

Fail-proof (run by hand, it must turn every REFUSAL red): BRAE_CONTROL_ABL_ENTRY_DEFAULTS=1 (the reader's defaults).

Exit 0 when every assertion passes, 1 when one fails, 77 when brae or OpenFOAM is not available.
"""
import os
import re
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fixtures    # noqa: E402
import row_gate    # noqa: E402
import rows        # noqa: E402

ENTRIES = ['flowDir', 'zDir', 'Uref', 'Zref', 'z0', 'd']

failures = 0


def say(what, ok, figure=''):
    global failures
    print('  %-86s %s%s' % (what, 'ok' if ok else 'FAIL', ('  ' + figure) if figure else ''), flush=True)
    if not ok:
        failures += 1


def log_text(case, name):
    p = os.path.join(case, name)
    return open(p, errors='replace').read() if os.path.exists(p) else ''


def without(entry_text, key):
    """the entry with `key <value>;` removed, when it is an atmBoundaryLayerInlet* entry"""
    if 'atmBoundaryLayerInlet' not in entry_text:
        return entry_text
    return re.sub(r'(?<![A-Za-z0-9_])%s\s+[^;]*;\s*' % re.escape(key), '', entry_text)


def has_key(entry_text, key):
    return re.search(r'(?<![A-Za-z0-9_])%s\s' % re.escape(key), entry_text) is not None


def run(solver, W):
    rid = rows.row_id(solver, 'atmBoundaryLayerInletVelocity')
    spec = rows.spec(rid)
    fx = fixtures.FIXTURES[spec['fixture']]
    base = fixtures.base_fields(fx)
    dt = fixtures.time_step(fx) if fx['transient'] else 1
    print('== %s: atmBoundaryLayerInlet* entries on fixture %s (%s)' % (solver, spec['fixture'], fx['app']))
    full = spec['arms'][0]
    A = os.path.join(W, solver)
    os.makedirs(A, exist_ok=True)
    ctl_case, ok = row_gate.stage(A, 'brae_control', fx, base, full, spec, 1, [1], dt)
    say('%s: CONTROL OpenFOAM meshes the row\'s own case' % solver, ok)
    if ok:
        say('%s: CONTROL brae runs the row\'s own case, every entry present' % solver,
            row_gate.brae(ctl_case, solver + ' brae with every entry'))
    for key in ENTRIES:
        cut = dict(full, edits=[(f, p, without(e, key)) for f, p, e in full['edits']])
        abl = [e for _, _, e in full['edits'] if 'atmBoundaryLayerInlet' in e]
        gone = [e for _, _, e in cut['edits'] if 'atmBoundaryLayerInlet' in e]
        staged_ok = bool(abl) and all(has_key(e, key) for e in abl) and not any(has_key(e, key) for e in gone)
        say('%s: %s: the staged arm drops it from every atmBoundaryLayerInlet* entry' % (solver, key), staged_ok)
        if not staged_ok:
            continue
        of_case, m1 = row_gate.stage(A, 'of_no_' + key, fx, base, cut, spec, 1, [1], dt)
        br_case, m2 = row_gate.stage(A, 'brae_no_' + key, fx, base, cut, spec, 1, [1], dt)
        if not (m1 and m2):
            say('%s: %s: OpenFOAM meshes the cases' % (solver, key), False)
            continue
        ok_of = row_gate.foam(of_case, fx['app'], log='%s OpenFOAM without %s' % (solver, key))
        # the case's own path is left out of the search, so a directory name cannot stand in for the message
        of_log = log_text(of_case, fx['app'] + '.log').replace(of_case, '')
        said = [l.strip() for l in of_log.splitlines() if re.search(r'(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])' % key, l)
                and ('entry' in l.lower() or 'keyword' in l.lower())]
        say('%s: %s: PREMISE OpenFOAM stops on the entries without it' % (solver, key), not ok_of and bool(said),
            'SAID %s' % (said[0][:120] if said else 'nothing about %s' % key))
        ok_br = row_gate.brae(br_case, '%s brae without %s' % (solver, key))
        br_log = log_text(br_case, 'brae.log').replace(br_case, '')
        named = [l.strip() for l in br_log.splitlines()
                 if 'atmBoundaryLayerInlet' in l and ('`%s`' % key) in l and 'requires' in l]
        say('%s: %s: REFUSAL brae stops and names the condition and the entry' % (solver, key),
            not ok_br and bool(named), 'SAID %s' % (named[0][:160] if named else 'no named refusal'))


def main():
    solvers = sys.argv[1:] or ['simpleFoam', 'pimpleFoam', 'rhoSimpleFoam', 'interFoam']
    if not os.access(row_gate.BRAE, os.X_OK):
        print('SKIP: no brae at %s' % row_gate.BRAE)
        return 77
    if not os.path.exists(row_gate.OFBASHRC):
        print('SKIP: real OpenFOAM not available')
        return 77
    keep = os.environ.get('KEEP_W')
    W = keep or tempfile.mkdtemp(prefix='abl_inlet_entries_')
    for s in solvers:
        run(s, W)
    print('abl_inlet_entries: %d failures' % failures)
    if not keep:
        shutil.rmtree(W, ignore_errors=True)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
