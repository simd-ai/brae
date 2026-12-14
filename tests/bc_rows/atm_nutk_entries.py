#!/usr/bin/env python3
"""atmNutkWallFunction's dictionary entries in brae's reader and writer, on the bc_rows atmNutkWallFunction row's own
cases, against serial OpenFOAM v2412 (SIM-107 phase 2, fix3 items 3 and 4).

    atm_nutk_entries.py [solver ...]     simpleFoam pimpleFoam rhoSimpleFoam interFoam when none is named

Per solver:
  z0 refusal   the row's nut_walls arm with z0 left out of every wall's entry. PREMISE: OpenFOAM stops at the read (z0 is
               PatchFunction1::New with no default, atmNutkWallFunctionFvPatchScalarField.C:161). REFUSAL: brae stops and
               names the condition and z0, where its reader ran a z0 of 0.1 before (foam_field_reader.cuh ablZ0).
               CONTROL: the same case with the row's z0 runs in brae, so the refusal is the missing entry's.
  boundNut     the row's walls with boundNut true, one step. ENTRIES: brae's written nut entry on the wall carries the
               same entries as OpenFOAM's, `value` aside: OpenFOAM writes `boundNut 1;` only when true (.C:115,
               writeEntryIfDifferent against false), then z0 through its PatchFunction1 (.C:117-120). With boundNut false
               neither writes it.

Fail-proofs (run by hand, each must turn its assertion red): BRAE_CONTROL_ATM_Z0_DEFAULT=1 (the reader's 0.1),
BRAE_CONTROL_ATM_BOUNDNUT_ALWAYS=1 (the writer's `boundNut true|false` after z0).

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

failures = 0


def say(what, ok, figure=''):
    global failures
    print('  %-86s %s%s' % (what, 'ok' if ok else 'FAIL', ('  ' + figure) if figure else ''), flush=True)
    if not ok:
        failures += 1


def patch_entries(path, patch):
    """the entries of one patch's dictionary in a written field, `value` left out: [(key, tokens)] in file order"""
    text = open(path, errors='replace').read()
    m = re.search(r'\n\s*%s\s*\n\s*\{(.*?)\n\s*\}' % re.escape(patch), text, re.S)
    if not m:
        return None
    out = []
    for line in m.group(1).split(';'):
        toks = line.split()
        if not toks or toks[0] == 'value' or toks[0].startswith('//'):
            continue
        out.append((toks[0], ' '.join(toks[1:])))
    return out


def log_text(case, name):
    p = os.path.join(case, name)
    return open(p, errors='replace').read() if os.path.exists(p) else ''


def run(solver, W):
    rid = rows.row_id(solver, 'atmNutkWallFunction')
    spec = rows.spec(rid)
    fx = fixtures.FIXTURES[spec['fixture']]
    base = fixtures.base_fields(fx)
    dt = fixtures.time_step(fx) if fx['transient'] else 1
    walls = rows.walls(fx)
    print('== %s: atmNutkWallFunction entries on fixture %s (%s)' % (solver, spec['fixture'], fx['app']))

    # z0 refusal: the row's own law-of-the-wall arm, z0 removed from every wall
    with_z0 = [a for a in spec['arms'] if a['name'] == 'nut_walls'][0]
    no_z0 = dict(with_z0, edits=[(f, p, re.sub(r'z0\s+[^;]*;\s*', '', e)) for f, p, e in with_z0['edits']])
    if any('z0' in e for _, _, e in no_z0['edits']) or not any('z0' in e for _, _, e in with_z0['edits']):
        say('%s: the staged arm drops z0 from the row\'s entries' % solver, False)
        return
    A = os.path.join(W, solver)
    os.makedirs(A, exist_ok=True)
    of_case, m1 = row_gate.stage(A, 'of_missing', fx, base, no_z0, spec, 1, [1], dt)
    br_case, m2 = row_gate.stage(A, 'brae_missing', fx, base, no_z0, spec, 1, [1], dt)
    ctl_case, m3 = row_gate.stage(A, 'brae_control', fx, base, with_z0, spec, 1, [1], dt)
    say('%s: OpenFOAM meshes the cases' % solver, m1 and m2 and m3)
    if not (m1 and m2 and m3):
        return
    ok_of = row_gate.foam(of_case, fx['app'], log=solver + ' OpenFOAM without z0')
    # the case's own path is left out of the search, so a directory name cannot stand in for the message
    of_log = log_text(of_case, fx['app'] + '.log').replace(of_case, '')
    said = [l.strip() for l in of_log.splitlines() if re.search(r'\bz0\b', l)]
    say('%s: PREMISE OpenFOAM stops on the entry without z0' % solver, not ok_of and bool(said),
        'SAID %s' % (said[0][:120] if said else 'nothing about z0'))
    ok_br = row_gate.brae(br_case, solver + ' brae without z0')
    br_log = log_text(br_case, 'brae.log').replace(br_case, '')
    named = [l.strip() for l in br_log.splitlines() if 'atmNutkWallFunction' in l and '`z0`' in l and 'requires' in l]
    say('%s: REFUSAL brae stops and names atmNutkWallFunction and z0' % solver, not ok_br and bool(named),
        'SAID %s' % (named[0][:160] if named else 'no named refusal'))
    say('%s: CONTROL brae runs the same case with the row\'s z0' % solver,
        row_gate.brae(ctl_case, solver + ' brae with z0'))

    # boundNut as OpenFOAM writes it, true and false
    for flag in ('true', 'false'):
        entry = 'type atmNutkWallFunction; z0 uniform 0.01; boundNut %s; value uniform 0;' % flag
        a = rows.arm('bound_nut_' + flag, 'nut', walls[0], [('nut', p, entry) for p in walls], [])
        oc, n1 = row_gate.stage(A, 'of_bn_' + flag, fx, base, a, spec, 1, [1], dt)
        bc, n2 = row_gate.stage(A, 'brae_bn_' + flag, fx, base, a, spec, 1, [1], dt)
        ok1 = n1 and row_gate.foam(oc, fx['app'], log=solver + ' OpenFOAM boundNut ' + flag)
        ok2 = n2 and row_gate.brae(bc, solver + ' brae boundNut ' + flag)
        say('%s: boundNut %s: both codes run one step' % (solver, flag), ok1 and ok2)
        if not (ok1 and ok2):
            continue
        t1 = row_gate.time_name(fx, 1, dt)
        eo = patch_entries(os.path.join(oc, t1, 'nut'), walls[0])
        eb = patch_entries(os.path.join(bc, t1, 'nut'), walls[0])
        say('%s: boundNut %s: ENTRIES brae writes the wall\'s entries as OpenFOAM does' % (solver, flag),
            eo is not None and eo == eb, 'OpenFOAM %s, brae %s' % (eo, eb))


def main():
    solvers = sys.argv[1:] or ['simpleFoam', 'pimpleFoam', 'rhoSimpleFoam', 'interFoam']
    if not os.access(row_gate.BRAE, os.X_OK):
        print('SKIP: no brae at %s' % row_gate.BRAE)
        return 77
    if not os.path.exists(row_gate.OFBASHRC):
        print('SKIP: real OpenFOAM not available')
        return 77
    keep = os.environ.get('KEEP_W')
    W = keep or tempfile.mkdtemp(prefix='atm_nutk_entries_')
    for s in solvers:
        run(s, W)
    print('atm_nutk_entries: %d failures' % failures)
    if not keep:
        shutil.rmtree(W, ignore_errors=True)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
