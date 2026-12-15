#!/usr/bin/env python3
"""SIMPLE/momentumPredictor in brae's steady drivers, on the bc_rows fixtures (tests/bc_rows/fixtures.py), against serial
OpenFOAM v2412, on the default path (`brae -case`).

OpenFOAM reads the switch in solutionControl::read (solutionControl.C:48-49, getOrDefault true, a Switch). simpleFoam's
UEqn.H:13-24 assembles and relaxes UEqn either way and solves it only `if (simple.momentumPredictor())`; rhoSimpleFoam's
UEqn.H:19 solves it whatever the switch says. brae's simpleFoam driver never read the entry: `momentumPredictor no`
printed `[unread] SIMPLE/momentumPredictor` and the predictor was solved anyway.

    simple_momentum_predictor_vs_openfoam.py

simpleFoam (fixture `simple`, kOmegaSST, 20 iterations), `momentumPredictor no`:
  premise    OpenFOAM with `no` differs from OpenFOAM with `yes` by more than CONTROL_FACTOR times the bound
  gate       brae with `no` within the bound of OpenFOAM with `no`, every field and patch
  control    brae with `no` more than CONTROL_FACTOR times the bound from OpenFOAM with `yes`
  unread     brae's log does not list SIMPLE/momentumPredictor as unread
  fail-proof brae with `no` under BRAE_CONTROL_SIMPLE_MOMENTUM_PREDICTOR_ALWAYS=1 (the predictor solved, as before) is
             NOT within the bound of OpenFOAM with `no`: the gate above can fail
  spelling   brae with `off` (another Switch word for false, Switch.C names) within the bound of OpenFOAM with `no`
  refusal    `momentumPredictor maybe`: OpenFOAM stops at the read (premise); brae stops and says `Unknown switch maybe`
rhoSimpleFoam (fixture `rho`, kOmegaSST, 20 iterations), `momentumPredictor no`:
  premise    OpenFOAM with `no` is OpenFOAM with `yes` (within the bound): its UEqn.H solves either way
  gate       brae with `no` within the bound of OpenFOAM with `no`, and brae's log does not list the entry as unread

Exit 0 when every assertion passes, 1 when one fails, 77 when brae or OpenFOAM is not available.
"""
import os
import re
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'bc_rows'))
import fixtures    # noqa: E402
import row_gate    # noqa: E402
import rows        # noqa: E402

STEPS = 20
BOUND = row_gate.BOUND
CONTROL_FACTOR = row_gate.CONTROL_FACTOR
FAIL_PROOF_VAR = 'BRAE_CONTROL_SIMPLE_MOMENTUM_PREDICTOR_ALWAYS'

failures = 0


def say(what, ok, figure=''):
    global failures
    print('  %-86s %s%s' % (what, 'ok' if ok else 'FAIL', ('  ' + figure) if figure else ''), flush=True)
    if not ok:
        failures += 1


def fv_solution(fx, word):
    """the fixture's own fvSolution with `momentumPredictor <word>;` first in its SIMPLE dictionary"""
    text = fixtures.solution(fx, None)
    out, n = re.subn(r'\bSIMPLE \{ ', 'SIMPLE { momentumPredictor %s; ' % word, text)
    if n != 1:
        raise SystemExit('the fixture\'s fvSolution has %d SIMPLE dictionaries, not one' % n)
    return out


def staged(W, name, fx, base, word):
    a = rows.arm(name, 'U', None, [], [])
    a['system'] = {'fvSolution': fv_solution(fx, word)}
    case, ok = row_gate.stage(W, name, fx, base, a, {}, STEPS, [STEPS], 1)
    return case, ok


def unread(case):
    p = os.path.join(case, 'brae.log')
    text = open(p, errors='replace').read() if os.path.exists(p) else ''
    return [l for l in text.splitlines() if '[unread]' in l and 'momentumPredictor' in l]


def brae_run(case, log, fail_proof=False):
    if fail_proof:
        os.environ[FAIL_PROOF_VAR] = '1'
    try:
        return row_gate.brae(case, log)
    finally:
        os.environ.pop(FAIL_PROOF_VAR, None)


def simple(W):
    fx = fixtures.FIXTURES['simple']
    base = fixtures.base_fields(fx)
    names = sorted(base.keys())
    end = str(STEPS)
    print('== simpleFoam: SIMPLE/momentumPredictor on fixture simple, %d iterations, bound %g' % (STEPS, BOUND))
    A = os.path.join(W, 'simpleFoam')
    os.makedirs(A, exist_ok=True)
    of_no, m1 = staged(A, 'of_no', fx, base, 'no')
    of_yes, m2 = staged(A, 'of_yes', fx, base, 'yes')
    br_no, m3 = staged(A, 'brae_no', fx, base, 'no')
    br_fp, m4 = staged(A, 'brae_no_failproof', fx, base, 'no')
    br_off, m5 = staged(A, 'brae_off', fx, base, 'off')
    of_bad, m6 = staged(A, 'of_maybe', fx, base, 'maybe')
    br_bad, m7 = staged(A, 'brae_maybe', fx, base, 'maybe')
    say('simpleFoam: OpenFOAM meshes the cases', m1 and m2 and m3 and m4 and m5 and m6 and m7)
    if not (m1 and m2 and m3 and m4 and m5 and m6 and m7):
        return
    ok_no = row_gate.foam(of_no, fx['app'], log='simpleFoam OpenFOAM no')
    ok_yes = row_gate.foam(of_yes, fx['app'], log='simpleFoam OpenFOAM yes')
    say('simpleFoam: OpenFOAM runs `no` and `yes` to iteration %d' % STEPS, ok_no and ok_yes)
    if not (ok_no and ok_yes):
        return
    d, where, _ = row_gate.compare(os.path.join(of_yes, end), os.path.join(of_no, end), names)
    say('simpleFoam: PREMISE OpenFOAM tells `no` from `yes` (> %g)' % (CONTROL_FACTOR * BOUND),
        d > CONTROL_FACTOR * BOUND, 'MEASURED %.3e (%s)' % (d, where))
    if row_gate.brae(br_no, 'simpleFoam brae no'):
        d, where, _ = row_gate.compare(os.path.join(br_no, end), os.path.join(of_no, end), names)
        say('simpleFoam: GATE brae `no` within the bound of OpenFOAM `no`, every field and patch', d <= BOUND,
            'MEASURED %.3e (%s)' % (d, where))
        d, where, _ = row_gate.compare(os.path.join(br_no, end), os.path.join(of_yes, end), names)
        say('simpleFoam: CONTROL brae `no` is not OpenFOAM `yes` (> %g from it)' % (CONTROL_FACTOR * BOUND),
            d > CONTROL_FACTOR * BOUND, 'MEASURED %.3e (%s)' % (d, where))
        said = unread(br_no)
        say('simpleFoam: brae reads the entry (no `[unread]` line names it)', not said,
            said[0].strip() if said else '')
    else:
        say('simpleFoam: brae runs `no` to iteration %d' % STEPS, False)
    if brae_run(br_fp, 'simpleFoam brae no, fail-proof', fail_proof=True):
        d, where, _ = row_gate.compare(os.path.join(br_fp, end), os.path.join(of_no, end), names)
        say('simpleFoam: FAIL-PROOF under %s=1 brae is NOT within the bound of OpenFOAM `no`' % FAIL_PROOF_VAR,
            d > BOUND, 'MEASURED %.3e (%s)' % (d, where))
    else:
        say('simpleFoam: brae runs the fail-proof case', False)
    if row_gate.brae(br_off, 'simpleFoam brae off'):
        d, where, _ = row_gate.compare(os.path.join(br_off, end), os.path.join(of_no, end), names)
        say('simpleFoam: SPELLING brae `off` within the bound of OpenFOAM `no`', d <= BOUND,
            'MEASURED %.3e (%s)' % (d, where))
    else:
        say('simpleFoam: brae runs `off` to iteration %d' % STEPS, False)
    ok_of = row_gate.foam(of_bad, fx['app'], log='simpleFoam OpenFOAM maybe (expected to stop)')
    # the case's own path is left out of the search, so a directory name cannot stand in for the message
    of_log = open(os.path.join(of_bad, fx['app'] + '.log'), errors='replace').read().replace(of_bad, '')
    said = [l.strip() for l in of_log.splitlines() if 'found maybe' in l]
    say('simpleFoam: PREMISE OpenFOAM stops on `momentumPredictor maybe`', not ok_of and bool(said),
        'SAID %s' % (said[0][:120] if said else 'nothing about it'))
    ok_br = row_gate.brae(br_bad, 'simpleFoam brae maybe (expected to stop)')
    br_log = open(os.path.join(br_bad, 'brae.log'), errors='replace').read().replace(br_bad, '')
    named = [l.strip() for l in br_log.splitlines() if 'Unknown switch maybe' in l]
    say('simpleFoam: REFUSAL brae stops and says `Unknown switch maybe`', not ok_br and bool(named),
        'SAID %s' % (named[0][:160] if named else 'no named refusal'))


def rho(W):
    fx = fixtures.FIXTURES['rho']
    base = fixtures.base_fields(fx)
    names = sorted(base.keys())
    end = str(STEPS)
    print('== rhoSimpleFoam: SIMPLE/momentumPredictor on fixture rho, %d iterations, bound %g' % (STEPS, BOUND))
    A = os.path.join(W, 'rhoSimpleFoam')
    os.makedirs(A, exist_ok=True)
    of_no, m1 = staged(A, 'of_no', fx, base, 'no')
    of_yes, m2 = staged(A, 'of_yes', fx, base, 'yes')
    br_no, m3 = staged(A, 'brae_no', fx, base, 'no')
    say('rhoSimpleFoam: OpenFOAM meshes the cases', m1 and m2 and m3)
    if not (m1 and m2 and m3):
        return
    ok_no = row_gate.foam(of_no, fx['app'], log='rhoSimpleFoam OpenFOAM no')
    ok_yes = row_gate.foam(of_yes, fx['app'], log='rhoSimpleFoam OpenFOAM yes')
    say('rhoSimpleFoam: OpenFOAM runs `no` and `yes` to iteration %d' % STEPS, ok_no and ok_yes)
    if not (ok_no and ok_yes):
        return
    d, where, _ = row_gate.compare(os.path.join(of_yes, end), os.path.join(of_no, end), names)
    say('rhoSimpleFoam: PREMISE OpenFOAM solves the predictor either way (`no` within the bound of `yes`)',
        d <= BOUND, 'MEASURED %.3e (%s)' % (d, where))
    if row_gate.brae(br_no, 'rhoSimpleFoam brae no'):
        d, where, _ = row_gate.compare(os.path.join(br_no, end), os.path.join(of_no, end), names)
        say('rhoSimpleFoam: GATE brae `no` within the bound of OpenFOAM `no`, every field and patch', d <= BOUND,
            'MEASURED %.3e (%s)' % (d, where))
        said = unread(br_no)
        say('rhoSimpleFoam: brae reads the entry (no `[unread]` line names it)', not said,
            said[0].strip() if said else '')
    else:
        say('rhoSimpleFoam: brae runs `no` to iteration %d' % STEPS, False)


def main():
    if not os.access(row_gate.BRAE, os.X_OK):
        print('SKIP: no brae at %s' % row_gate.BRAE)
        return 77
    if not os.path.exists(row_gate.OFBASHRC):
        print('SKIP: real OpenFOAM not available')
        return 77
    keep = os.environ.get('KEEP_W')
    W = keep or tempfile.mkdtemp(prefix='simple_momentum_predictor_')
    simple(W)
    rho(W)
    print('simple_momentum_predictor_vs_openfoam: %d failures' % failures)
    if not keep:
        shutil.rmtree(W, ignore_errors=True)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
