#!/usr/bin/env python3
"""pimpleFoam's correctPhi solves pcorr and pcorrFinal with PCG and the diagonal preconditioner (Jacobi-PCG) whatever
solver the entry names, and says so.

WHAT IT HOLDS. CorrectPhi solves pcorr.select(finalNonOrthogonalIter()) with the solver its entry names (CorrectPhi.C:
97-117). brae runs Jacobi-PCG on every pass, to the entry's tolerance, relTol, maxIter and minIter. At a loose tolerance
two solvers stop at different iterates, so an entry that names anything but PCG with diagonal gets
    brae NOTICE [approximated] solvers/<entry> solver: case asks '<solver>' ...
on the pass that solves it, and the dict audit no longer calls the entry's solver, preconditioner or smoother unread.
Every arm is the bc_rows moving channel (tests/bc_rows: rows_norm.moving_channel, the pimple_lam fixture), 20 steps.

ARMS:
  G  pcorrFinal on GAMG with GaussSeidel at tolerance 0.02 (movingCone's and wingMotion2D_pimpleFoam's entry):
     PREMISE OpenFOAM's GAMG and its PCG with diagonal differ by more than 1e-5; GATE brae within 1e-8 of OpenFOAM's PCG
     with diagonal, what the notice says it runs; NOTICE names pcorrFinal, GAMG and GaussSeidel, nothing unread
  D  pcorrFinal on PCG with DIC: the notice names DIC
  P  pcorrFinal on PCG with diagonal: no pcorr notice
  N  nNonOrthogonalCorrectors 1, pcorr on GAMG, pcorrFinal on PCG with diagonal: the notice names pcorr only
  Z  nNonOrthogonalCorrectors 0, pcorr on GAMG: no notice, as no pass solves pcorr
  C  G's case under BRAE_CONTROL_PCORR_SOLVER_UNANNOUNCED=1 (the entries not read, as before): brae says the control is
     injected and prints no notice, which the NOTICE assertion above would catch

Exit 0 when every assertion holds, 1 when one fails, 77 when brae or OpenFOAM is not available.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'bc_rows'))
sys.path.insert(0, HERE)
import fixtures    # noqa: E402
import row_gate    # noqa: E402
import rows        # noqa: E402
import rows_norm   # noqa: E402

ROW = 'pimpleFoam/solverNorm-pcorr-iterating'
CONTROL = 'BRAE_CONTROL_PCORR_SOLVER_UNANNOUNCED'
TOL = 0.02
GAMG = 'solver GAMG; smoother GaussSeidel; tolerance %g; relTol 0; maxIter 1000;' % TOL
PCG_DIAGONAL = 'solver PCG; preconditioner diagonal; tolerance %g; relTol 0; maxIter 1000;' % TOL
PCG_DIC = 'solver PCG; preconditioner DIC; tolerance %g; relTol 0; maxIter 1000;' % TOL
ASKS = r"brae NOTICE \[approximated\] solvers/%s solver: case asks %s; correctPhi solves pcorr with PCG preconditioned " \
       r"with diagonal \(Jacobi-PCG\)"
ANY = r'brae NOTICE \[approximated\] solvers/%s solver:'
UNREAD = r'brae NOTICE \[unread\]\s+solvers/%s/(solver|preconditioner|smoother)\s*$'

failures = 0


def say(what, ok, figure=''):
    global failures
    print('  %-96s %s%s' % (what, 'ok' if ok else 'FAIL', ('  ' + figure) if figure else ''), flush=True)
    if not ok:
        failures += 1


def run_brae(case, control=False):
    script = 'source "%s" > /dev/null 2>&1; cd "%s" && "%s" -case . > brae.log 2>&1' % (
        row_gate.OFBASHRC, case, row_gate.BRAE)
    env = {k: v for k, v in os.environ.items() if k not in rows.CASE_SOLVER_VARS}
    if control:
        env[CONTROL] = '1'
    r = subprocess.run(['bash', '-c', script], stdin=subprocess.DEVNULL, env=env)
    return r.returncode == 0, open(os.path.join(case, 'brae.log'), errors='replace').read()


def found(pattern, text):
    return re.search(pattern, text, re.M) is not None


def main():
    if not os.access(row_gate.BRAE, os.X_OK):
        print('SKIP: no brae at %s' % row_gate.BRAE)
        return 77
    if not os.path.exists(row_gate.OFBASHRC):
        print('SKIP: real OpenFOAM not available')
        return 77
    spec = rows.spec(ROW)
    fx = fixtures.FIXTURES[spec['fixture']]
    steps = int(spec['steps'])
    dt = fixtures.time_step(fx)
    base = fixtures.base_fields(fx)
    names = spec.get('compare') or sorted(base.keys())
    if spec.get('point_fields'):
        import point_fields
        point_fields.install()
    wall, _, solution = rows_norm.moving_channel(fx, base)
    t_end = row_gate.time_name(fx, steps, dt)
    keep = os.environ.get('KEEP_W')
    W = keep or tempfile.mkdtemp(prefix='pcorr_notice_')
    if keep:
        shutil.rmtree(W, ignore_errors=True)
        os.makedirs(W)

    def case(name, entries, non_orth=False):
        v = rows_norm.add_entries(solution, entries)
        if non_orth:
            v = rows_norm.non_orth_one(v)
        arm = dict(wall, system=dict(wall['system'], fvSolution=v))
        c, ok = row_gate.stage(W, name, fx, base, arm, spec, steps, [steps], dt)
        say('%s: OpenFOAM meshes the case' % name, ok)
        return c if ok else None

    print('== pcorr_solver_notice: %s fixture %s, %d steps' % (ROW, spec['fixture'], steps), flush=True)

    # G: GAMG pcorrFinal against OpenFOAM's GAMG and OpenFOAM's PCG with diagonal
    of_gamg = case('G_of_gamg', [('pcorrFinal', GAMG)])
    of_pcg = case('G_of_pcg', [('pcorrFinal', PCG_DIAGONAL)])
    ours = case('G_brae', [('pcorrFinal', GAMG)])
    if of_gamg and of_pcg and ours:
        ok1 = row_gate.foam(of_gamg, fx['app'], log='G OpenFOAM GAMG')
        ok2 = row_gate.foam(of_pcg, fx['app'], log='G OpenFOAM PCG diagonal')
        say('G: OpenFOAM runs both entries to step %d' % steps, ok1 and ok2)
        ran, text = run_brae(ours)
        say('G: brae runs the case to step %d' % steps, ran)
        if ok1 and ok2:
            d, where, _ = row_gate.compare(os.path.join(of_gamg, t_end), os.path.join(of_pcg, t_end), names)
            say('G: PREMISE OpenFOAM\'s GAMG and PCG with diagonal differ (> %g)' % (row_gate.CONTROL_FACTOR * row_gate.BOUND),
                d > row_gate.CONTROL_FACTOR * row_gate.BOUND, 'MEASURED %.3e (%s)' % (d, where))
        if ok1 and ok2 and ran:
            d, where, _ = row_gate.compare(os.path.join(ours, t_end), os.path.join(of_pcg, t_end), names)
            say('G: GATE brae within %g of OpenFOAM\'s PCG with diagonal' % row_gate.BOUND, d <= row_gate.BOUND,
                'MEASURED %.3e (%s)' % (d, where))
            dg, wg, _ = row_gate.compare(os.path.join(ours, t_end), os.path.join(of_gamg, t_end), names)
            print('  G: brae against OpenFOAM\'s GAMG, what the notice announces: %.3e (%s)' % (dg, wg), flush=True)
        say('G: NOTICE names pcorrFinal, GAMG and GaussSeidel',
            found(ASKS % ('pcorrFinal', "'GAMG' with smoother 'GaussSeidel'"), text))
        say('G: the dict audit lists none of pcorrFinal\'s solver, preconditioner, smoother', not found(UNREAD % 'pcorrFinal', text))

    # D: PCG with DIC
    c = case('D_brae', [('pcorrFinal', PCG_DIC)])
    if c:
        ran, text = run_brae(c)
        say('D: brae runs the case to step %d' % steps, ran)
        say('D: NOTICE names pcorrFinal, PCG and DIC', found(ASKS % ('pcorrFinal', "'PCG' with preconditioner 'DIC'"), text))

    # P: PCG with diagonal, what brae runs
    c = case('P_brae', [('pcorrFinal', PCG_DIAGONAL)])
    if c:
        ran, text = run_brae(c)
        say('P: brae runs the case to step %d' % steps, ran)
        say('P: no pcorr notice on PCG with diagonal', not found(ANY % 'pcorrFinal', text) and not found(ANY % 'pcorr', text))
        say('P: the dict audit lists none of pcorrFinal\'s solver, preconditioner', not found(UNREAD % 'pcorrFinal', text))

    # N: one non-orthogonal corrector, pcorr's pass on GAMG
    c = case('N_brae', [('pcorr', GAMG), ('pcorrFinal', PCG_DIAGONAL)], non_orth=True)
    if c:
        ran, text = run_brae(c)
        say('N: brae runs the case to step %d' % steps, ran)
        say('N: NOTICE names pcorr, GAMG and GaussSeidel', found(ASKS % ('pcorr', "'GAMG' with smoother 'GaussSeidel'"), text))
        say('N: no notice on pcorrFinal (PCG with diagonal)', not found(ANY % 'pcorrFinal', text))

    # Z: no non-orthogonal corrector, so no pass solves pcorr
    c = case('Z_brae', [('pcorr', GAMG), ('pcorrFinal', PCG_DIAGONAL)])
    if c:
        ran, text = run_brae(c)
        say('Z: brae runs the case to step %d' % steps, ran)
        say('Z: no notice on pcorr, which no pass solves', not found(ANY % 'pcorr', text))

    # C: the control on G's case
    c = case('C_brae', [('pcorrFinal', GAMG)])
    if c:
        ran, text = run_brae(c, control=True)
        say('C: brae runs the case under %s=1' % CONTROL, ran)
        say('C: CONTROL %s INJECTED, and no notice for the assertion above to find' % CONTROL,
            ('CONTROL %s INJECTED' % CONTROL) in text and not found(ANY % 'pcorrFinal', text))

    print('pcorr_solver_notice: %d failures' % failures)
    if not keep:
        shutil.rmtree(W, ignore_errors=True)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
