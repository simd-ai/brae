#!/usr/bin/env python3
"""`useImplicit true` where OpenFOAM v2412 stops on it: brae stops too, before any step, with OpenFOAM's message.

WHAT OPENFOAM DOES (frozen_bc_guard.cuh, refuseUseImplicit, has the source). A type whose constructor reads the flag
(fvPatchFieldBase.C:106-110) on a field a matrix solves:
  - U, a vector: fvMatrix<Type>::solveSegregated stops, "Implicit option is not allowed for type: vector"
    (fvMatrixSolve.C:116-120);
  - a scalar on a patch or wall polyPatch: the assembled solve (fvScalarMatrix.C:189-191) asks the polyPatch
    masterImplicit() (lduPrimitiveMeshAssemblyTemplates.C:58-60), and polyPatch's is NotImplemented
    (polyPatch.H:349-354): "Not implemented".
Each arm is a bc_rows fixture case (tests/bc_rows: the row named, its first arm) with `useImplicit true;` added to the
named entries, one arm per solver and field family.

EVERY ARM ASSERTS:
  premise  OpenFOAM stops on the case, with the arm's message in its log. Otherwise the arm's claim is not OpenFOAM's.
  stop     brae stops, naming the patch and `useImplicit true`, with the same message.
CONTROL, one arm per solver: BRAE_CONTROL_USE_IMPLICIT_IGNORED=1 (every entry read past, as brae did before it refused
any; the release f89a1ac1 ran pimpleFoam's turbulence arms so, to 1.7e-11 of OpenFOAM WITHOUT the flag, Arrhenius
6892426) runs the case to the end: the stop above is refuseUseImplicit's, not some other refusal the case trips. On
interFoam, whose writer refuses at the first write an entry it would have to write back, the control asserts the run
got past its start and stepped.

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
import fixtures   # noqa: E402
import row_gate   # noqa: E402
import rows       # noqa: E402

NOT_IMPLEMENTED = ('Not implemented', 'masterImplicit')
VECTOR = ('Implicit option is not allowed for type: vector',)

# label, row, [(field, patch)], OpenFOAM's message, control arm
ARMS = [
    ('simpleFoam_k_wall', 'simpleFoam/kqRWallFunction', [('k', 'top')], NOT_IMPLEMENTED, True),
    ('simpleFoam_k_inlet', 'simpleFoam/turbulentIntensityKineticEnergyInlet', [('k', 'inlet')], NOT_IMPLEMENTED,
     False),
    ('simpleFoam_p', 'simpleFoam/uniformDensityHydrostaticPressure', [('p', 'outlet')], NOT_IMPLEMENTED, False),
    ('simpleFoam_U', 'simpleFoam/freestream', [('U', 'top')], VECTOR, False),
    ('pimpleFoam_k_wall', 'pimpleFoam/kqRWallFunction', [('k', 'top')], NOT_IMPLEMENTED, True),
    ('pimpleFoam_epsilon_wall', 'pimpleFoam/epsilonWallFunction', [('epsilon', 'top')], NOT_IMPLEMENTED, False),
    ('pimpleFoam_omega_wall', 'pimpleFoam/omegaWallFunction', [('omega', 'top')], NOT_IMPLEMENTED, False),
    ('pimpleFoam_p', 'pimpleFoam/uniformDensityHydrostaticPressure', [('p', 'outlet')], NOT_IMPLEMENTED, False),
    ('pimpleFoam_U', 'pimpleFoam/freestream', [('U', 'top')], VECTOR, False),
    ('rhoSimpleFoam_k_wall', 'rhoSimpleFoam/kqRWallFunction', [('k', 'top')], NOT_IMPLEMENTED, True),
    ('rhoSimpleFoam_p', 'rhoSimpleFoam/uniformDensityHydrostaticPressure', [('p', 'outlet')], NOT_IMPLEMENTED, False),
    ('rhoSimpleFoam_U', 'rhoSimpleFoam/freestream', [('U', 'top')], VECTOR, False),
    ('rhoSimpleFoam_T_inlet', 'rhoSimpleFoam/totalTemperature', [('T', 'inlet')], NOT_IMPLEMENTED, False),
    ('rhoCentralFoam_k_wall', 'rhoCentralFoam/kqRWallFunction', [('k', 'top')], NOT_IMPLEMENTED, True),
    ('rhoCentralFoam_U', 'rhoCentralFoam/wallHeatTransfer', [('U', 'top')], VECTOR, False),
    ('rhoCentralFoam_T_inlet', 'rhoCentralFoam/inletOutletTotalTemperature', [('T', 'inlet')], NOT_IMPLEMENTED,
     False),
    ('interFoam_k_wall', 'interFoam/kqRWallFunction', [('k', 'bottom')], NOT_IMPLEMENTED, 'started'),
    ('interFoam_p_rgh', 'interFoam/prghPressure', [('p_rgh', 'outlet')], NOT_IMPLEMENTED, False),
    ('interFoam_alpha_inlet', 'interFoam/variableHeightFlowRate', [('alpha.water', 'inlet')], NOT_IMPLEMENTED, False),
]

failures = 0


def say(what, ok, figure=''):
    global failures
    print('  %-90s %s%s' % (what, 'ok' if ok else 'FAIL', ('  ' + figure) if figure else ''), flush=True)
    if not ok:
        failures += 1


def add_flag(case, field, patch):
    """`useImplicit true;` as the first entry of the patch's dictionary in 0/<field>; False when it is not there"""
    path = os.path.join(case, '0', field)
    if not os.path.exists(path):
        return False
    text = open(path).read()
    m = re.search(r'(\n\s*"?%s"?\s*\n\s*\{)' % re.escape(patch), text)
    if not m:
        return False
    open(path, 'w').write(text[:m.end()] + '\n        useImplicit true;' + text[m.end():])
    return True


def run_brae(case, control):
    script = 'source "%s" > /dev/null 2>&1; cd "%s" && "%s" -case . > brae.log 2>&1' % (
        row_gate.OFBASHRC, case, row_gate.BRAE)
    env = {k: v for k, v in os.environ.items() if k not in rows.CASE_SOLVER_VARS}
    if control:
        env['BRAE_CONTROL_USE_IMPLICIT_IGNORED'] = '1'
    r = subprocess.run(['bash', '-c', script], stdin=subprocess.DEVNULL, env=env)
    return r.returncode, open(os.path.join(case, 'brae.log'), errors='replace').read()


def has(text, message):
    return all(m in text for m in message)


def main():
    if not os.access(row_gate.BRAE, os.X_OK):
        print('SKIP: no brae at %s' % row_gate.BRAE)
        return 77
    if not os.path.exists(row_gate.OFBASHRC):
        print('SKIP: real OpenFOAM not available')
        return 77
    keep = os.environ.get('KEEP_W')
    W = keep or tempfile.mkdtemp(prefix='use_implicit_')
    for label, rid, where, message, control in ARMS:
        spec = rows.spec(rid)
        fx = fixtures.FIXTURES[spec['fixture']]
        steps = int(spec['steps'])
        dt = fixtures.time_step(fx) if fx['transient'] else 1
        base = fixtures.base_fields(fx)
        arm = spec['arms'][0]
        A = os.path.join(W, label)
        shutil.rmtree(A, ignore_errors=True)
        os.makedirs(A)
        print('-- %s: %s arm %s, useImplicit on %s' % (label, rid, arm['name'], where), flush=True)
        of, m = row_gate.stage(A, 'of', fx, base, arm, spec, steps, [steps], dt)
        flagged = m and all(add_flag(of, f, p) for f, p in where)
        say('%s: the case meshes and carries the flag' % label, flagged)
        if not flagged:
            continue
        ours = os.path.join(A, 'brae')
        shutil.copytree(of, ours)
        ok = row_gate.foam(of, fx['app'], log=label + ' OpenFOAM (expected to stop)')
        log = open(os.path.join(of, fx['app'] + '.log'), errors='replace').read()
        say('%s: PREMISE OpenFOAM stops on it, "%s"' % (label, message[0]), not ok and has(log, message))
        rc, text = run_brae(ours, False)
        named = [l for l in text.splitlines() if 'sets `useImplicit true`' in l and has(l, message)]
        patches = all(("patch '%s'" % p) in text for _, p in where[:1])
        say('%s: STOP brae stops with OpenFOAM\'s message, naming the patch' % label,
            rc != 0 and bool(named) and patches, named[0][:160] if named else 'exit %d' % rc)
        if control:
            ctl = os.path.join(A, 'brae_control')
            shutil.copytree(of, ctl, ignore=shutil.ignore_patterns('*.log', 'processor*'))
            for d in os.listdir(ctl):
                if re.fullmatch(r'[0-9.e+-]+', d) and d != '0':
                    shutil.rmtree(os.path.join(ctl, d))
            rc2, text2 = run_brae(ctl, True)
            t_end = row_gate.time_name(fx, steps, dt)
            if control == 'started':
                # interFoam's writer refuses, at the first write, an entry it would have to write back
                # (inter_writer_cpp.cu, baseEntries, InterWriter::write): the control asserts the run stepped to that
                # write, past every start-up check
                stepped = rc2 == 0 or 'this is a write time' in text2
                say('%s: CONTROL BRAE_CONTROL_USE_IMPLICIT_IGNORED=1 steps to its first write' % label,
                    stepped and 'sets `useImplicit true`' not in text2, 'exit %d' % rc2)
            else:
                say('%s: CONTROL BRAE_CONTROL_USE_IMPLICIT_IGNORED=1 runs the case to the end' % label,
                    rc2 == 0 and os.path.isdir(os.path.join(ctl, t_end)), 'exit %d' % rc2)
    print('use_implicit_vs_openfoam: %d failures' % failures)
    if not keep:
        shutil.rmtree(W, ignore_errors=True)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
