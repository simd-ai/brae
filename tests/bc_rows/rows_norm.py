"""Each solver entry's `norm` (unit norm). lduMatrix::solver reads it from the entry of the field it solves
(lduMatrixSolver.C:203): `none` divides the residual by 1 where `default` and `L1_scaled` divide it by the normFactor
(:246-264), so the entry's `tolerance`, the initial residual a solve reports and PIMPLE's residualControl all read the
unscaled sum of |b - A psi|. A name outside the three stops at the field's first solve (Enum.C:258-262).

Every arm writes `norm none` on one field's own entry; its wrong form is the same entry without it. The smoothSolver
fields solve loosely, which both codes do in OpenFOAM's sweep order on the fixture's 640 cells; p, solved by GAMG in
OpenFOAM and AMG-PCG in brae, acts through what the norm decides beside the solve: a tolerance under which the unscaled
residual never asks for an iteration, or PIMPLE's outer residualControl.

  solverNorm            U, k, omega (or epsilon) and, on rhoSimpleFoam, e, each loose with `norm none`; p at a
                        tolerance its unscaled initial residual is under at every solve. pimpleFoam: the Final entries
                        and p's (the first pressure corrector, pFinal tight), the base U entry over two outer
                        correctors, and residualControl on p over four outer correctors with its solves tight
  solverNorm-pFinal     (pimpleFoam) pFinal's entry, unsolved over 6 steps
  solverNorm-kEpsilon   epsilon's entry, on the kEpsilon fixture
  solverNorm-LM         (kOmegaSSTLM) ReThetat's and gammaInt's entries, 3 steps
  solverNorm-unknown    `norm bogus` on U, p and k: OpenFOAM stops at the field's solve, `Lookup:norm enumeration bogus is
                        not in enumeration`
  solverNorm-refused    interFoam's p_rghFinal, alpha, pcorr and kFinal, rhoCentralFoam's U, e and k: these solves
                        divide by the normFactor, so `norm none` is refused by name. OpenFOAM reads it and runs
  solverNorm-refused-motion, -velocityMotion, -P1
                        the same for the mesh-motion equation (cellDisplacement on interFoam's tank, cellMotionUy and
                        cellMotionU on the channel), at the solve that takes the entry, and for P1's G on rhoSimpleFoam

rows.py reads TYPES here (unit_types).
"""
import re

import fixtures
import rows
import rows_lm
import rows_point
import rows_radiation

SMOOTH = 'solver smoothSolver; smoother symGaussSeidel; nSweeps 1;'
GAMG = 'solver GAMG; smoother GaussSeidel;'
NONE = ' norm none;'


def add_entries(v, entries):
    """fvSolution `v` with `entries` ((key, body) each) appended to its solvers block"""
    i = v.index('solvers\n{\n')
    j = v.index('\n}\n', i)
    return v[:j] + ''.join('\n    %s { %s }' % e for e in entries) + v[j:]


def pimple_edit(v, head):
    if v.count(rows_lm.PIMPLE_ONE) != 1:
        raise SystemExit('rows_norm: the fixture\'s fvSolution has %d `%s`, not 1' % (v.count(rows_lm.PIMPLE_ONE),
                                                                                        rows_lm.PIMPLE_ONE))
    return v.replace(rows_lm.PIMPLE_ONE, head)


def norm_arm(name, field, fx, entries, edit=None, base=None):
    """`entries` ((key, body) each, a body's %s where `norm none;` goes) beside the fixture's; wrong: without it"""
    v = base if base is not None else fixtures.solution(fx, None)
    right = add_entries(v, [(k, b % NONE if '%s' in b else b) for k, b in entries])
    wrong = add_entries(v, [(k, b % '' if '%s' in b else b) for k, b in entries])
    if edit:
        right, wrong = edit(right), edit(wrong)
    a = rows.arm(name, field, None, [], [])
    a['system'] = {'fvSolution': right}
    a['wrong_system'] = {'fvSolution': wrong}
    return a


def loose(tol):
    return SMOOTH + ' tolerance %g; relTol 0; maxIter 1000;%%s' % tol


def unsolved(tol):
    """p on GAMG at a tolerance its unscaled initial residual stays under at every solve of the row: `No Iterations 0`
    at each under `norm none`, a loose GAMG solve on the wrong form"""
    return GAMG + ' tolerance %g; relTol 0; maxIter 1000;%%s' % tol


# at 1e-4 the fixture does not tell rhoSimpleFoam's U or pimpleFoam's kFinal from the wrong form by 3e-5
LOOSE = 1e-3


def b_norm(fx, base):
    """each solver entry's `norm none`. Wrong: the entry without it"""
    second = 'omega' if fx['closure'] == 'kOmegaSST' else 'epsilon'
    if not fx['transient']:
        arms = [norm_arm(f, f, fx, [(f, loose(LOOSE))]) for f in ('U', 'k', second)]
        if fx['fluid'] == 'compressible':
            arms.append(norm_arm('e', 'e', fx, [('e', loose(1e-1))]))
        arms.append(norm_arm('p', 'p', fx, [('p', unsolved(1e-2))]))
        return arms
    arms = [norm_arm('UFinal', 'U', fx, [('UFinal', loose(1e-2))])]
    arms += [norm_arm(f + 'Final', f, fx, [(f + 'Final', loose(LOOSE))]) for f in ('k', second)]
    # the first pressure corrector solves on p, the last on pFinal (pEqn.H: p.select(finalInnerIter()))
    arms.append(norm_arm('p', 'p', fx, [('p', unsolved(1e-2))]))
    # two outer correctors: the first solves U on its base entry (fvMatrix.C:1536-1541)
    arms.append(norm_arm('U_outer', 'U', fx, [('U', loose(1e-2)), ('UFinal', loose(1e-2) % '')], rows_lm.two_outer))
    # four outer correctors, stopped by residualControl on p's unscaled initial residual (pimpleControl.C:61-126)
    head = 'PIMPLE { residualControl { p { tolerance 1e-4; relTol 0; } } nOuterCorrectors 4;'
    tight = GAMG + ' tolerance 1e-14; relTol 0; maxIter 5000;%s'
    arms.append(norm_arm('p_residualControl', 'p', fx, [('p', tight), ('pFinal', tight)],
                         lambda v: pimple_edit(v, head)))
    return arms


def b_norm_pfinal(fx, base):
    """pFinal's `norm none` over 6 steps, its unscaled residual under the tolerance at each. Wrong: without it"""
    return [norm_arm('pFinal', 'p', fx, [('pFinal', unsolved(1e-3))])], {'steps': 6}


def b_norm_ke(fx, base):
    """epsilon's `norm none`. Wrong: the entry without it"""
    name = 'epsilonFinal' if fx['transient'] else 'epsilon'
    return [norm_arm(name, 'epsilon', fx, [(name, loose(LOOSE))])]


def b_norm_lm(fx, base):
    """ReThetat's and gammaInt's `norm none`, each and both. Wrong: the entries without it"""
    v = rows_lm.lm_system(fx)['fvSolution']
    sfx = 'Final' if fx['transient'] else ''
    # at 1e-4 (and ReThetat's at 1e-2 on pimpleFoam) the fixture does not tell ReThetat's from the wrong form by 3e-5
    tol = {'ReThetat': 1e-1, 'gammaInt': 1e-2}
    arms = []
    for name, keys in (('ReThetat', ['ReThetat']), ('gammaInt', ['gammaInt']), ('both', ['ReThetat', 'gammaInt'])):
        a = norm_arm(name, keys[0], fx, [(k + sfx, loose(tol[k])) for k in keys], base=v)
        a['internal'] = {'gammaInt': 'uniform 0.5'}
        arms.append(a)
    return arms


def b_norm_unknown(fx, base):
    """`norm bogus` on U, p and k: OpenFOAM stops at the field's solve"""
    sfx = 'Final' if fx['transient'] else ''
    p = rows.pressure(fx)
    v = fixtures.solution(fx, None)
    arms = []
    for f, body in (('U', SMOOTH + ' ' + fixtures.TIGHT), (p, GAMG + ' ' + fixtures.PTIGHT), ('k', SMOOTH + ' ' + fixtures.TIGHT)):
        a = rows.arm(f + '_bogus', f, None, [], [])
        a['system'] = {'fvSolution': add_entries(v, [(f + sfx, body + ' norm bogus;')])}
        a['stop'] = (r'Lookup:norm enumeration bogus is not in enumeration: \([A-Za-z0-9_ ]*\)',
                     'lduMatrix::normTypesNames_ has no `bogus`')
        arms.append(a)
    return arms


def b_norm_refused(fx, base):
    """`norm none` on an entry this driver solves with the normFactor: refused by name"""
    v = fixtures.solution(fx, None)

    def arm(name, field, key, body, text=None):
        a = rows.arm(name, field, None, [], [])
        a['system'] = {'fvSolution': text or add_entries(v, [(key, body + NONE)])}
        a['refused'] = r'solvers/%s norm none: ' % key
        return a
    if fx['fluid'] == 'twoPhase':
        pt = 'solver PCG; preconditioner DIC; ' + fixtures.PTIGHT
        alpha = ('nAlphaCorr 2; nAlphaSubCycles 1; cAlpha 1; MULESCorr yes; nLimiterIter 3; ' + SMOOTH + ' '
                 + fixtures.TIGHT)
        final = 'p_rghFinal { $p_rgh; }'
        if v.count(final) != 1:
            raise SystemExit('rows_norm: the fixture\'s fvSolution has %d `%s`, not 1' % (v.count(final), final))
        return [arm('p_rghFinal', 'p_rgh', 'p_rghFinal', None, v.replace(final, 'p_rghFinal { $p_rgh; norm none; }')),
                arm('alpha', 'alpha.water', 'alpha.waterFinal', alpha),
                arm('pcorr', 'p_rgh', 'pcorrFinal', pt),
                arm('kFinal', 'k', 'kFinal', SMOOTH + ' ' + fixtures.TIGHT)]
    gs = 'solver smoothSolver; smoother GaussSeidel; nSweeps 1; ' + fixtures.TIGHT
    return [arm(f, f, f, gs) for f in ('U', 'e', 'k')]


def with_norm_none(solution, keys):
    """a row's solvers text with `norm none;` on each entry in keys"""
    for k in keys:
        solution, n = re.subn(r'(\n\s*%s \{[^}]*?)\s*\}' % re.escape(k), r'\1 norm none; }', solution)
        if n != 1:
            raise SystemExit('rows_norm: %d `%s` entries in the row\'s solvers, not 1' % (n, k))
    return solution


def refused_motion(builder, keys, name):
    """the builder's first arm with `norm none` on the motion equation's entries: refused at its first solve"""
    def b(fx, base):
        arms, extra = builder(fx, base)
        a = dict(arms[0], name=name)
        a['refused'] = r'solvers/(%s)(Final)? norm none: ' % '|'.join(keys(fx))
        extra = dict(extra)
        extra['solution'] = with_norm_none(extra['solution'], [k + f for k in keys(fx) for f in ('', 'Final')])
        return [a], extra
    b.__doc__ = '`norm none` on the motion equation\'s entries, which this solve divides by the normFactor: refused by name'
    return b


def b_norm_refused_p1(fx, base):
    """`norm none` on G's entry, which P1 solves with the normFactor: refused by name"""
    a = rows.arm('G', 'G', None, [], [])
    a['refused'] = r'solvers/G norm none: '
    extra = rows_radiation.extra(fx)
    extra['solution'] = with_norm_none(extra['solution'], ['G'])
    return [a], extra


TYPES = {
    'solverNorm': ('ras', b_norm, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
    'solverNorm-pFinal': ('ras', b_norm_pfinal, 'pimpleFoam', False),
    'solverNorm-kEpsilon': ('ke', b_norm_ke, 'simpleFoam pimpleFoam', False),
    'solverNorm-LM': ('ras', rows_lm.steps(rows_lm.under_lm(b_norm_lm), 3), 'simpleFoam pimpleFoam', False),
    'solverNorm-unknown': ('ras', b_norm_unknown, 'simpleFoam pimpleFoam', False),
    'solverNorm-refused': ('ras', b_norm_refused, 'interFoam rhoCentralFoam', False),
    'solverNorm-refused-motion': ('lam', refused_motion(rows_point.b_time_varying_uniform_fixed_value, lambda fx: [
        'cellDisplacement' if fx['app'] == 'interFoam' else 'cellMotionUy'], 'motion'),
        'interFoam pimpleFoam rhoCentralFoam', False),
    'solverNorm-refused-velocityMotion': ('lam', refused_motion(rows_point.b_oscillating_velocity,
                                                                lambda fx: ['cellMotionU'], 'motion'),
                                          'pimpleFoam rhoCentralFoam', False),
    'solverNorm-refused-P1': ('ras', b_norm_refused_p1, 'rhoSimpleFoam', False),
}
