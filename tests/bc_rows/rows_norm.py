"""Each solver entry's `norm` (unit norm). lduMatrix::solver reads it from the entry of the field it solves
(lduMatrixSolver.C:203): `none` divides the residual by 1 where `default` and `L1_scaled` divide it by the normFactor
(:246-264), so the entry's `tolerance`, the initial residual a solve reports and PIMPLE's residualControl all read the
unscaled sum of |b - A psi|. A name outside the three stops at the field's first solve (Enum.C:258-262).

Every arm writes `norm none` on one field's own entry; its wrong form is the same entry without it (FORMS' arms add
`norm default` and `norm L1_scaled`, each against `norm none`). The smoothSolver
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
  solverNorm-outer      (pimpleFoam) k's and omega's (epsilon's) base entries over two outer correctors, the turbulence
                        corrected on each
  solverNorm-residualControlU
                        (pimpleFoam) residualControl on U over six outer correctors, U relaxed and swept a fixed number
                        of times, so only the residual pimpleControl tests reads the norm
  solverNorm-SpalartAllmaras, -Maxwell, -scalarTransport, -pcorr
                        nuTilda's entry (nuTildaFinal on pimpleFoam), sigmaFinal's and sigma's over two outer
                        correctors, the scalarTransport object's s, and pcorrFinal on the moving channel at a tolerance
                        its unscaled initial residual is under at every solve
  solverNorm-LM-outer, -SpalartAllmaras-outer
                        (pimpleFoam) ReThetat's, gammaInt's and nuTilda's base entries over two outer correctors, the
                        model corrected on each, under `norm none`, `default` and `L1_scaled`
  solverNorm-pcorr-iterating, -pcorr-nonOrth
                        (pimpleFoam) pcorrFinal, and pcorr's base entry under nNonOrthogonalCorrectors 1, on the moving
                        channel on PCG with the diagonal preconditioner, solved loosely under each of the three words.
                        brae's correctPhi substitutes PCG-diagonal for whatever solver the entry names and says so
                        (tests/pcorr_solver_notice.py): OpenFOAM's GAMG at pcorrFinal's tolerance 0.1 stops 1.3e-4 of U away
  solverNorm-unknown    `norm bogus` on U, p and k: OpenFOAM stops at the field's solve, `Lookup:norm enumeration bogus is
                        not in enumeration`; -diagonal: on rhoCentralFoam's rho, rhoU and rhoE, whose diagonalSolver reads
                        the entry's norm too
  solverNorm-refused    interFoam's p_rghFinal, alpha, pcorr and kFinal, rhoCentralFoam's U, e, k and omega: these
                        solves divide by the normFactor, so `norm none` is refused by name. OpenFOAM reads it and runs.
                        -base: interFoam's base entries where a corrector that is not the last solves them; -kEpsilon:
                        interFoam's epsilonFinal
  solverNorm-refused-motion, -velocityMotion, -P1
                        the same for the mesh-motion equation (cellDisplacement on interFoam's tank, cellMotionUy and
                        cellMotionU on the channel), at the solve that takes the entry, and for P1's G on rhoSimpleFoam;
                        -motionBase, -velocityMotionBase: the base entries over two outer correctors

The steady arms are refusal arms under the opt-in drivers that divide every solve by the normFactor
(`refused_under`): BRAE_SIMPLEFOAM_V2=1 on simpleFoam, BRAE_RHOSIMPLEFOAM_MIRROR=1 or cuda on rhoSimpleFoam, and the
mirror's host scalarTransport (=1) on its s.

rows.py reads TYPES here (unit_types).
"""
import re

import fixtures
import rows
import rows_lm
import rows_point
import rows_radiation
import rows_wfcoeff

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


def norm_arm(name, field, fx, entries, edit=None, base=None, norm=NONE, wrong_norm=''):
    """`entries` ((key, body) each, a body's %s where `norm none;` goes) beside the fixture's; wrong: without it"""
    v = base if base is not None else fixtures.solution(fx, None)
    right = add_entries(v, [(k, b % norm if '%s' in b else b) for k, b in entries])
    wrong = add_entries(v, [(k, b % wrong_norm if '%s' in b else b) for k, b in entries])
    if edit:
        right, wrong = edit(right), edit(wrong)
    a = rows.arm(name, field, None, [], [])
    a['system'] = {'fvSolution': right}
    a['wrong_system'] = {'fvSolution': wrong}
    return a


# each word lduMatrix::normTypesNames_ has (lduMatrix.C:51-56): `none` against the entry without it, `default` and
# `L1_scaled` (one branch of normFactor, lduMatrixSolver.C:251-252) against `none`
FORMS = (('none', NONE, ''), ('default', ' norm default;', NONE), ('L1_scaled', ' norm L1_scaled;', NONE))


def norm_forms(name, field, fx, entries, edit=None, base=None):
    """norm_arm under each of FORMS, `<name>_<word>`"""
    return [norm_arm('%s_%s' % (name, w), field, fx, entries, edit, base, n, wn) for w, n, wn in FORMS]


def loose(tol):
    return SMOOTH + ' tolerance %g; relTol 0; maxIter 1000;%%s' % tol


def unsolved(tol):
    """p on GAMG at a tolerance its unscaled initial residual stays under at every solve of the row: `No Iterations 0`
    at each under `norm none`, a loose GAMG solve on the wrong form"""
    return GAMG + ' tolerance %g; relTol 0; maxIter 1000;%%s' % tol


# at 1e-4 the fixture does not tell rhoSimpleFoam's U or pimpleFoam's kFinal from the wrong form by 3e-5
LOOSE = 1e-3
K_OUTER = 1e-3
U_RC = 3e-2
U_RC_RELAX = 0.5
SA_TOL = 1e-3
SIGMA_TOL = 1e-2
S_TOL = 1e-3
# pcorr's unscaled initial residual is at most 1.19e-2 over the row's 20 solves, its scaled one 1
PCORR_TOL = 1e-1
# on PCG-diagonal, OpenFOAM's `norm none` at 1e-3 takes 73-89 iterations at 15 of the 20 solves; the last 5 start under it
PCORR_ITER = 1e-3
PCORR_BASE = 1e-3
PCORR_AFTER = 1e-2
# ReThetat's base entry at 1e-1 tells `none` from the scaled form by 5.8e-5 on the 3 steps
LM_OUTER = {'ReThetat': 1e-1, 'gammaInt': 1e-2}


# the opt-in steady drivers, whose every solve divides by the normFactor: simpleFoamV2.cu and rhoSimpleFoamDriver*.cu
V2 = 'BRAE_SIMPLEFOAM_V2'
MIRROR = 'BRAE_RHOSIMPLEFOAM_MIRROR'
MIRRORS = ('1', 'cpu', 'cuda', '2')


def opt_in(fx, a, key):
    """the arm refused by name under the opt-in driver of its solver, an ordinary arm on the default path"""
    if fx['app'] == 'simpleFoam':
        a['refused_under'] = (V2, r'solvers/%s norm none: [^\n]*simpleFoam \(V2\)' % key)
    elif fx['app'] == 'rhoSimpleFoam':
        a['refused_under'] = (MIRROR, r'solvers/%s norm none: [^\n]*the OF-mirror \(%s\)' % (key, MIRROR), MIRRORS)
    return a


def b_norm(fx, base):
    """each solver entry's `norm none`. Wrong: the entry without it. Refused by name under BRAE_SIMPLEFOAM_V2 and
    BRAE_RHOSIMPLEFOAM_MIRROR"""
    second = 'omega' if fx['closure'] == 'kOmegaSST' else 'epsilon'
    if not fx['transient']:
        arms = [opt_in(fx, norm_arm(f, f, fx, [(f, loose(LOOSE))]), f) for f in ('U', 'k', second)]
        if fx['fluid'] == 'compressible':
            arms.append(opt_in(fx, norm_arm('e', 'e', fx, [('e', loose(1e-1))]), 'e'))
        arms.append(opt_in(fx, norm_arm('p', 'p', fx, [('p', unsolved(1e-2))]), 'p'))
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


def b_norm_outer(fx, base):
    """(pimpleFoam) two outer correctors with the turbulence corrected on each (turbOnFinalIterOnly false): the first
    solves k and omega (epsilon) on their base entries (fvMatrix.C:1536-1541), each with `norm none`. Wrong: the entry
    without it"""
    second = 'omega' if fx['closure'] == 'kOmegaSST' else 'epsilon'
    return [norm_arm(f + '_outer', f, fx, [(f, loose(K_OUTER)), (f + 'Final', loose(K_OUTER) % '')], rows_lm.two_outer)
            for f in ('k', second)]


RELAX_ONE = 'relaxationFactors { equations { ".*" 1; } }'


def b_norm_u_residual_control(fx, base):
    """(pimpleFoam) residualControl on U over six outer correctors, U relaxed on all but the last, its entries with `norm
    none` and swept a fixed number of times in both forms (tolerance 0), so the norm acts only on the initial residual
    pimpleControl tests (pimpleControl.C:61-126). Wrong: the entries without it"""
    head = 'PIMPLE { residualControl { U { tolerance %g; relTol 0; } } nOuterCorrectors 6;' % U_RC

    def edit(v):
        if v.count(RELAX_ONE) != 1:
            raise SystemExit('rows_norm: the fixture\'s fvSolution has %d `%s`, not 1' % (v.count(RELAX_ONE), RELAX_ONE))
        return pimple_edit(v, head).replace(RELAX_ONE, 'relaxationFactors { equations { U %g; ".*" 1; } }' % U_RC_RELAX)
    fixed = SMOOTH + ' tolerance 0; relTol 0; maxIter 2;%s'
    return [norm_arm('U_residualControl', 'U', fx, [('U', fixed), ('UFinal', fixed)], edit)]


def b_norm_pfinal(fx, base):
    """pFinal's `norm none` over 6 steps, its unscaled residual under the tolerance at each. Wrong: without it"""
    return [norm_arm('pFinal', 'p', fx, [('pFinal', unsolved(1e-3))])], {'steps': 6}


def b_norm_ke(fx, base):
    """epsilon's `norm none`. Wrong: the entry without it. Refused by name under BRAE_SIMPLEFOAM_V2"""
    name = 'epsilonFinal' if fx['transient'] else 'epsilon'
    return [opt_in(fx, norm_arm(name, 'epsilon', fx, [(name, loose(LOOSE))]), name)]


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
        arms.append(opt_in(fx, a, keys[0]))
    return arms


# ---- the honouring paths' own fields: Spalart-Allmaras' nuTilda, Maxwell's sigma, the scalarTransport object's s,
# moving-mesh pimpleFoam's pcorr

def with_divs(fx, lines):
    """the fixture's fvSchemes with `lines` added to divSchemes"""
    sch = fixtures.schemes(fx, None)
    head = 'divSchemes\n{\n    default none;\n'
    if sch.count(head) != 1:
        raise SystemExit('rows_norm: the fixture\'s fvSchemes has %d `default none` divSchemes, not 1' % sch.count(head))
    return sch.replace(head, head + ''.join('    %s;\n' % x for x in lines))


def scalar_field(inlet, walls, internal=None):
    return dict(cls='volScalarField', dims='[0 2 -1 0 0 0 0]', internal='uniform %r' % (internal if internal is not None
                                                                                        else inlet), patches={
        'inlet': 'type fixedValue; value uniform %r;' % inlet, 'outlet': 'type zeroGradient;', 'top': walls,
        'bottom': walls, 'frontAndBack': 'type empty;'})


SA_IN = 0.01   # nuTilda at the inlet and in the cells: about the kOmegaSST fixture's inlet nut


SA_WALLS = [('nut', w, 'type nutUSpaldingWallFunction; value uniform 0;') for w in ('top', 'bottom')]


def sa_extra(fx):
    up = 'bounded Gauss upwind'
    return {'constant': {'turbulenceProperties': rows_wfcoeff.turbulence_properties('SpalartAllmaras', '')},
            'fields': {'nuTilda': scalar_field(SA_IN, 'type fixedValue; value uniform 0;')},
            'system': {'fvSchemes': with_divs(fx, ['div(phi,nuTilda) ' + up])}}


def b_norm_sa(fx, base):
    """Spalart-Allmaras' nuTilda (nuTildaFinal on pimpleFoam), its walls low-Re (nuTilda 0, nut by Spalding's law), with
    `norm none`. Wrong: the entry without it. Refused by name under BRAE_SIMPLEFOAM_V2"""
    if fx['transient']:
        name, entries = 'nuTildaFinal', [('nuTilda', SMOOTH + ' ' + fixtures.TIGHT), ('nuTildaFinal', loose(SA_TOL))]
    else:
        name, entries = 'nuTilda', [('nuTilda', loose(SA_TOL))]
    a = opt_in(fx, norm_arm(name, 'nuTilda', fx, entries), 'nuTilda')
    a['edits'] = list(SA_WALLS)
    return [a], sa_extra(fx)


def b_norm_sa_outer(fx, base):
    """(pimpleFoam) Spalart-Allmaras over two outer correctors with the model corrected on each (turbOnFinalIterOnly
    false): the first solves nuTilda on its base entry (fvMatrix.C:1536-1541), under `norm none`, `default` and
    `L1_scaled`, nuTildaFinal loose without a norm. Wrong: none's, the entry without it; the others', `norm none`"""
    arms = norm_forms('nuTilda_outer', 'nuTilda', fx, [('nuTilda', loose(SA_TOL)), ('nuTildaFinal', loose(SA_TOL) % '')],
                      rows_lm.two_outer)
    for a in arms:
        a['edits'] = list(SA_WALLS)
    return arms, sa_extra(fx)


MAXWELL = 'simulationType laminar;\nlaminar { model Maxwell; printCoeffs off; nuM 0.002; lambda 0.03; }\n'


def b_norm_maxwell(fx, base):
    """Maxwell's sigma (planarContraction's model and coefficients) with `norm none` on sigmaFinal, and on sigma over two
    outer correctors with the model corrected on each. Wrong: the entry without it"""
    zero = '(0 0 0 0 0 0)'
    grad0 = 'type zeroGradient;'
    sigma = dict(cls='volSymmTensorField', dims='[0 2 -2 0 0 0 0]', internal='uniform ' + zero, patches={
        'inlet': 'type fixedValue; value uniform %s;' % zero, 'outlet': grad0, 'top': grad0, 'bottom': grad0,
        'frontAndBack': 'type empty;'})
    tight = SMOOTH + ' ' + fixtures.TIGHT
    arms = [norm_arm('sigmaFinal', 'sigma', fx, [('sigma', tight), ('sigmaFinal', loose(SIGMA_TOL))]),
            norm_arm('sigma_outer', 'sigma', fx, [('sigma', loose(SIGMA_TOL)), ('sigmaFinal', loose(SIGMA_TOL) % '')],
                     rows_lm.two_outer)]
    divs = ['div(phi,sigma) Gauss upwind', 'div(sigma) Gauss linear', 'div((nu*dev2(T(grad(U))))) Gauss linear',
            'div((nuM*grad(U))) Gauss linear']
    return arms, {'constant': {'turbulenceProperties': fixtures.header('dictionary', 'turbulenceProperties') + MAXWELL},
                  'fields': {'sigma': sigma}, 'system': {'fvSchemes': with_divs(fx, divs)}}


TRACER = """
functions
{
    s1
    {
        type scalarTransport; libs (solverFunctionObjects); writeControl writeTime; field s; D 1e-3;
    }
}
"""


def b_norm_tracer(fx, base):
    """the scalarTransport function object's s (sEqn.solve(schemesField_), scalarTransport.C:335-357), inlet 1 into 0,
    with `norm none`. Wrong: the entry without it. Refused by name under BRAE_RHOSIMPLEFOAM_MIRROR=1, the OF-mirror's host
    tracer"""
    steps = 20
    dt = fixtures.time_step(fx) if fx['transient'] else 1
    a = norm_arm('s', 's', fx, [('s', loose(S_TOL))])
    a['system']['controlDict'] = fixtures.control_dict(fx, steps, [steps], dt) + TRACER
    if fx['app'] == 'rhoSimpleFoam':
        a['refused_under'] = (MIRROR, r"solvers/s norm none: [^\n]*the OF-mirror's host scalarTransport", ('1', 'cpu'))
    s = scalar_field(1.0, 'type zeroGradient;', 0.0)
    s['dims'] = '[0 0 0 0 0 0 0]'
    return [a], {'fields': {'s': s}, 'system': {'fvSchemes': with_divs(fx, ['div(phi,s) Gauss upwind'])}}


def b_norm_pcorr(fx, base):
    """pcorrFinal's `norm none` on the moving top wall (timeVaryingUniformFixedValue's channel): CorrectPhi solves pcorr at
    every mesh update (correctPhi defaults to mesh.dynamic(), pcorr.select(finalNonOrthogonalIter()), CorrectPhi.C),
    at a tolerance its unscaled initial residual stays under. Wrong: the entry without it"""
    arms, extra = rows_point.b_time_varying_uniform_fixed_value(fx, base)
    v = fixtures.solution(fx, extra['solution'])
    a = norm_arm('pcorrFinal', 'p', fx, [('pcorrFinal', unsolved(PCORR_TOL))], base=v)
    a['edits'] = list(arms[0]['edits'])
    a['system'] = dict(arms[0]['system'], fvSolution=a['system']['fvSolution'])
    return [a], extra


def moving_channel(fx, base):
    """the moving top wall's arm and extra (timeVaryingUniformFixedValue's channel) and its fvSolution"""
    arms, extra = rows_point.b_time_varying_uniform_fixed_value(fx, base)
    return arms[0], extra, fixtures.solution(fx, extra['solution'])


def on_channel(arms, wall):
    """each norm arm on the channel's moving wall, its fvSolution over the wall arm's system files"""
    for a in arms:
        a['edits'] = list(wall['edits'])
        a['wrong_system'] = dict(wall['system'], fvSolution=a['wrong_system']['fvSolution'])
        a['system'] = dict(wall['system'], fvSolution=a['system']['fvSolution'])
    return arms


def pcg_diagonal(tol):
    """PCG with the diagonal preconditioner (PCG.C, diagonalPreconditioner.C): what brae's correctPhi runs on any pcorr entry"""
    return 'solver PCG; preconditioner diagonal; tolerance %g; relTol 0; maxIter 1000;%%s' % tol


def b_norm_pcorr_iterating(fx, base):
    """pcorrFinal on the moving channel on PCG with the diagonal preconditioner, at a tolerance it iterates to under
    `norm none`, `default` and `L1_scaled` (CorrectPhi.C:97-116). Wrong: none's, the entry without it; the others', `norm
    none`"""
    wall, extra, v = moving_channel(fx, base)
    return on_channel(norm_forms('pcorrFinal', 'p', fx, [('pcorrFinal', pcg_diagonal(PCORR_ITER))], base=v), wall), extra


def non_orth_one(v):
    one = 'nNonOrthogonalCorrectors 0;'
    if v.count(one) != 1:
        raise SystemExit('rows_norm: the fixture\'s fvSolution has %d `%s`, not 1' % (v.count(one), one))
    return v.replace(one, 'nNonOrthogonalCorrectors 1;')


def b_norm_pcorr_base(fx, base):
    """pcorr's base entry on the moving channel under nNonOrthogonalCorrectors 1: CorrectPhi's first pass solves on
    pcorr, its last on pcorrFinal (pcorr.select(finalNonOrthogonalIter()), CorrectPhi.C:108-110), both on PCG with the
    diagonal preconditioner, pcorr under `norm none`, `default` and `L1_scaled`, pcorrFinal loose without a norm.
    Wrong: none's, the entry without it; the others', `norm none`"""
    wall, extra, v = moving_channel(fx, base)
    entries = [('pcorr', pcg_diagonal(PCORR_BASE)), ('pcorrFinal', pcg_diagonal(PCORR_AFTER) % '')]
    return on_channel(norm_forms('pcorr', 'p', fx, entries, non_orth_one, base=v), wall), extra


def b_norm_lm_outer(fx, base):
    """(pimpleFoam) kOmegaSSTLM over two outer correctors with the model corrected on each (turbOnFinalIterOnly false):
    the first solves ReThetat and gammaInt on their base entries (fvMatrix.C:1536-1541), each under `norm none`,
    `default` and `L1_scaled`, the Final entries loose without a norm. Wrong: none's, the entry without it; the others',
    `norm none`"""
    v = rows_lm.lm_system(fx)['fvSolution']
    arms = []
    for f in ('ReThetat', 'gammaInt'):
        for a in norm_forms(f + '_outer', f, fx, [(f, loose(LM_OUTER[f])), (f + 'Final', loose(LM_OUTER[f]) % '')],
                            rows_lm.two_outer, base=v):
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


def refusal(name, field, key, text):
    a = rows.arm(name, field, None, [], [])
    a['system'] = {'fvSolution': text}
    a['refused'] = r'solvers/%s norm none: ' % key
    return a


ALPHA = 'nAlphaCorr 2; nAlphaSubCycles 1; cAlpha 1; MULESCorr yes; nLimiterIter 3; ' + SMOOTH + ' ' + fixtures.TIGHT
GS = 'solver smoothSolver; smoother GaussSeidel; nSweeps 1; ' + fixtures.TIGHT


def b_norm_refused(fx, base):
    """`norm none` on an entry this driver solves with the normFactor: refused by name"""
    v = fixtures.solution(fx, None)

    def arm(name, field, key, body, text=None):
        return refusal(name, field, key, text or add_entries(v, [(key, body + NONE)]))
    if fx['fluid'] == 'twoPhase':
        pt = 'solver PCG; preconditioner DIC; ' + fixtures.PTIGHT
        alpha = ALPHA
        final = 'p_rghFinal { $p_rgh; }'
        if v.count(final) != 1:
            raise SystemExit('rows_norm: the fixture\'s fvSolution has %d `%s`, not 1' % (v.count(final), final))
        return [arm('p_rghFinal', 'p_rgh', 'p_rghFinal', None, v.replace(final, 'p_rghFinal { $p_rgh; norm none; }')),
                arm('alpha', 'alpha.water', 'alpha.waterFinal', alpha),
                arm('pcorr', 'p_rgh', 'pcorrFinal', pt),
                arm('kFinal', 'k', 'kFinal', SMOOTH + ' ' + fixtures.TIGHT)]
    return [arm(f, f, f, GS) for f in ('U', 'e', 'k', 'omega')]


INTER_ONE = 'PIMPLE { momentumPredictor no; nOuterCorrectors 1;'


def inter_outer(v, predictor='no'):
    """interFoam's fixture fvSolution with two outer correctors and the closure corrected on each"""
    if v.count(INTER_ONE) != 1:
        raise SystemExit('rows_norm: the fixture\'s fvSolution has %d `%s`, not 1' % (v.count(INTER_ONE), INTER_ONE))
    return v.replace(INTER_ONE, 'PIMPLE { momentumPredictor %s; nOuterCorrectors 2; turbOnFinalIterOnly false;'
                     % predictor)


def b_norm_refused_base(fx, base):
    """`norm none` on interFoam's base entries, each solved on a corrector that is not the last: p_rgh with nCorrectors 3
    (pEqn.H's p_rgh.select(finalInnerIter())), alpha.water (MULESCorr), U (momentumPredictor) and k (turbOnFinalIterOnly
    false) on the first of two outer correctors (fvMatrix.C:1536-1541): refused by name"""
    v = fixtures.solution(fx, None)
    smooth = SMOOTH + ' ' + fixtures.TIGHT + NONE
    return [refusal('p_rgh', 'p_rgh', 'p_rgh', with_norm_none(v, ['p_rgh'])),
            refusal('alpha', 'alpha.water', 'alpha.water', inter_outer(add_entries(v, [('alpha.water', ALPHA + NONE)]))),
            refusal('U', 'U', 'U', inter_outer(add_entries(v, [('U', smooth)]), 'yes')),
            refusal('k', 'k', 'k', inter_outer(add_entries(v, [('k', smooth)])))]


def b_norm_refused_ke(fx, base):
    """`norm none` on interFoam's epsilonFinal: refused by name (rhoCentralFoam refuses kEpsilon itself)"""
    v = fixtures.solution(fx, None)
    return [refusal('epsilonFinal', 'epsilon', 'epsilonFinal',
                    add_entries(v, [('epsilonFinal', SMOOTH + ' ' + fixtures.TIGHT + NONE)]))]


def b_norm_unknown_diagonal(fx, base):
    """`norm bogus` on rho, rhoU and rhoE: diagonalSolver's base reads the entry's norm (lduMatrixSolver.C:187,203), so
    OpenFOAM stops at the field's first solve (rhoCentralFoam.C:224, 227, 257-262)"""
    v = fixtures.solution(fx, None)
    arms = []
    for f in ('rho', 'rhoU', 'rhoE'):
        a = rows.arm(f + '_bogus', f, None, [], [])
        a['system'] = {'fvSolution': add_entries(v, [(f, 'solver diagonal; norm bogus;')])}
        a['stop'] = (r'Lookup:norm enumeration bogus is not in enumeration: \([A-Za-z0-9_ ]*\)',
                     'lduMatrix::normTypesNames_ has no `bogus`')
        arms.append(a)
    return arms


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


def refused_motion_base(builder, keys):
    """the builder's first arm with `norm none` on the motion equation's base entries and two outer correctors: the
    first, which moves the mesh, solves on them (pimpleFoam.C and interFoam.C: mesh.update() on pimple.firstIter());
    refused by name"""
    def b(fx, base):
        arms, extra = builder(fx, base)
        a = dict(arms[0], name='motion_base')
        a['refused'] = r'solvers/(%s) norm none: ' % '|'.join(keys(fx))
        extra = dict(extra)
        extra['solution'] = with_norm_none(extra['solution'], keys(fx))
        v = fixtures.solution(fx, extra['solution'])
        one = 'nOuterCorrectors 1;'
        if v.count(one) != 1:
            raise SystemExit('rows_norm: the fixture\'s fvSolution has %d `%s`, not 1' % (v.count(one), one))
        a['system'] = dict(a.get('system') or {}, fvSolution=v.replace(one, 'nOuterCorrectors 2;'))
        return [a], extra
    b.__doc__ = refused_motion_base.__doc__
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
    'solverNorm-outer': ('ras', b_norm_outer, 'pimpleFoam', False),
    'solverNorm-outer-kEpsilon': ('ke', b_norm_outer, 'pimpleFoam', False),
    'solverNorm-residualControlU': ('ras', b_norm_u_residual_control, 'pimpleFoam', False),
    'solverNorm-refused-base': ('ras', b_norm_refused_base, 'interFoam', False),
    'solverNorm-refused-kEpsilon': ('ke', b_norm_refused_ke, 'interFoam', False),
    'solverNorm-refused-motionBase': ('lam', refused_motion_base(rows_point.b_time_varying_uniform_fixed_value,
                                                                 lambda fx: ['cellDisplacement' if fx['app'] == 'interFoam'
                                                                             else 'cellMotionUy']),
                                      'interFoam pimpleFoam', False),
    'solverNorm-refused-velocityMotionBase': ('lam', refused_motion_base(rows_point.b_oscillating_velocity,
                                                                         lambda fx: ['cellMotionU']),
                                              'pimpleFoam', False),
    'solverNorm-unknown-diagonal': ('lam', b_norm_unknown_diagonal, 'rhoCentralFoam', False),
    'solverNorm-SpalartAllmaras': ('ras', b_norm_sa, 'simpleFoam pimpleFoam', False),
    'solverNorm-Maxwell': ('lam', b_norm_maxwell, 'pimpleFoam', False),
    'solverNorm-scalarTransport': ('ras', b_norm_tracer, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
    'solverNorm-pcorr': ('lam', b_norm_pcorr, 'pimpleFoam', False),
    'solverNorm-pcorr-iterating': ('lam', b_norm_pcorr_iterating, 'pimpleFoam', False),
    'solverNorm-pcorr-nonOrth': ('lam', b_norm_pcorr_base, 'pimpleFoam', False),
    'solverNorm-LM-outer': ('ras', rows_lm.steps(rows_lm.under_lm(b_norm_lm_outer), 3), 'pimpleFoam', False),
    'solverNorm-SpalartAllmaras-outer': ('ras', b_norm_sa_outer, 'pimpleFoam', False),
}
