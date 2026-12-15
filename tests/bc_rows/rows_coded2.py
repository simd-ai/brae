"""The expression conditions of WP1 (Phase 2, batch 3): exprFixedValue and exprMixed, OpenFOAM's patch-expression
conditions (src/finiteVolume/expressions/fields/fvPatchFields), on the inlet's k and the outlet's p. rows.py reads TYPES
here (unit_types).

brae evaluates them with its patch-expression evaluator (patchExprFunction1.cuh), which returns scalars, from time(),
deltaT(), constants and the patch's `variables`; a velocity expression and a field reference are refused by name
(expr_bc_setup.cuh). So the arms are on scalar fields and read those.

exprMixed's arms are its variants (exprMixedFvPatchField.C:285-383): OpenFOAM requires valueExpr and gradientExpr both
(patchExprFieldBase.C:66-98), and the fractionExpr selects the form: absent (value only, a fraction of 1), "0" (gradient
only, the value Zero), "1" (value only, the gradient not evaluated) or an expression. A gradientExpr of "0" is Zero
without evaluation. Each wrong form is the same condition with another fraction, or the expression at the start's time.

The rows restart half way (rows.py `restart`): brae's own write must carry the expressions, the `variables` and, for
exprMixed, the refValue, refGradient and valueFraction the last update set.
"""
import fixtures
import rows


def time_rate(fx):
    """1/T, T the fixture's run length (rows.spec: 200 steps on the supersonic channel, 20 elsewhere): a factor (1 + t/T)
    goes from 1 to 2 over the run"""
    dt = fixtures.time_step(fx) if fx['transient'] else 1.0
    steps = 200 if fx['fluid'] == 'supersonic' else 20
    return 1.0 / (steps * dt)


def k_in(fx):
    return fixtures.turbulence_inlet(fx['fluid'])[0]


def p_level(fx):
    """the outlet's p (p_rgh in interFoam) and a rise over the run of the order of the dynamic pressure"""
    if fx['fluid'] in ('compressible', 'supersonic'):
        return 100000.0, 200.0
    return 0.0, 5.0


def on_pressure(fx):
    """interFoam's and rhoCentralFoam's laminar channels carry no k: their arms are on the outlet's p_rgh and p, the scalar
    field the solver updates the patch of at each pressure corrector (pEqn.H:43-50) or at p.correctBoundaryConditions()
    (rhoCentralFoam.C:287)"""
    return fx['fluid'] in ('twoPhase', 'supersonic')


def expr_fixed(value_expr, value, variables=None):
    v = '' if variables is None else ' variables %s;' % variables
    return 'type exprFixedValue; valueExpr "%s";%s value uniform %r;' % (value_expr, v, value)


def expr_mixed(value_expr, grad_expr, fraction_expr, ref, fraction_in_file=1.0, variables=None):
    """an exprMixed on a scalar patch: the file's refValue `ref`, refGradient 0 and the fraction given, which the first
    update replaces; fraction_expr None leaves fractionExpr out"""
    f = '' if fraction_expr is None else ' fractionExpr "%s";' % fraction_expr
    v = '' if variables is None else ' variables %s;' % variables
    return ('type exprMixed; valueExpr "%s"; gradientExpr "%s";%s%s\n'
            '        refValue uniform %r; refGradient uniform 0; valueFraction uniform %r; value uniform %r;'
            % (value_expr, grad_expr, f, v, ref, fraction_in_file, ref))


def b_expr_fixed_value(fx, base):
    """exprFixedValue: updateCoeffs sets the patch value to the valueExpr, its variables re-evaluated first
    (exprFixedValueFvPatchField.C:187-223). Arms: k at the inlet from two variables in one `;`-separated string, k
    growing with time(), and p at the outlet growing with time(), which p.relax() blends (GeometricField::relax). Wrong:
    the expression without the variable that doubles it, or at the start's time"""
    rate = time_rate(fx)
    lvl, rise = p_level(fx)
    if on_pressure(fx):
        # the level times a variable, 1.002 on the supersonic channel's 1e5 and 2 on p_rgh's 5
        p = rows.pressure(fx)
        a, b = (lvl, 1.002) if fx['fluid'] == 'supersonic' else (rise, 2.0)
        return [rows.arm('p_outlet_variables', p, 'outlet',
                         [(p, 'outlet', expr_fixed('a*b', a, '"a = %r; b = %r"' % (a, b)))],
                         [(p, 'outlet', expr_fixed('a', a, '"a = %r; b = %r"' % (a, b)))]),
                rows.arm('p_outlet_time', p, 'outlet',
                         [(p, 'outlet', expr_fixed('%r + %r*time()' % (lvl, rise * rate), lvl))],
                         [(p, 'outlet', expr_fixed('%r' % lvl, lvl))])]
    k = k_in(fx)
    return [rows.arm('k_inlet', 'k', 'inlet',
                     [('k', 'inlet', expr_fixed('a*b', k, '"a = %r; b = 2"' % k))],
                     [('k', 'inlet', expr_fixed('a', k, '"a = %r; b = 2"' % k))]),
            rows.arm('k_inlet_time', 'k', 'inlet',
                     [('k', 'inlet', expr_fixed('%r*(1 + %r*time())' % (k, rate), k))],
                     [('k', 'inlet', expr_fixed('%r' % k, k))]),
            rows.arm('p_outlet_time', 'p', 'outlet',
                     [('p', 'outlet', expr_fixed('%r + %r*time()' % (lvl, rise * rate), lvl))],
                     [('p', 'outlet', expr_fixed('%r' % lvl, lvl))])]


def b_expr_mixed(fx, base):
    """exprMixed: updateCoeffs sets refValue, refGrad and valueFraction from valueExpr, gradientExpr and fractionExpr,
    then mixed's evaluate blends them (exprMixedFvPatchField.C:285-383). One arm per variant of fractionExpr, on k at
    the inlet: an expression (a variable), absent, "0", "1" (beside a gradientExpr that names a field, which is then not
    evaluated) and one of time(). Wrong: the same condition with another fraction"""
    rate = time_rate(fx)
    if on_pressure(fx):
        return p_mixed_arms(fx, rate)
    k = k_in(fx)
    v2 = '%r' % (2 * k)
    # a gradient into the domain keeps k's patch positive where the fraction is 0: with -5 k the inlet went below zero by
    # step 9, where OpenFOAM's bound(k) also bounds the patch (bound.C:24), which a plain mixed shares and this row does
    # not test
    g = '%r' % (5 * k)
    return [rows.arm('k_inlet_fraction', 'k', 'inlet',
                     [('k', 'inlet', expr_mixed(v2, g, 'f', k, variables='("f = 0.5")'))],
                     [('k', 'inlet', expr_mixed(v2, g, '1', k, variables='("f = 0.5")'))]),
            rows.arm('k_inlet_no_fraction', 'k', 'inlet',
                     [('k', 'inlet', expr_mixed(v2, g, None, k, fraction_in_file=0.5))],
                     [('k', 'inlet', expr_mixed(v2, g, '0.5', k, fraction_in_file=0.5))]),
            rows.arm('k_inlet_fraction_zero', 'k', 'inlet',
                     [('k', 'inlet', expr_mixed(v2, g, '0', k))],
                     [('k', 'inlet', expr_mixed(v2, g, '1', k))]),
            rows.arm('k_inlet_fraction_one', 'k', 'inlet',
                     [('k', 'inlet', expr_mixed(v2, 'snGrad(k)', '1', k, fraction_in_file=0.5))],
                     [('k', 'inlet', expr_mixed(v2, '0', '0.5', k, fraction_in_file=0.5))]),
            rows.arm('k_inlet_fraction_time', 'k', 'inlet',
                     [('k', 'inlet', expr_mixed(v2, '0', '%r*time()' % rate, k))],
                     [('k', 'inlet', expr_mixed(v2, '0', '1', k))])]


def p_mixed_arms(fx, rate):
    """exprMixed's variants on the outlet's p (rhoCentralFoam) or p_rgh (interFoam), as the k arms run them: the value
    above the level, a gradient out of the domain (2000 Pa/m on the supersonic channel, 25 on p_rgh: 50 and 0.6 Pa over
    the half cell), the fractions an expression, absent, "0", "1" beside a gradientExpr that names the field, and one of
    time()"""
    p = rows.pressure(fx)
    lvl, rise = p_level(fx)
    ref = lvl
    if fx['fluid'] == 'supersonic':
        v2, g = '%r' % (lvl + rise), '2000'
    else:
        v2, g = '%r' % (2 * rise), '25'
    return [rows.arm('p_outlet_fraction', p, 'outlet',
                     [(p, 'outlet', expr_mixed(v2, g, 'f', ref, variables='("f = 0.5")'))],
                     [(p, 'outlet', expr_mixed(v2, g, '1', ref, variables='("f = 0.5")'))]),
            rows.arm('p_outlet_no_fraction', p, 'outlet',
                     [(p, 'outlet', expr_mixed(v2, g, None, ref, fraction_in_file=0.5))],
                     [(p, 'outlet', expr_mixed(v2, g, '0.5', ref, fraction_in_file=0.5))]),
            rows.arm('p_outlet_fraction_zero', p, 'outlet',
                     [(p, 'outlet', expr_mixed(v2, g, '0', ref))],
                     [(p, 'outlet', expr_mixed(v2, g, '1', ref))]),
            rows.arm('p_outlet_fraction_one', p, 'outlet',
                     [(p, 'outlet', expr_mixed(v2, 'snGrad(%s)' % p, '1', ref, fraction_in_file=0.5))],
                     [(p, 'outlet', expr_mixed(v2, '0', '0.5', ref, fraction_in_file=0.5))]),
            rows.arm('p_outlet_fraction_time', p, 'outlet',
                     [(p, 'outlet', expr_mixed(v2, '0', '%r*time()' % rate, ref))],
                     [(p, 'outlet', expr_mixed(v2, '0', '1', ref))])]


# interFoam and rhoCentralFoam run them on their laminar channels' outlet pressure (on_pressure)
SOLVERS = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'
TYPES = {
    'exprFixedValue': ('any', b_expr_fixed_value, SOLVERS, True),
    'exprMixed': ('any', b_expr_mixed, SOLVERS, True),
}
