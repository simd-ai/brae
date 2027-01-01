"""outletInlet's stored values (unit OISTART). outletInlet's dictionary constructor leaves valueFraction 0 and the
file's `value`, or the cells' without one (outletInletFvPatchField.C:71-84). The first momentum assembly's fvc::grad(U),
linearUpwind's (linearUpwind.C:190) and divDevReff's (linearViscousStress.C:114), reads that stored value as the patch's
face value (surfaceInterpolationScheme.C:194, gaussGrad.C:100), although the assembly's first fvMatrix has already
switched the face to fixedValue (fvMatrix.C:396, outletInletFvPatchField.C:124). And outletInlet is not assignable
(mixedFvPatchField.H:200), so constrainHbyA takes U's stored values for HbyA there (constrainHbyA.C:56-69). The bc rows'
outletInlet row puts it on p, and every U start there equals its outletValue.

  outletInlet-UStart  U's outlet outletInlet at 0.8 of the inlet speed, every outlet face outflow. Arm U_outlet: `value`
                      (0 0 0). Arm U_outlet_novalue: no `value`, so the cells' (the inlet speed). Wrong: `value` at the
                      outletValue, the start the device's fixedValue(outletValue) seed gives
  outletInlet-UStartNoPredictor  the same with momentumPredictor off: nothing evaluates U before the first corrector, so
                      HbyA's outlet value is the file's. Wrong: `value` at the outletValue
  outletInlet-UInflow the channel's flow reversed (the inlet at minus the speed, the cells too), so every outlet face is
                      inflow, where U's stored value is the cell's after the momentum solve and HbyA takes it, not its
                      own cell value. Wrong: zeroGradient, which is assignable and keeps HbyA's own. Not
                      rhoSimpleFoam: its fixture cannot tell the condition from the wrong form
  fixedMeanOutletInlet-UStart  U's outlet fixedMeanOutletInlet at the inlet speed, `value` (0 0 0) (it must have one):
                      the same stored-value rule (outletInletFvPatchField is its base). Wrong: `value` at the meanValue
  outletInlet-kStart, outletInlet-kStartKE, outletInlet-epsilonStart  k (kOmegaSST, kEpsilon) or epsilon on the outlet
                      outletInlet at its inlet value, `value` ten times it (kOmegaSST's k) or twice it: the stored value
                      is what the calculated nut patch and the first assembly read. Wrong: `value` at the outletValue. Not
                      rhoSimpleFoam: its fixture cannot tell the start from the wrong form
  outletInlet-kStartRealizableKE, outletInlet-epsilonStartRealizableKE, outletInlet-kStartRNGkEpsilon,
  outletInlet-epsilonStartRNGkEpsilon  kStartKE and epsilonStart under the two models, which switch k and epsilon where
                      kEpsilon does (realizableKE.C:270, 312; RNGkEpsilon.C:275, 303). epsilonStartRealizableKE not on
                      simpleFoam: its fixture cannot tell the start from the wrong form
  outletInlet-omegaSnGrad  (kOmegaSST) k fixed on the outlet at twice its inlet value, omega's outlet outletInlet at twice
                      its inlet value with no `value`. At the first iteration F1's patch value reads omega's snGrad there
                      as (outletValue - omega_c) deltaCoeffs, its coefficients updated at the top of correct()
                      (kOmegaSSTBase.C:541, mixedFvPatchField.C:255-262, outletInletFvPatchField.C:124), while its stored
                      value is still the cells'.
                      Wrong: omega zeroGradient on the outlet
  outletInlet-kFar    (kOmegaSST) k's outlet outletInlet at 100 times its inlet value, every outlet face outflow. Arm
                      k_outlet: `value` at the inlet value. Arm k_outlet_novalue: no `value`, so the cells'. The stored
                      start is that value, not the outletValue, until the k equation's switch. Wrong: zeroGradient
  outletInlet-pStart  p's outlet outletInlet at the fixture's level 0, `value` 0.05 u^2, every outlet face outflow. The
                      constructor keeps that value until p's first evaluate, the first p solve's
                      (outletInletFvPatchField.C:81-84, no evaluate in its copy constructors :86-106): the first momentum
                      predictor's grad(p) and the first prevIter read it. Wrong: `value` at the outletValue, the start the
                      device's evaluate gives. Not pimpleFoam: its fixture cannot tell the start from the wrong form after
                      its 20 steps (2.991e-08 on p, 3.892e-08 relaxed)
  inletOutlet-pStart  p's top wall inletOutlet, `value` 0.05 u^2: phi is 0 on the wall, so the face is zeroGradient there
                      (1 - pos0(phi), inletOutletFvPatchField.C:124), and the same constructor rule keeps the value
                      (inletOutletFvPatchField.C:81-84). The outlet's fixedValue sets the level. Wrong: no `value`, so the
                      cells', the start the device's evaluate gives
  outletInlet-pStartRelaxed, inletOutlet-pStartRelaxed  the two with p relaxed 0.3 (rows_ffeprelax.py's relaxation), so
                      p.relax() blends with the kept value (GeometricField.C:1089-1095) and the face carries it on.
                      Restarted at step 10: each code reads its own write, the held face its blend. The fixture runs
                      SIMPLEC, whose first fvc::snGrad(p) (simpleFoam pEqn.H:14) comes before the first p assembly's
                      updateCoeffs, so it reads the constructor's valueFraction 0 and refGrad 0
                      (outletInletFvPatchField.C:78-79, mixedFvPatchField.C:255-263): 0 on those faces. Measured before
                      that was ported, with the start held: outletInlet's restart 5.124e-03 (p internal), inletOutlet's
                      2.979e+04 (p top)
  interFoam runs kStart and omegaSnGrad, which fail with its closure's outletInlet faces fixed at the outletValue from
                      the start or F1's snGrad read from the stored value. Not kStartKE, epsilonStart: they pass either
                      way. rhoSimpleFoam runs omegaSnGrad

rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_ffeprelax
import rows_wfcoeff


def b_outlet_inlet_ustart(fx, base):
    """U's outlet outletInlet at 0.8 of the inlet speed, starting at (0 0 0) and, without a `value`, at the cells'. Wrong:
    the start at the outletValue"""
    u = 0.8 * rows.u_speed(fx)
    oi = 'type outletInlet; outletValue uniform (%r 0 0);' % u
    wrong = [('U', 'outlet', oi + ' value uniform (%r 0 0);' % u)]
    return [rows.arm('U_outlet', 'U', 'outlet', [('U', 'outlet', oi + ' value uniform (0 0 0);')], wrong),
            rows.arm('U_outlet_novalue', 'U', 'outlet', [('U', 'outlet', oi)], wrong)]


def no_predictor(fx):
    """the fixture's fvSolution with momentumPredictor off"""
    text = fixtures.solution(fx, None)
    key = 'PIMPLE { ' if fx['transient'] else 'SIMPLE { '
    if text.count(key) != 1:
        raise SystemExit('rows_oistart: the fixture\'s fvSolution has %d `%s` lines, not 1' % (text.count(key), key))
    return text.replace(key, key + 'momentumPredictor no; ')


def b_outlet_inlet_ustart_no_predictor(fx, base):
    """outletInlet-UStart's arms with momentumPredictor off. Wrong: the start at the outletValue"""
    arms = b_outlet_inlet_ustart(fx, base)
    for a in arms:
        a['system'] = {'fvSolution': no_predictor(fx)}
    return arms


def b_outlet_inlet_uinflow(fx, base):
    """U's outlet outletInlet with every face inflow: the flow reversed. Wrong: zeroGradient on the outlet"""
    u = rows.u_speed(fx)
    rev = 'uniform (%r 0 0)' % -u
    edits = [('U', 'inlet', 'type fixedValue; value %s;' % rev),
             ('U', 'outlet', 'type outletInlet; outletValue uniform (%r 0 0); value %s;' % (u, rev))]
    a = rows.arm('U_outlet', 'U', 'outlet', edits, [('U', 'outlet', 'type zeroGradient;')])
    a['internal'] = {'U': rev}
    return [a]


def b_fixed_mean_outlet_inlet_ustart(fx, base):
    """U's outlet fixedMeanOutletInlet at the inlet speed, starting at (0 0 0). Wrong: the start at the meanValue"""
    u = rows.u_speed(fx)
    fm = 'type fixedMeanOutletInlet; meanValue constant (%r 0 0);' % u
    return [rows.arm('U_outlet', 'U', 'outlet', [('U', 'outlet', fm + ' value uniform (0 0 0);')],
                     [('U', 'outlet', fm + ' value uniform (%r 0 0);' % u)])]


def scalar_start(field, factor):
    def b(fx, base):
        """the field's outlet outletInlet at its inlet value, starting at factor times it. Wrong: the start at the
        outletValue"""
        k, omega, epsilon = fixtures.turbulence_inlet(fx['fluid'])
        v = {'k': k, 'epsilon': epsilon}[field]
        oi = 'type outletInlet; outletValue uniform %r;' % v
        start = [(field, 'outlet', oi + ' value uniform %r;' % (factor * v))]
        return [rows.arm(field + '_outlet', field, 'outlet', start, [(field, 'outlet', oi + ' value uniform %r;' % v)])]
    return b


def b_omega_sngrad(fx, base):
    """k fixed on the outlet at twice its inlet value, omega's outlet outletInlet at twice its inlet value, no `value`.
    Wrong: omega zeroGradient there"""
    k, omega, epsilon = fixtures.turbulence_inlet(fx['fluid'])
    edits = [('k', 'outlet', 'type fixedValue; value uniform %r;' % (2 * k)),
             ('omega', 'outlet', 'type outletInlet; outletValue uniform %r;' % (2 * omega))]
    return [rows.arm('omega_outlet', 'omega', 'outlet', edits, [('omega', 'outlet', 'type zeroGradient;')])]


def b_k_far(fx, base):
    """k's outlet outletInlet at 100 times its inlet value, `value` at the inlet value or none. Wrong: zeroGradient"""
    k, omega, epsilon = fixtures.turbulence_inlet(fx['fluid'])
    oi = 'type outletInlet; outletValue uniform %r;' % (100 * k)
    wrong = [('k', 'outlet', 'type zeroGradient;')]
    return [rows.arm('k_outlet', 'k', 'outlet', [('k', 'outlet', oi + ' value uniform %r;' % k)], wrong),
            rows.arm('k_outlet_novalue', 'k', 'outlet', [('k', 'outlet', oi)], wrong)]


def b_outlet_inlet_pstart(fx, base):
    """p's outlet outletInlet at the fixture's level 0, starting at 0.05 u^2. Wrong: the start at the outletValue"""
    oi = 'type outletInlet; outletValue uniform 0;'
    v = 0.05 * rows.u_speed(fx) ** 2
    return [rows.arm('p_outlet', 'p', 'outlet', [('p', 'outlet', oi + ' value uniform %r;' % v)],
                     [('p', 'outlet', oi + ' value uniform 0;')])]


def b_inlet_outlet_pstart(fx, base):
    """p's top wall inletOutlet, starting at 0.05 u^2. Wrong: no `value`, so the cells'"""
    top = rows.wall(fx)
    io = 'type inletOutlet; inletValue uniform 0;'
    v = 0.05 * rows.u_speed(fx) ** 2
    return [rows.arm('p_' + top, 'p', top, [('p', top, io + ' value uniform %r;' % v)], [('p', top, io)])]


def p_relaxed(builder):
    def b(fx, base):
        return builder(fx, base), {'solution': rows_ffeprelax.relaxed(fx)}
    b.__doc__ = builder.__doc__ + '. p relaxed 0.3'
    return b


def under(model, builder):
    def b(fx, base):
        return builder(fx, base), {'constant': {'turbulenceProperties': rows_wfcoeff.turbulence_properties(model, '')}}
    b.__doc__ = builder.__doc__ + '. Under ' + model
    return b


TYPES = {
    'outletInlet-UStart': ('any', b_outlet_inlet_ustart, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
    'outletInlet-UStartNoPredictor': ('any', b_outlet_inlet_ustart_no_predictor, 'simpleFoam pimpleFoam', False),
    'outletInlet-UInflow': ('lam', b_outlet_inlet_uinflow, 'simpleFoam pimpleFoam', False),
    'fixedMeanOutletInlet-UStart': ('any', b_fixed_mean_outlet_inlet_ustart, 'simpleFoam pimpleFoam', False),
    'outletInlet-kStart': ('ras', scalar_start('k', 10), 'simpleFoam pimpleFoam interFoam', False),
    'outletInlet-omegaSnGrad': ('ras', b_omega_sngrad, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam', False),
    'outletInlet-kFar': ('ras', b_k_far, 'simpleFoam rhoSimpleFoam interFoam', False),
    'outletInlet-kStartKE': ('ke', scalar_start('k', 2), 'simpleFoam pimpleFoam', False),
    'outletInlet-epsilonStart': ('ke', scalar_start('epsilon', 2), 'simpleFoam pimpleFoam', False),
    'outletInlet-kStartRealizableKE': ('ke', under('realizableKE', scalar_start('k', 2)), 'simpleFoam pimpleFoam', False),
    'outletInlet-epsilonStartRealizableKE': ('ke', under('realizableKE', scalar_start('epsilon', 2)), 'pimpleFoam', False),
    'outletInlet-kStartRNGkEpsilon': ('ke', under('RNGkEpsilon', scalar_start('k', 2)), 'simpleFoam pimpleFoam', False),
    'outletInlet-epsilonStartRNGkEpsilon': ('ke', under('RNGkEpsilon', scalar_start('epsilon', 2)), 'simpleFoam pimpleFoam',
                                            False),
    'outletInlet-pStart': ('any', b_outlet_inlet_pstart, 'simpleFoam', False),
    'outletInlet-pStartRelaxed': ('any', p_relaxed(b_outlet_inlet_pstart), 'simpleFoam', True),
    'inletOutlet-pStart': ('any', b_inlet_outlet_pstart, 'simpleFoam pimpleFoam', False),
    'inletOutlet-pStartRelaxed': ('any', p_relaxed(b_inlet_outlet_pstart), 'simpleFoam pimpleFoam', True),
}
