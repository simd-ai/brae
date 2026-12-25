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
  outletInlet-TStart  (rhoSimpleFoam) T's outlet outletInlet, every outlet face outflow. Arm T_outlet: outletValue 300,
                      `value` 200. Arm T_outlet_novalue: outletValue 200, no `value`, so the cells' (300). The thermo
                      is constructed on that start (heThermo.C:79, heRhoThermo.C:102-142): rho and psi on the outlet
                      until the first energy assembly's switch. Wrong: `value` at the outletValue. Started at the
                      outletValue, the default path was 1.2e-02 and 5.4e-03 from OpenFOAM at step 20; from the stored
                      value 3.0e-13 and 6.3e-13. The OF-mirror (BRAE_RHOSIMPLEFOAM_MIRROR=1 or cuda) refuses
                      outletInlet on T by name
  outletInlet-TInflow (rhoSimpleFoam) the channel's flow reversed, every outlet face inflow; T's outlet outletInlet,
                      outletValue 350, no `value`. On inflow the EEqn's Tw.evaluate() gives the pre-solve cell and
                      thermo.correct() keeps it until the next EEqn (mixedEnergyFvPatchScalarField.C:118,
                      heRhoThermo.C:112). Wrong: zeroGradient, T_b from the solved energy. Refused by name under the mirror
  outletInlet-TInflowStart  the same with `value` 200: the stored start on inflow faces, then the lag. Wrong: `value`
                      at the outletValue. Refused by name under the mirror
  interFoam runs kStart and omegaSnGrad, which fail with its closure's outletInlet faces fixed at the outletValue from
                      the start or F1's snGrad read from the stored value. Not kStartKE, epsilonStart: they pass either
                      way. rhoSimpleFoam runs omegaSnGrad

rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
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


MIRROR = 'BRAE_RHOSIMPLEFOAM_MIRROR'


def b_t_start(fx, base):
    """T's outlet outletInlet at 300 with `value` 200, and at 200 with no `value`, so the cells'. Wrong: `value` at the
    outletValue. Refused by name under BRAE_RHOSIMPLEFOAM_MIRROR"""
    oi = 'type outletInlet; outletValue uniform %r;'
    arms = [rows.arm('T_outlet', 'T', 'outlet', [('T', 'outlet', oi % 300.0 + ' value uniform 200;')],
                     [('T', 'outlet', oi % 300.0 + ' value uniform 300;')]),
            rows.arm('T_outlet_novalue', 'T', 'outlet', [('T', 'outlet', oi % 200.0)],
                     [('T', 'outlet', oi % 200.0 + ' value uniform 200;')])]
    for a in arms:
        a['refused_under'] = (MIRROR, r"createFields cannot derive he's boundary condition from T's 'outletInlet'",
                              ('1', 'cpu', 'cuda', '2'))
    return arms


def reversed_flow(fx, a):
    """the arm with the channel's flow reversed, the cells too, so every outlet face is inflow"""
    rev = 'uniform (%r 0 0)' % -rows.u_speed(fx)
    a['edits'] = [('U', 'inlet', 'type fixedValue; value %s;' % rev)] + a['edits']
    a['internal'] = {'U': rev}
    a['refused_under'] = (MIRROR, r"createFields cannot derive he's boundary condition from T's 'outletInlet'",
                          ('1', 'cpu', 'cuda', '2'))
    return a


def b_t_inflow(fx, base):
    """T's outlet outletInlet at 350 with every face inflow, no `value`. Wrong: zeroGradient"""
    oi = 'type outletInlet; outletValue uniform 350;'
    return [reversed_flow(fx, rows.arm('T_outlet', 'T', 'outlet', [('T', 'outlet', oi)],
                                       [('T', 'outlet', 'type zeroGradient;')]))]


def b_t_inflow_start(fx, base):
    """T's outlet outletInlet at 350 with every face inflow, `value` 200. Wrong: `value` at the outletValue"""
    oi = 'type outletInlet; outletValue uniform 350;'
    return [reversed_flow(fx, rows.arm('T_outlet', 'T', 'outlet', [('T', 'outlet', oi + ' value uniform 200;')],
                                       [('T', 'outlet', oi + ' value uniform 350;')]))]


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
    'outletInlet-TStart': ('ras', b_t_start, 'rhoSimpleFoam', False),
    'outletInlet-TInflow': ('ras', b_t_inflow, 'rhoSimpleFoam', False),
    'outletInlet-TInflowStart': ('ras', b_t_inflow_start, 'rhoSimpleFoam', False),
    'outletInlet-kStartKE': ('ke', scalar_start('k', 2), 'simpleFoam pimpleFoam', False),
    'outletInlet-epsilonStart': ('ke', scalar_start('epsilon', 2), 'simpleFoam pimpleFoam', False),
    'outletInlet-kStartRealizableKE': ('ke', under('realizableKE', scalar_start('k', 2)), 'simpleFoam pimpleFoam', False),
    'outletInlet-epsilonStartRealizableKE': ('ke', under('realizableKE', scalar_start('epsilon', 2)), 'pimpleFoam', False),
    'outletInlet-kStartRNGkEpsilon': ('ke', under('RNGkEpsilon', scalar_start('k', 2)), 'simpleFoam pimpleFoam', False),
    'outletInlet-epsilonStartRNGkEpsilon': ('ke', under('RNGkEpsilon', scalar_start('epsilon', 2)), 'simpleFoam pimpleFoam',
                                            False),
}
