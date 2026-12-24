"""kOmegaSSTLM's fixture and rows (unit LM). The kOmegaSST channel made kOmegaSSTLM: ReThetat and gammaInt fixed at the
inlet, zeroGradient on the walls and the outlet; div(phi,ReThetat) and div(phi,gammaInt) upwind, `bounded` as div(phi,U)
is (pimpleFoam's driver takes no other); their solves the other fields' tight ones.

kOmegaSSTLM::correct() runs kOmegaSST's correct() first, then the transition equations (kOmegaSSTLM.C:608-611).

  kOmegaSSTLM-inlet   the two transition scalars fixed at the inlet. Their laplacians take DReThetatEff's and
                      DgammaIntEff's patch values there, sigmaThetat (nut + nu) and nut + nu from nut's patch value
                      (kOmegaSSTLM.C:538, :574; kOmegaSSTLM.H:266-289). Wrong: both zeroGradient at the inlet
  outletInlet-kStartLM  k's and omega's outlet outletInlet at twice their inlet values, no `value` (the cells'). F1 is
                      evaluated on the patch as max(F1, F3) (kOmegaSSTLM.C:42-52). Wrong: k zeroGradient at the outlet. It
                      cannot see where k's updateCoeffs runs: its stored value is the cells', so F1's snGrad of k is 0 there
                      whether k switched before F1 or at kEqn
  turbulentIntensityKineticEnergyInlet-LM  k's inlet the kOmegaSST row's turbulentIntensityKineticEnergyInlet, omega's
                      inlet fixed at twice the cells', so that F1 reads k's snGrad there. F1's patch half takes it under the
                      coefficients k's last updateCoeffs left, which runs at kEqn after omega's solve (kOmegaSSTBase.C:557-562,
                      :600): at the first iteration the constructor's valueFraction 0, so 0
                      (turbulentIntensityKineticEnergyInletFvPatchScalarField.C:96-98). CDkOmega is that times omega's
                      snGrad, 0 from the uniform start unless omega's face is off the cells' value. Wrong: k fixed at the
                      fixture's inlet k
  outletInlet-omegaSnGradLM  k fixed at the outlet at twice its inlet value, omega's outlet outletInlet at twice its inlet
                      value with no `value`: at the first iteration omega's snGrad in F1's CDkOmega is (outletValue -
                      omega_c) deltaCoeffs, its coefficients updated at the top of correct() (kOmegaSSTBase.C:541), while
                      its stored value is still the cells'. Wrong: omega zeroGradient at the outlet
  zeroGradient-inflowLM  (pimpleFoam) ReThetat, then gammaInt, zeroGradient at the inlet, every face inflow, in a case
                      that names no relaxation factor. fvMatrix::relax() then leaves each transition equation as assembled
                      (fvMatrix.C:1250-1263); relax(1) would not, the inflow face's convective coefficient being negative
                      (fvMatrix.C:1150, :1238, :1245). gammaInt's cells start at half its inlet value: from that value
                      the fixture cannot tell its two forms apart. Wrong: fixed at the inlet value

rows.py reads TYPES here (unit_types).
"""
import re

import fixtures
import rows
import rows_wfcoeff

RE_IN = 100.0
GAMMA_IN = 1.0


def lm_fields(fx):
    out = {}
    for name, v in (('ReThetat', RE_IN), ('gammaInt', GAMMA_IN)):
        out[name] = dict(cls='volScalarField', dims='[0 0 0 0 0 0 0]', internal='uniform %r' % v, patches={
            'inlet': 'type fixedValue; value uniform %r;' % v, 'outlet': 'type zeroGradient;',
            'top': 'type zeroGradient;', 'bottom': 'type zeroGradient;', 'frontAndBack': 'type empty;'})
    return out


def lm_system(fx):
    s = fixtures.schemes(fx, None)
    line = '    div(phi,omega) bounded Gauss upwind;\n'
    if s.count(line) != 1:
        raise SystemExit('rows_lm: the fixture\'s fvSchemes has %d `%s` lines, not 1' % (s.count(line), line.strip()))
    scheme = 'bounded Gauss upwind' if not fx['transient'] else 'Gauss upwind'
    s = s.replace(line, line + '    div(phi,ReThetat) %s;\n    div(phi,gammaInt) %s;\n' % (scheme, scheme))
    v = fixtures.solution(fx, None)
    key = '"(U|k|omega|epsilon)(|Final)"'
    if v.count(key) != 1:
        raise SystemExit('rows_lm: the fixture\'s fvSolution has %d `%s` entries, not 1' % (v.count(key), key))
    v = v.replace(key, '"(U|k|omega|epsilon|ReThetat|gammaInt)(|Final)"')
    return {'fvSchemes': s, 'fvSolution': v}


def under_lm(builder):
    def b(fx, base):
        return builder(fx, base), {
            'constant': {'turbulenceProperties': rows_wfcoeff.turbulence_properties('kOmegaSSTLM', '')},
            'fields': lm_fields(fx), 'system': lm_system(fx)}
    b.__doc__ = builder.__doc__ + '. Under kOmegaSSTLM'
    return b


def b_lm_inlet(fx, base):
    """ReThetat and gammaInt fixed at the inlet. Wrong: both zeroGradient there"""
    edits = [('ReThetat', 'inlet', 'type fixedValue; value uniform %r;' % RE_IN),
             ('gammaInt', 'inlet', 'type fixedValue; value uniform %r;' % GAMMA_IN)]
    wrong = [('ReThetat', 'inlet', 'type zeroGradient;'), ('gammaInt', 'inlet', 'type zeroGradient;')]
    return [rows.arm('ReThetat_inlet', 'ReThetat', 'inlet', edits, wrong)]


def b_k_start_lm(fx, base):
    """k's and omega's outlet outletInlet at twice their inlet values, no `value`. Wrong: k zeroGradient there"""
    k, omega, epsilon = fixtures.turbulence_inlet(fx['fluid'])
    edits = [('k', 'outlet', 'type outletInlet; outletValue uniform %r;' % (2 * k)),
             ('omega', 'outlet', 'type outletInlet; outletValue uniform %r;' % (2 * omega))]
    return [rows.arm('k_outlet', 'k', 'outlet', edits, [('k', 'outlet', 'type zeroGradient;')])]


def b_k_intensity_lm(fx, base):
    """k's inlet a turbulentIntensityKineticEnergyInlet at twice the fixture's intensity, omega's inlet fixed at twice the
    cells'. Wrong: k fixed at the fixture's inlet k"""
    k, omega, epsilon = fixtures.turbulence_inlet(fx['fluid'])
    edits = [('k', 'inlet', 'type turbulentIntensityKineticEnergyInlet; intensity 0.1; value uniform 1;'),
             ('omega', 'inlet', 'type fixedValue; value uniform %r;' % (2 * omega))]
    return [rows.arm('k_inlet', 'k', 'inlet', edits,
                     [('k', 'inlet', 'type fixedValue; value %s;' % rows.base_value(base, 'k', 'inlet'))])]


def b_omega_sngrad_lm(fx, base):
    """k fixed at the outlet at twice its inlet value, omega's outlet outletInlet at twice its inlet value, no `value`.
    Wrong: omega zeroGradient there"""
    k, omega, epsilon = fixtures.turbulence_inlet(fx['fluid'])
    edits = [('k', 'outlet', 'type fixedValue; value uniform %r;' % (2 * k)),
             ('omega', 'outlet', 'type outletInlet; outletValue uniform %r;' % (2 * omega))]
    return [rows.arm('omega_outlet', 'omega', 'outlet', edits, [('omega', 'outlet', 'type zeroGradient;')])]


def b_inflow_zero_gradient_lm(fx, base):
    """ReThetat, then gammaInt, zeroGradient at the inlet, no relaxationFactors. Wrong: fixed at the inlet value"""
    v, n = re.subn(r'relaxationFactors \{.*\}\n', '', lm_system(fx)['fvSolution'])
    if n != 1:
        raise SystemExit('rows_lm: the fixture\'s fvSolution has %d relaxationFactors lines, not 1' % n)
    arms = []
    for name, value in (('ReThetat', RE_IN), ('gammaInt', GAMMA_IN)):
        a = rows.arm(name + '_inlet', name, 'inlet', [(name, 'inlet', 'type zeroGradient;')],
                     [(name, 'inlet', 'type fixedValue; value uniform %r;' % value)])
        a['system'] = {'fvSolution': v}
        if name == 'gammaInt':
            a['internal'] = {'gammaInt': 'uniform %r' % (0.5 * value)}
        arms.append(a)
    return arms


TYPES = {
    'kOmegaSSTLM-inlet': ('ras', under_lm(b_lm_inlet), 'simpleFoam pimpleFoam', False),
    'outletInlet-kStartLM': ('ras', under_lm(b_k_start_lm), 'simpleFoam pimpleFoam', False),
    'turbulentIntensityKineticEnergyInlet-LM': ('ras', under_lm(b_k_intensity_lm), 'simpleFoam pimpleFoam', False),
    'outletInlet-omegaSnGradLM': ('ras', under_lm(b_omega_sngrad_lm), 'simpleFoam pimpleFoam', False),
    'zeroGradient-inflowLM': ('ras', under_lm(b_inflow_zero_gradient_lm), 'pimpleFoam', False),
}
