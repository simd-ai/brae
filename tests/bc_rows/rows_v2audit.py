"""simpleFoam's arms the rebuilt driver (BRAE_SIMPLEFOAM_V2=1) refuses by name: under it each must stop with the regex
here, its default-path gate unchanged. The driver's own refusals of what it runs off OpenFOAM (simpleFoamV2.cu,
refuseV2Unvalidated), and the four stop arms it refuses earlier by another name. CONTROL
BRAE_CONTROL_V2_UNVALIDATED_UNREFUSED=1 runs them, as before, and turns the refusal arms red.

rows.py's spec() applies REFUSED_UNDER and RESTART_REFUSED_UNDER to the simpleFoam rows (row_gate.py's
`restart_refused_under`: the first run is gated, the restart must be refused).

Its own rows (TYPES), simpleFoam only, each an ordinary row on the default path:
  atmBoundaryLayerInletVelocity-noValue, atmBoundaryLayerInletEpsilon-noValue  rows.py's atmospheric inlet without the
      `value` entries, the form OpenFOAM's initABL takes (atmBoundaryLayerInletVelocityFvPatchVectorField.C:71-79). Refused
      under the driver by class.
  slip-wallSST, slip-wallSSTNutZg, slip-wallSSTNutk, slip-wallKE, slip-wallKENutk  the top wall slip under kOmegaSST or
      kEpsilon, nut calculated (zeroGradient, nutkWallFunction) there. Refused.
  calculated-nutWallSST, zeroGradient-nutWallSST, fixedValue-nutWallSST, and their kEpsilon rows (KE)  the top wall
      noSlip, its nut no wall function. Refused.
  nutkWallFunction-SA, nutLowReWallFunction-SA  SpalartAllmaras with that wall function on both walls. Refused (the
      default path refuses nutkWallFunction too).
  calculated-nutWallSA, fixedValue-nutWallSA, slip-wallSA  SpalartAllmaras' top wall with that nut, or slip. Run.
  relaxationFactors-zeroNoSlip  U's equation factor 0 on the fixture's own walls: the driver skips the relaxation as
      fvMatrix.C:1104 does and runs it. CONTROL BRAE_CONTROL_V2_REFUSE_U_RELAX_ZERO=1 refuses it, as before.
  inletOutlet-UStartRealizableKE-nutZg  inletOutlet-UStartRealizableKE's arms and one starting at the cells, nut
      zeroGradient on the inlet and outlet. Refused under realizableKE by class.
  uniformNormalFixedValue-noValueRestart  the inlet without `value`, restarted from its own write, whose `value` is the
      condition's evaluation: run. CONTROL BRAE_CONTROL_V2_START_BY_PRESENCE=1 refuses the restart, as before.
  outletInlet-startAtOutletValue  U's and k's outlet outletInlet starting at their outletValue, off the cells: U's refused,
      k's run. BRAE_CONTROL_V2_START_BY_PRESENCE=1 refuses k's too.
  outletInlet-UStartPatternKey, realizableKE-calculatedNutPatternKey  a refused entry keyed by a pattern, resolved to its
      patches as OpenFOAM does. CONTROL BRAE_CONTROL_V2_REFUSAL_EXACT_KEY=1 skips it, as before.
  nutUSpaldingWallFunction-coeffsSA  SpalartAllmaras with both walls' Spalding law at kappa 0.38 and E 8. Run with the
      walls' own coefficients. CONTROL BRAE_CONTROL_V2_NUT_FACE_COEFFS_MODEL=1: the model's, as before.
"""

import fixtures
import rows
import rows_rkeheld
import rows_smisc
import rows_wfcoeff

VAR = 'BRAE_SIMPLEFOAM_V2'
NUTK = 'type nutkWallFunction; value uniform 0;'
SPAL = 'type nutUSpaldingWallFunction; value uniform 0;'


def off(field, patch, cls):
    return "%s patch '%s' is `%s`, which this driver runs off OpenFOAM" % (field, patch, cls)


def held(field, patch, cls):
    return "%s patch '%s' is `%s` with a `value`, which OpenFOAM keeps" % (field, patch, cls)


def held_off(field, patch, cls):
    return "%s patch '%s' is `%s` with a `value` off its first update" % (field, patch, cls)


def oi_start(field, patch):
    if field in ('U', 'p'):
        return "%s patch '%s' is `outletInlet` starting off its cells or its outletValue" % (field, patch)
    return "%s patch '%s' is `outletInlet` starting off its outletValue" % (field, patch)


def rke_u(patch, cls):
    return "U patch '%s' is `%s` under realizableKE, which this driver runs off OpenFOAM" % (patch, cls)


def sst_wall(field, patch, cls, model='kOmegaSST'):
    return "%s patch '%s' is `%s` on a wall under %s" % (field, patch, cls, model)


def sa_wall_fn(cls):
    return "nut patch 'top' is `%s` under SpalartAllmaras, which this driver runs as nutUSpaldingWallFunction" % cls


def sst_start(patch, cls):
    return "U patch '%s' is `%s` starting off its cells under" % (patch, cls)


def fsv_start(patch):
    return "U patch '%s' is `freestreamVelocity` starting off its freestreamValue" % patch


ABL = off('U', 'inlet', 'atmBoundaryLayerInletVelocity')
RKE = "nut patch 'inlet' is `calculated` under realizableKE"
LOWRE = "epsilon patch 'top' is `epsilonWallFunction` with lowReCorrection"
WEDGE = "patch `front` is a wedge"
P_RELAXED = "p patch 'outlet' is `outletInlet` under the p field factor"
# the stop arms, which the driver refuses before its own start-up check
FAN = r"simpleFoam \(mirror createFields\) builds p patch 'outlet' of type 'fanPressure'"
TABULATED = r"nutTabulatedWallFunction on patch top: this solver's turbulence closure does not evaluate it"

REFUSED_UNDER = {
    ('atmBoundaryLayerInletEpsilon', 'epsilon_inlet'): ABL,
    ('atmBoundaryLayerInletEpsilon-zDirScaled', 'epsilon_inlet'): ABL,
    ('atmBoundaryLayerInletK', 'k_inlet'): ABL,
    ('atmBoundaryLayerInletK-useImplicit', 'k_inlet_useImplicit'): ABL,
    ('atmBoundaryLayerInletK-zDirScaled', 'k_inlet'): ABL,
    ('atmBoundaryLayerInletOmega', 'omega_inlet'): ABL,
    ('atmBoundaryLayerInletOmega-zDirScaled', 'omega_inlet'): ABL,
    ('atmBoundaryLayerInletVelocity', 'U_inlet'): ABL,
    ('atmBoundaryLayerInletVelocity-negativeUref', 'U_inlet'): ABL,
    ('atmBoundaryLayerInletVelocity-zDirScaled', 'U_inlet'): ABL,
    ('cylindricalInletVelocity', 'U_inlet'): held_off('U', 'inlet', 'cylindricalInletVelocity'),
    ('epsilonWallFunction-coeffsLowRe', 'epsilon_lowRe_E'): LOWRE,
    ('epsilonWallFunction-lowReCorrection', 'epsilon_walls_lowRe'): LOWRE,
    ('fanPressure-curveNoType', 'p_fan'): FAN,
    ('fanPressure-outOfBoundsError', 'p_fan'): FAN,
    ('fanPressure-tableOrder', 'p_fan'): FAN,
    ('fixedFluxExtrapolatedPressure', 'p_top'): off('p', 'top', 'fixedFluxExtrapolatedPressure'),
    ('fixedFluxExtrapolatedPressure-pRelaxed', 'p_top'): off('p', 'top', 'fixedFluxExtrapolatedPressure'),
    ('fixedNormalInletOutletVelocity', 'U_inlet_fixTangentialInflow'):
        off('U', 'inlet', 'fixedNormalInletOutletVelocity'),
    ('fixedNormalInletOutletVelocity', 'U_inlet_fixTangentialInflow_true'):
        off('U', 'inlet', 'fixedNormalInletOutletVelocity'),
    ('fixedNormalInletOutletVelocity', 'U_outlet'): off('U', 'outlet', 'fixedNormalInletOutletVelocity'),
    ('fixedNormalSlip', 'U_top'): off('U', 'top', 'fixedNormalSlip'),
    ('freestream', 'U_top'): off('U', 'top', 'freestream'),
    ('freestream-freestreamBC', 'U_top_fixed'): off('U', 'top', 'freestream'),
    ('freestream-freestreamBC', 'U_top_mapped'): off('U', 'top', 'freestream'),
    ('freestream-freestreamBC', 'k_top'): off('U', 'top', 'freestream'),
    ('freestream-restart', 'U_top'): off('U', 'top', 'freestream'),
    ('freestreamVelocity-UStartLimited', 'U_outlet'): fsv_start('outlet'),
    ('freestreamVelocity-UStartLimited', 'U_outlet_nutzg'): fsv_start('outlet'),
    ('freestreamVelocity-UStartLimitedRealizableKE', 'U_outlet'): RKE,
    ('freestreamVelocity-UStartLimitedRealizableKE', 'U_outlet_nutzg'): RKE,
    ('freestreamVelocity-realizableKE', 'U_top'): RKE,
    ('inletOutlet-UStartLimited', 'U_outlet'): sst_start('outlet', 'inletOutlet'),
    ('inletOutlet-UStartLimited', 'U_outlet_nutzg'): sst_start('outlet', 'inletOutlet'),
    ('inletOutlet-UStartLimitedRealizableKE', 'U_outlet'): RKE,
    ('inletOutlet-UStartLimitedRealizableKE', 'U_outlet_nutzg'): RKE,
    ('inletOutlet-UStartRealizableKE', 'U_outlet_backflow'): RKE,
    ('inletOutlet-UStartRealizableKE', 'U_outlet_value'): RKE,
    ('inletOutlet-UStartRealizableKE-nutU', 'U_outlet_backflow'): RKE,
    ('inletOutlet-UStartRealizableKE-nutU', 'U_outlet_value'): RKE,
    ('nutTabulatedWallFunction-outOfTable', 'nut_out_of_table'): TABULATED,
    ('nutUBlendedWallFunction-realizableKE', 'nut_calculated'): RKE,
    ('nutUSpaldingWallFunction-realizableKE', 'nut_calculated'): RKE,
    ('nutUWallFunction-realizableKE', 'nut_calculated'): RKE,
    ('outletInlet-UStart', 'U_outlet'): oi_start('U', 'outlet'),
    ('outletInlet-UStart', 'U_outlet_novalue'): oi_start('U', 'outlet'),
    ('outletInlet-UStartLimited', 'U_outlet'): oi_start('U', 'outlet'),
    ('outletInlet-UStartLimited', 'U_outlet_nutzg'): oi_start('U', 'outlet'),
    ('outletInlet-UStartNoPredictor', 'U_outlet'): oi_start('U', 'outlet'),
    ('outletInlet-UStartNoPredictor', 'U_outlet_novalue'): oi_start('U', 'outlet'),
    ('outletInlet-UStartRealizableKE', 'U_outlet'): oi_start('U', 'outlet'),
    ('outletInlet-UStartRealizableKE', 'U_outlet_novalue'): oi_start('U', 'outlet'),
    ('outletInlet-epsilonStart', 'epsilon_outlet'): oi_start('epsilon', 'outlet'),
    ('outletInlet-kStart', 'k_outlet'): oi_start('k', 'outlet'),
    ('outletInlet-kStartKE', 'k_outlet'): oi_start('k', 'outlet'),
    ('outletInlet-kStartLM', 'k_outlet'): oi_start('k', 'outlet'),
    ('outletInlet-kStartRealizableKE', 'k_outlet'): oi_start('k', 'outlet'),
    ('outletInlet-omegaSnGrad', 'omega_outlet'): oi_start('omega', 'outlet'),
    ('outletInlet-omegaSnGradLM', 'omega_outlet'): oi_start('omega', 'outlet'),
    ('outletInlet-pRelaxed', 'p_outlet'): P_RELAXED,
    ('partialSlip', 'U_top'): off('U', 'top', 'partialSlip'),
    ('partialSlip', 'U_top_refValue'): off('U', 'top', 'partialSlip'),
    ('permeableAlphaPressureInletOutletVelocity', 'U_inlet'):
        off('U', 'inlet', 'permeableAlphaPressureInletOutletVelocity'),
    ('pressureInletOutletParSlipVelocity', 'U_inlet'): off('U', 'inlet', 'pressureInletOutletParSlipVelocity'),
    ('pressureInletOutletVelocity', 'U_top'): sst_start('top', 'pressureInletOutletVelocity'),
    ('pressureInletOutletVelocity-realizableKE', 'U_top'): RKE,
    ('realizableKECoeffs-flat', 'flat'): RKE,
    ('realizableKECoeffs-wallKappaE', 'model_kappa_E'): RKE,
    ('relaxationFactors-zero', 'U_top'): sst_wall('U', 'top', 'slip'),
    ('rotatingWallVelocity', 'U_top'): held_off('U', 'top', 'rotatingWallVelocity'),
    ('rotatingWallVelocity-restart', 'U_top'): held_off('U', 'top', 'rotatingWallVelocity'),
    ('swirlInletVelocity', 'U_inlet'): held_off('U', 'inlet', 'swirlInletVelocity'),
    ('swirlInletVelocity-radiusForms', 'U_inlet_radial'): held_off('U', 'inlet', 'swirlInletVelocity'),
    ('swirlInletVelocity-radiusForms', 'U_inlet_tangential'): held_off('U', 'inlet', 'swirlInletVelocity'),
    ('swirlInletVelocity-tableBounds', 'U_inlet'): held_off('U', 'inlet', 'swirlInletVelocity'),
    ('uniformDensityHydrostaticPressure', 'p_outlet'): off('p', 'outlet', 'uniformDensityHydrostaticPressure'),
    ('uniformDensityHydrostaticPressure_skew', 'p_outlet'): off('p', 'outlet', 'uniformDensityHydrostaticPressure'),
    ('uniformDensityHydrostaticPressure_skew', 'p_outlet_relaxed'):
        off('p', 'outlet', 'uniformDensityHydrostaticPressure'),
    ('uniformFixedGradient', 'U_outlet'): held('U', 'outlet', 'uniformFixedGradient'),
    ('uniformFixedGradient', 'p_inlet'): held('p', 'inlet', 'uniformFixedGradient'),
    ('uniformFixedGradient-UHeldRealizableKE', 'U_outlet'): held('U', 'outlet', 'uniformFixedGradient'),
    ('uniformInletOutlet', 'U_inlet'): off('U', 'inlet', 'uniformInletOutlet'),
    ('uniformMixed', 'p_inlet'): held('p', 'inlet', 'uniformMixed'),
    ('uniformMixed', 'p_inlet_gradient'): held('p', 'inlet', 'uniformMixed'),
    ('uniformMixed-UHeld', 'U_outlet'): held('U', 'outlet', 'uniformMixed'),
    ('uniformMixed-UHeld', 'U_outlet_gradient'): held('U', 'outlet', 'uniformMixed'),
    ('uniformMixed-UHeldRealizableKE', 'U_outlet'): held('U', 'outlet', 'uniformMixed'),
    ('uniformMixed-UHeldRealizableKE', 'U_outlet_gradient'): held('U', 'outlet', 'uniformMixed'),
    ('uniformMixed-UHeldRealizableKE-nutU', 'U_outlet'): held('U', 'outlet', 'uniformMixed'),
    ('uniformMixed-UHeldRealizableKE-nutU', 'U_outlet_gradient'): held('U', 'outlet', 'uniformMixed'),
    ('uniformMixed-pRelaxed', 'p_inlet'): held('p', 'inlet', 'uniformMixed'),
    ('uniformMixed-pRelaxed', 'p_inlet_gradient'): held('p', 'inlet', 'uniformMixed'),
    ('uniformNormalFixedValue', 'U_inlet'): held_off('U', 'inlet', 'uniformNormalFixedValue'),
    ('uniformNormalFixedValue-restart', 'U_inlet'): held_off('U', 'inlet', 'uniformNormalFixedValue'),
    ('uniformTotalPressure', 'p_inlet'): off('p', 'inlet', 'uniformTotalPressure'),
    ('uniformTotalPressure-p0Sine', 'p_inlet_p0Sine'): off('p', 'inlet', 'uniformTotalPressure'),
    ('uniformTotalPressure-tableBounds', 'p_inlet'): off('p', 'inlet', 'uniformTotalPressure'),
    ('wedge', 'U_sides'): WEDGE,
}

# this module's rows
REFUSED_UNDER.update({
    ('atmBoundaryLayerInletVelocity-noValue', 'U_inlet'): ABL,
    ('atmBoundaryLayerInletEpsilon-noValue', 'epsilon_inlet'): ABL,
    ('slip-wallSST', 'U_top'): sst_wall('U', 'top', 'slip'),
    ('slip-wallSSTNutZg', 'U_top'): sst_wall('U', 'top', 'slip'),
    ('calculated-nutWallSST', 'nut_top'): sst_wall('nut', 'top', 'calculated'),
    ('zeroGradient-nutWallSST', 'nut_top'): sst_wall('nut', 'top', 'zeroGradient'),
    ('fixedValue-nutWallSST', 'nut_top'): sst_wall('nut', 'top', 'fixedValue'),
    ('slip-wallSSTNutk', 'U_top'): sst_wall('U', 'top', 'slip'),
    ('slip-wallKE', 'U_top'): sst_wall('U', 'top', 'slip', 'kEpsilon'),
    ('slip-wallKENutk', 'U_top'): sst_wall('U', 'top', 'slip', 'kEpsilon'),
    ('calculated-nutWallKE', 'nut_top'): sst_wall('nut', 'top', 'calculated', 'kEpsilon'),
    ('zeroGradient-nutWallKE', 'nut_top'): sst_wall('nut', 'top', 'zeroGradient', 'kEpsilon'),
    ('fixedValue-nutWallKE', 'nut_top'): sst_wall('nut', 'top', 'fixedValue', 'kEpsilon'),
    ('nutkWallFunction-SA', 'nut_walls'): sa_wall_fn('nutkWallFunction'),
    ('nutLowReWallFunction-SA', 'nut_walls'): sa_wall_fn('nutLowReWallFunction'),
    ('inletOutlet-UStartRealizableKE-nutZg', 'U_outlet_value'): rke_u('outlet', 'inletOutlet'),
    ('inletOutlet-UStartRealizableKE-nutZg', 'U_outlet_backflow'): rke_u('outlet', 'inletOutlet'),
    ('inletOutlet-UStartRealizableKE-nutZg', 'U_outlet_cells'): rke_u('outlet', 'inletOutlet'),
    ('outletInlet-startAtOutletValue', 'U_outlet'): oi_start('U', 'outlet'),
    ('outletInlet-UStartPatternKey', 'U_outlet'): oi_start('U', 'outlet'),
    ('realizableKE-calculatedNutPatternKey', 'nut_io'): RKE,
})

# the start is right, a restart from brae's own write starts the face off its freestreamValue
RESTART_REFUSED_UNDER = {
    ('freestreamVelocity-restart', 'U_top'): fsv_start('top'),
}


def annotate(typ, arms):
    """the row's arms with this table's refusals under VAR, an arm's own `refused_under` kept"""
    for a in arms:
        rx = REFUSED_UNDER.get((typ, a['name']))
        if rx and not a.get('refused_under'):
            a['refused_under'] = (VAR, rx)
        rr = RESTART_REFUSED_UNDER.get((typ, a['name']))
        if rr:
            a['restart_refused_under'] = (VAR, rr)
    return arms


def b_abl_novalue(field):
    def b(fx, base):
        """rows.py's atmospheric inlet without the `value` entries. Wrong: fixedValue at the fixture's uniform inlet value"""
        abl = rows.ABL % rows.u_speed(fx)
        e = []
        for f, t in (('U', 'atmBoundaryLayerInletVelocity'), ('k', 'atmBoundaryLayerInletK'),
                     ('omega', 'atmBoundaryLayerInletOmega'), ('epsilon', 'atmBoundaryLayerInletEpsilon')):
            if f in base:
                e.append((f, 'inlet', 'type %s; %s' % (t, abl)))
        return [rows.arm(field + '_inlet', field, 'inlet', e,
                         [(field, 'inlet', 'type fixedValue; value %s;' % rows.base_value(base, field, 'inlet'))])]
    return b


def b_slip_wall(nut_entry):
    def b(fx, base):
        """the top wall slip, the rest zeroGradient there, nut %s. Wrong: noSlip"""
        p = 'top'
        e = [x if x[0] != 'nut' else ('nut', p, nut_entry) for x in rows.open_patch(base, fx, p, 'type slip;')]
        return [rows.arm('U_top', 'U', p, e, [('U', p, 'type noSlip;')], {p: 'wall'})]
    b.__doc__ = b.__doc__ % nut_entry
    return b


def b_nut_wall(entry):
    def b(fx, base):
        """the top wall noSlip with its wall functions on k and omega or epsilon, its nut %s. Wrong: nutkWallFunction"""
        p = 'top'
        return [rows.arm('nut_top', 'nut', p, [('nut', p, entry)], [('nut', p, NUTK)])]
    b.__doc__ = b.__doc__ % entry
    return b


b_nut_calculated_wall = b_nut_wall('type calculated; value uniform 0;')


def b_relax_zero_noslip(fx, base):
    """U's equation factor 0 (consistent no) on the fixture's own walls. Wrong: the factor 1, which these walls leave at
    round-off, so the arm's premise is the run against the fixture's factor 0.9"""
    a = rows.arm('U_relax0', 'U', None, [], [])
    a['system'] = {'fvSolution': rows_smisc.with_relaxation(fx, rows_smisc.zero_factors(fx, 0))}
    a['wrong_system'] = {'fvSolution': fixtures.solution(fx, None)}
    return [a]


def b_rke_start_nutzg(fx, base):
    """inletOutlet-UStartRealizableKE's arms and one whose value is the cells', nut zeroGradient on the inlet and outlet.
    Wrong: the outlet's start at 0, or fixedValue 0"""
    u = rows.u_speed(fx)
    zg = [('nut', 'inlet', 'type zeroGradient;'), ('nut', 'outlet', 'type zeroGradient;')]
    io = 'type inletOutlet; inletValue uniform (0 0 0); value uniform (%r 0 0);'
    w = [('U', 'outlet', io % 0.0)]
    return [rows.arm('U_outlet_value', 'U', 'outlet', zg + [('U', 'outlet', io % (1.2 * u))], w),
            rows.arm('U_outlet_backflow', 'U', 'outlet', zg + [('U', 'outlet', io % (-0.2 * u))], w),
            rows.arm('U_outlet_cells', 'U', 'outlet', zg + [('U', 'outlet', io % u)],
                     [('U', 'outlet', 'type fixedValue; value uniform (0 0 0);')])]


def b_unfv_novalue(fx, base):
    """rows.py's uniformNormalFixedValue arm without the `value` entry. Wrong: fixedValue at the fixture's inlet"""
    u = rows.u_speed(fx)
    return [rows.arm('U_inlet', 'U', 'inlet', [('U', 'inlet', 'type uniformNormalFixedValue; uniformValue constant %r;'
                                                 % (-1.2 * u))],
                     [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % u)])]


def b_oi_at_outlet_value(fx, base):
    """U's and k's outlet outletInlet with `value` at their outletValue, off the cells: U at 0.8 of the speed, k at twice
    the cells'. Wrong: no `value`, the cells'"""
    u = 0.8 * rows.u_speed(fx)
    k, omega, epsilon = fixtures.turbulence_inlet(fx['fluid'])
    oiu = 'type outletInlet; outletValue uniform (%r 0 0);' % u
    oik = 'type outletInlet; outletValue uniform %r;' % (2 * k)
    return [rows.arm('U_outlet', 'U', 'outlet', [('U', 'outlet', oiu + ' value uniform (%r 0 0);' % u)],
                     [('U', 'outlet', oiu)]),
            rows.arm('k_outlet', 'k', 'outlet', [('k', 'outlet', oik + ' value uniform %r;' % (2 * k))],
                     [('k', 'outlet', oik)])]


def b_oi_pattern_key(fx, base):
    """outletInlet-UStart's first arm, U's outlet entry keyed by the pattern "(outlet)". Wrong: the start at the
    outletValue"""
    u = 0.8 * rows.u_speed(fx)
    oi = 'type outletInlet; outletValue uniform (%r 0 0);' % u
    key = '"(outlet)"'
    return [rows.arm('U_outlet', 'U', 'outlet', [('U', 'outlet', None), ('U', key, oi + ' value uniform (0 0 0);')],
                     [('U', key, oi + ' value uniform (%r 0 0);' % u)])]


def b_rke_pattern_nut(fx, base):
    """the inlet's and outlet's calculated nut keyed by the pattern "(inlet|outlet)". Wrong: the same entry zeroGradient"""
    key = '"(inlet|outlet)"'
    return [rows.arm('nut_io', 'nut', 'inlet', [('nut', 'inlet', None), ('nut', 'outlet', None),
                                                 ('nut', key, 'type calculated; value uniform 0;')],
                     [('nut', key, 'type zeroGradient;')])]


def sa_extra(fx):
    """SpalartAllmaras on the fixture: nuTilda 4 nu at the inlet, 0 on the walls, its schemes and solver beside omega's"""
    nt = 4e-05
    fields = {'nuTilda': dict(cls='volScalarField', dims=fixtures.DIMS['nut'], internal='uniform %r' % nt, patches={
        'inlet': 'type fixedValue; value uniform %r;' % nt, 'outlet': 'type zeroGradient;',
        'top': 'type fixedValue; value uniform 0;', 'bottom': 'type fixedValue; value uniform 0;',
        'frontAndBack': 'type empty;'})}
    sch = fixtures.schemes(fx, None)
    line = '    div(phi,omega) bounded Gauss upwind;\n'
    if sch.count(line) != 1:
        raise SystemExit('rows_v2audit: the fixture\'s fvSchemes has %d `%s` lines, not 1' % (sch.count(line), line.strip()))
    sch = sch.replace(line, line + '    div(phi,nuTilda) bounded Gauss upwind;\n')
    sol = fixtures.solution(fx, None)
    key = '"(U|k|omega|epsilon)(|Final)"'
    if sol.count(key) != 1:
        raise SystemExit('rows_v2audit: the fixture\'s fvSolution has %d `%s` entries, not 1' % (sol.count(key), key))
    sol = sol.replace(key, '"(U|k|omega|epsilon|nuTilda)(|Final)"')
    return {'constant': {'turbulenceProperties': rows_wfcoeff.turbulence_properties('SpalartAllmaras', '')},
            'fields': fields, 'system': {'fvSchemes': sch, 'fvSolution': sol}, 'compare': ['U', 'p', 'nut', 'nuTilda']}


def b_sa_walls(entry, refused=None):
    def b(fx, base):
        """SpalartAllmaras, both walls %s. Wrong: nutUSpaldingWallFunction"""
        a = rows.arm('nut_walls', 'nut', 'top', [('nut', p, entry) for p in rows.walls(fx)],
                     [('nut', p, SPAL) for p in rows.walls(fx)])
        if refused:
            a['refused'] = refused
        return [a], sa_extra(fx)
    b.__doc__ = b.__doc__ % entry
    return b


def b_sa_top(entry):
    def b(fx, base):
        """SpalartAllmaras, the top wall's nut %s, the bottom's nutUSpaldingWallFunction. Wrong: both Spalding"""
        w = [('nut', p, SPAL) for p in rows.walls(fx) if p != 'top']
        return [rows.arm('nut_top', 'nut', 'top', w + [('nut', 'top', entry)], w + [('nut', 'top', SPAL)])], sa_extra(fx)
    b.__doc__ = b.__doc__ % entry
    return b


def b_sa_slip(fx, base):
    """SpalartAllmaras, the top wall slip, the rest zeroGradient there and nut calculated, the bottom's nut
    nutUSpaldingWallFunction. Wrong: the top noSlip, its nut Spalding"""
    w = [('nut', p, SPAL) for p in rows.walls(fx) if p != 'top']
    e = rows.open_patch(base, fx, 'top', 'type slip;')
    return [rows.arm('U_top', 'U', 'top', w + e, w + [('U', 'top', 'type noSlip;'), ('nut', 'top', SPAL)],
                     {'top': 'wall'})], sa_extra(fx)


def b_spalding_coeffs_sa(fx, base):
    """SpalartAllmaras, both walls nutUSpaldingWallFunction at kappa 0.38 and E 8. Wrong: the walls at the defaults, 0.41
    and 9.8, what a port runs that takes the model's"""
    e = [('nut', p, 'type nutUSpaldingWallFunction; kappa 0.38; E 8; value uniform 0;') for p in rows.walls(fx)]
    w = [('nut', p, 'type nutUSpaldingWallFunction; value uniform 0;') for p in rows.walls(fx)]
    return [rows.arm('nut_walls', 'nut', rows.walls(fx)[0], e, w)], sa_extra(fx)


S = 'simpleFoam'
CALC = 'type calculated; value uniform 0;'
FIXED0 = 'type fixedValue; value uniform 0;'
TYPES = {
    'atmBoundaryLayerInletVelocity-noValue': ('ras', b_abl_novalue('U'), S, True),
    'atmBoundaryLayerInletEpsilon-noValue': ('ke', b_abl_novalue('epsilon'), S, False),
    'slip-wallSST': ('any', b_slip_wall('type calculated; value uniform 0;'), S, False),
    'slip-wallSSTNutZg': ('any', b_slip_wall('type zeroGradient;'), S, False),
    'calculated-nutWallSST': ('ras', b_nut_calculated_wall, S, False),
    'relaxationFactors-zeroNoSlip': ('any', b_relax_zero_noslip, S, False),
    'inletOutlet-UStartRealizableKE-nutZg': ('ke', rows_rkeheld.with_rke(b_rke_start_nutzg), S, False),
    'uniformNormalFixedValue-noValueRestart': ('any', b_unfv_novalue, S, True),
    'outletInlet-startAtOutletValue': ('ras', b_oi_at_outlet_value, S, False),
    'outletInlet-UStartPatternKey': ('ras', b_oi_pattern_key, S, False),
    'realizableKE-calculatedNutPatternKey': ('ke', rows_rkeheld.with_rke(b_rke_pattern_nut), S, False),
    'nutUSpaldingWallFunction-coeffsSA': ('ras', b_spalding_coeffs_sa, S, False),
    'zeroGradient-nutWallSST': ('ras', b_nut_wall('type zeroGradient;'), S, False),
    'fixedValue-nutWallSST': ('ras', b_nut_wall(FIXED0), S, False),
    'slip-wallSSTNutk': ('any', b_slip_wall(NUTK), S, False),
    'slip-wallKE': ('ke', b_slip_wall(CALC), S, False),
    'slip-wallKENutk': ('ke', b_slip_wall(NUTK), S, False),
    'calculated-nutWallKE': ('ke', b_nut_wall(CALC), S, False),
    'zeroGradient-nutWallKE': ('ke', b_nut_wall('type zeroGradient;'), S, False),
    'fixedValue-nutWallKE': ('ke', b_nut_wall(FIXED0), S, False),
    'nutkWallFunction-SA': ('ras', b_sa_walls(NUTK, r"0/nut patch '(top|bottom)' asks for nutkWallFunction on "
                                                    r"SpalartAllmaras"), S, False),
    'nutLowReWallFunction-SA': ('ras', b_sa_walls('type nutLowReWallFunction; value uniform 0;'), S, False),
    'calculated-nutWallSA': ('ras', b_sa_top(CALC), S, False),
    'fixedValue-nutWallSA': ('ras', b_sa_top(FIXED0), S, False),
    'slip-wallSA': ('ras', b_sa_slip, S, False),
}
