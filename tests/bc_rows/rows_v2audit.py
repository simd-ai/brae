"""simpleFoam's arms the rebuilt driver (BRAE_SIMPLEFOAM_V2=1) refuses by name: under it each must stop with the regex
here, its default-path gate unchanged. The driver's own refusals of what it runs off OpenFOAM (simpleFoamV2.cu,
refuseV2Unvalidated), and the four stop arms it refuses earlier by another name. CONTROL
BRAE_CONTROL_V2_UNVALIDATED_UNREFUSED=1 runs them, as before, and turns the refusal arms red.

rows.py's spec() applies REFUSED_UNDER and RESTART_REFUSED_UNDER to the simpleFoam rows (row_gate.py's
`restart_refused_under`: the first run is gated, the restart must be refused).
"""

VAR = 'BRAE_SIMPLEFOAM_V2'
TYPES = {}   # no rows of its own: rows.py's unit_types reads TYPES from every rows_*.py


def off(field, patch, cls):
    return "%s patch '%s' is `%s`, which this driver runs off OpenFOAM" % (field, patch, cls)


def held(field, patch, cls):
    return "%s patch '%s' is `%s` with a `value`, which OpenFOAM keeps" % (field, patch, cls)


def oi_start(field, patch):
    return "%s patch '%s' is `outletInlet` starting off its cells or its outletValue" % (field, patch)


def sst_start(patch, cls):
    return "U patch '%s' is `%s` starting off its cells under" % (patch, cls)


def fsv_start(patch):
    return "U patch '%s' is `freestreamVelocity` starting off its freestreamValue" % patch


ABL = "U patch 'inlet' is `atmBoundaryLayerInletVelocity` with a `value` entry"
RKE = "nut patch 'inlet' is `calculated` under realizableKE"
LOWRE = "epsilon patch 'top' is `epsilonWallFunction` with lowReCorrection"
RELAX_U = "relaxationFactors gives U's equation the factor"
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
    ('cylindricalInletVelocity', 'U_inlet'): held('U', 'inlet', 'cylindricalInletVelocity'),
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
    ('relaxationFactors-zero', 'U_top'): RELAX_U,
    ('rotatingWallVelocity', 'U_top'): held('U', 'top', 'rotatingWallVelocity'),
    ('rotatingWallVelocity-restart', 'U_top'): held('U', 'top', 'rotatingWallVelocity'),
    ('swirlInletVelocity', 'U_inlet'): held('U', 'inlet', 'swirlInletVelocity'),
    ('swirlInletVelocity-radiusForms', 'U_inlet_radial'): held('U', 'inlet', 'swirlInletVelocity'),
    ('swirlInletVelocity-radiusForms', 'U_inlet_tangential'): held('U', 'inlet', 'swirlInletVelocity'),
    ('swirlInletVelocity-tableBounds', 'U_inlet'): held('U', 'inlet', 'swirlInletVelocity'),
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
    ('uniformNormalFixedValue', 'U_inlet'): held('U', 'inlet', 'uniformNormalFixedValue'),
    ('uniformNormalFixedValue-restart', 'U_inlet'): held('U', 'inlet', 'uniformNormalFixedValue'),
    ('uniformTotalPressure', 'p_inlet'): off('p', 'inlet', 'uniformTotalPressure'),
    ('uniformTotalPressure-p0Sine', 'p_inlet_p0Sine'): off('p', 'inlet', 'uniformTotalPressure'),
    ('uniformTotalPressure-tableBounds', 'p_inlet'): off('p', 'inlet', 'uniformTotalPressure'),
    ('wedge', 'U_sides'): WEDGE,
}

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
