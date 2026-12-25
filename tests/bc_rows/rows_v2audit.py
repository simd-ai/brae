"""simpleFoam's arms the rebuilt driver (BRAE_SIMPLEFOAM_V2=1) refuses by name: under it each must stop with the regex
here, its default-path gate unchanged. The driver's own refusals of what it runs off OpenFOAM (simpleFoamV2.cu,
refuseV2Unvalidated), and the four stop arms it refuses earlier by another name. CONTROL
BRAE_CONTROL_V2_UNVALIDATED_UNREFUSED=1 runs them, as before, and turns the refusal arms red.

rows.py's spec() applies REFUSED_UNDER and RESTART_REFUSED_UNDER to the simpleFoam rows (row_gate.py's
`restart_refused_under`: the first run is gated, the restart must be refused).

Its own rows (TYPES), simpleFoam only, each an ordinary row on the default path:
  atmBoundaryLayerInletVelocity-noValue, atmBoundaryLayerInletEpsilon-noValue  rows.py's atmospheric inlet without the
      `value` entries, the form OpenFOAM's initABL takes (atmBoundaryLayerInletVelocityFvPatchVectorField.C:71-79). Refused
      under the driver: U's under the SST, and beside epsilon's at initABL true.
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
  omegaZeroGradient-nutkWall, omegaFixedValue-nutkWall, epsilonZeroGradient-nutkWall, epsilonFixedValue-nutkWall,
  nutLowReWallFunction-omegaFixedValueWalls  a nut wall function on a wall whose omega or epsilon is no wall function,
      where the driver takes its wall faces from: refused.
  inletOutlet-UStartKE, inletOutlet-UStartLaminar, outletInlet-UStartLaminar  the start rows under kEpsilon and laminar:
      refused, as under the SST. inletOutlet-UAtCellsKE, inletOutlet-UAtCellsLaminar  the start at the cells: run;
      inletOutlet-UAtCellsSST refused, the SST's start off its inletValue. inletOutlet-UInletAtCellsSST  the inletValue
      the cells' too: run. CONTROL BRAE_CONTROL_V2_SST_IO_BY_CLASS=1 refuses it, as before. outletInlet-UInflow (laminar),
      outletInlet-UInflowKE  every face inflow off its outletValue: run; outletInlet-UInflowSST refused. CONTROL
      BRAE_CONTROL_V2_OI_INFLOW_REFUSED=1 refuses the inflow faces too, as before.
  pressureInletOutletVelocity-UAtCellsKE, -UAtCellsLaminar, -UAtCellsSST  the top's start at the cells, its upstream
      faces inflow: stopped at the first, the driver having no directionMixed update. -outflowSST, -outflowKE,
      -outflowLaminar  the outlet, every face outflow: run. CONTROL BRAE_CONTROL_V2_PIOV_BY_CLASS=1 refuses them all.
  zeroGradient-nutWallSA, fixedValue-nutWallSAValue  SpalartAllmaras' top wall nut zeroGradient, or fixedValue 1e-5:
      refused. calculated-nutWallSAValue  calculated with a `value` 1e-5, which the assignment replaces: run.
  uniformFixedGradient-UNoValueRestart  U's outlet without `value`, restarted from each code's own write: run, the
      written value at the cells plus the gradient. CONTROL BRAE_CONTROL_V2_START_BY_PRESENCE=1 refuses the restart.
  atmBoundaryLayerInlet*-...KE, -Laminar, -SA, -withK, -initABLFalse...  the atmospheric inlets as the driver runs them
      under kEpsilon, kOmegaSST and laminar, and refuses them: U's at initABL false, U's beside epsilon's (rows_ablheight's
      atmBoundaryLayerInletEpsilon-initABLFalse among them, and -initABLFalseTenfold, -Hundredfold with epsilon's value
      10 and 100 times the inlet's), k's at false beside U's or under the SST, omega's at false under the SST
      (-initABLFalseOnly, -Tenth, -Hundredth at 1, 0.1 and 0.01 times), any under another model. CONTROL
      BRAE_CONTROL_V2_ABL_BY_CLASS=1 refuses every one, as before.
  solverNorm-scalarTransport  its function object, which the driver does not run: refused.
  epsilonWallFunction-lowReCorrection, -coeffsLowRe  run. CONTROL BRAE_CONTROL_V2_REFUSE_LOWRE=1 refuses them, as
      before.
  fixedValue-nutInletSA, zeroGradient-nutInletSA, fixedValue-nutOutletSA, freestream-nutInletSA,
  freestream-nutInletSANuTilda, inletOutlet-nutInletSA  SpalartAllmaras with that nut on the inlet or outlet (freestream
      at 1e-5, or at nuTilda's freestream 4e-5), each patch's own condition after the nut = nuTilda*fv1 assignment: run.
      calculated-nutInletSAValue, zeroGradient-nutOutletSA, freestream-nutOutletSA  run on both sides of it. CONTROL
      BRAE_CONTROL_V2_SA_NUT_ASSIGNED=1 keeps the assignment, as before. fixedGradient-nutInletSA  refused (the default
      path refuses it too). outletInlet-nutOutletSA  refused, where the default path runs it.
  fixedValue-nutBothWallsSA, calculated-nutBothWallsSA  SpalartAllmaras with no Spalding wall: run, the boundary nut the
      assignment's. CONTROL BRAE_CONTROL_V2_SA_NUT_HELD=1 holds it as read, as before.
  inletOutlet-kOutletFlipKE  kEpsilon, k's outlet inletOutlet whose flux turns from inflow to outflow at the first pEqn:
      run. CONTROL BRAE_CONTROL_V2_TURB_IO_LAGGED=1 switches it on the previous iteration's flux, as before.
  inletOutlet-transitionOutletLM, inletOutlet-transitionOutletFlipLM  kOmegaSSTLM, ReThetat's and gammaInt's outlet
      inletOutlet off the cells, every face outflow, from the start or from the first pEqn on: run, each switching on the
      flux after pEqn. CONTROL BRAE_CONTROL_V2_LM_IO_UNSWITCHED=1 never switches them, as before.
  forces-enabledNone  a forces object at `enabled none`, false to OpenFOAM's Switch: run. CONTROL
      BRAE_CONTROL_FO_ENABLED_WORDS=1 reads it as true, as before, and the driver refuses it.
"""

import fixtures
import rows
import rows_lm
import rows_oistart
import rows_rkeheld
import rows_smisc
import rows_vrow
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


def wall_second(second, cls, nut='nutkWallFunction'):
    return "nut patch 'top' is `%s` on a wall whose %s is `%s`" % (nut, second, cls)


def sst_u(patch, cls):
    return "U patch '%s' is `%s` under kOmegaSST, which this driver runs off OpenFOAM" % (patch, cls)


def abl(field, cls, why):
    return "%s patch 'inlet' is `%s`, which this driver runs off OpenFOAM%s" % (field, cls, why)


def sa_patch(patch, cls, why):
    return "nut patch '%s' is `%s` under SpalartAllmaras%s" % (patch, cls, why)


def function_object(name, cls):
    return "controlDict function object '%s' is `%s`, which this driver does not run" % (name, cls)


def fsv_start(patch):
    return "U patch '%s' is `freestreamVelocity` starting off its freestreamValue" % patch


ABL = off('U', 'inlet', 'atmBoundaryLayerInletVelocity')
ABL_EPS_FALSE = abl('U', 'atmBoundaryLayerInletVelocity',
                    " beside epsilon's `atmBoundaryLayerInletEpsilon` at initABL false")
SA_UNEVALUATED = ', whose condition after the nut = nuTilda\\*fv1 assignment'
FG_DEFAULT = (r"patch 'inlet' resolves its nut BC to key 'inlet' of type 'fixedGradient', which this driver does not "
              r"evaluate")
PIOV_INFLOW = "U patch 'top' is `pressureInletOutletVelocity` with an inflow face at iteration"
RKE = "nut patch 'inlet' is `calculated` under realizableKE"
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
    ('inletOutlet-UStartLimited', 'U_outlet'): sst_u('outlet', 'inletOutlet'),
    ('inletOutlet-UStartLimited', 'U_outlet_nutzg'): sst_u('outlet', 'inletOutlet'),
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
    ('pressureInletOutletVelocity', 'U_top'): "U patch 'top' is `pressureInletOutletVelocity` starting off its cells",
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
    ('uniformFixedGradient', 'U_outlet'): held_off('U', 'outlet', 'uniformFixedGradient'),
    ('uniformFixedGradient', 'p_inlet'): held('p', 'inlet', 'uniformFixedGradient'),
    ('uniformFixedGradient-UHeldRealizableKE', 'U_outlet'): held_off('U', 'outlet', 'uniformFixedGradient'),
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
    ('solverNorm-scalarTransport', 's'): function_object('s1', 'scalarTransport'),
    ('omegaZeroGradient-nutkWall', 'omega_top'): wall_second('omega', 'zeroGradient'),
    ('omegaFixedValue-nutkWall', 'omega_top'): wall_second('omega', 'fixedValue'),
    ('epsilonZeroGradient-nutkWall', 'epsilon_top'): wall_second('epsilon', 'zeroGradient'),
    ('epsilonFixedValue-nutkWall', 'epsilon_top'): wall_second('epsilon', 'fixedValue'),
    ('inletOutlet-UStartKE', 'U_outlet_value'): sst_start('outlet', 'inletOutlet'),
    ('inletOutlet-UStartKE', 'U_outlet_backflow'): sst_start('outlet', 'inletOutlet'),
    ('inletOutlet-UStartLaminar', 'U_outlet_value'): sst_start('outlet', 'inletOutlet'),
    ('inletOutlet-UStartLaminar', 'U_outlet_backflow'): sst_start('outlet', 'inletOutlet'),
    ('outletInlet-UStartLaminar', 'U_outlet'): oi_start('U', 'outlet'),
    ('outletInlet-UStartLaminar', 'U_outlet_novalue'): oi_start('U', 'outlet'),
    ('outletInlet-UInflowSST', 'U_outlet'): oi_start('U', 'outlet'),
    ('zeroGradient-nutWallSA', 'nut_top'): "nut patch 'top' is `zeroGradient` on a wall under SpalartAllmaras",
    ('fixedValue-nutWallSAValue', 'nut_top'): "nut patch 'top' is `fixedValue` on a wall under SpalartAllmaras with a "
                                              "value or nuTilda off zero",
    ('nutLowReWallFunction-omegaFixedValueWalls', 'lowRe_walls'):
        wall_second('omega', 'fixedValue', 'nutLowReWallFunction'),
    ('inletOutlet-UAtCellsSST', 'U_outlet_cells'): sst_u('outlet', 'inletOutlet'),
    ('pressureInletOutletVelocity-UAtCellsKE', 'U_top_cells'): PIOV_INFLOW,
    ('pressureInletOutletVelocity-UAtCellsLaminar', 'U_top_cells'): PIOV_INFLOW,
    ('pressureInletOutletVelocity-UAtCellsSST', 'U_top_cells'): PIOV_INFLOW,
    ('atmBoundaryLayerInletVelocity-initABLFalseKE', 'U_inlet'):
        abl('U', 'atmBoundaryLayerInletVelocity', ' at initABL false'),
    ('atmBoundaryLayerInletVelocity-initABLFalseLaminar', 'U_inlet'):
        abl('U', 'atmBoundaryLayerInletVelocity', ' at initABL false'),
    ('atmBoundaryLayerInletK-initABLFalseVelocityKE', 'epsilon_inlet'):
        abl('U', 'atmBoundaryLayerInletVelocity', " beside k's `atmBoundaryLayerInletK` at initABL false"),
    ('atmBoundaryLayerInletK-initABLFalseOnlySST', 'k_inlet'):
        abl('k', 'atmBoundaryLayerInletK', ' at initABL false under kOmegaSST'),
    ('atmBoundaryLayerInletOmega-initABLFalseBesideK', 'omega_inlet'):
        abl('omega', 'atmBoundaryLayerInletOmega', ' at initABL false under kOmegaSST'),
    ('atmBoundaryLayerInletOmega-initABLFalseOnly', 'omega_inlet'):
        abl('omega', 'atmBoundaryLayerInletOmega', ' at initABL false under kOmegaSST'),
    ('atmBoundaryLayerInletOmega-initABLFalseOnlyTenth', 'omega_inlet'):
        abl('omega', 'atmBoundaryLayerInletOmega', ' at initABL false under kOmegaSST'),
    ('atmBoundaryLayerInletOmega-initABLFalseOnlyHundredth', 'omega_inlet'):
        abl('omega', 'atmBoundaryLayerInletOmega', ' at initABL false under kOmegaSST'),
    ('atmBoundaryLayerInletEpsilon-initABLFalse', 'epsilon_inlet'): ABL_EPS_FALSE,
    ('atmBoundaryLayerInletEpsilon-initABLFalseTenfold', 'epsilon_inlet'): ABL_EPS_FALSE,
    ('atmBoundaryLayerInletEpsilon-initABLFalseHundredfold', 'epsilon_inlet'): ABL_EPS_FALSE,
    ('fixedGradient-nutInletSA', 'nut_inlet'): sa_patch('inlet', 'fixedGradient', SA_UNEVALUATED),
    ('outletInlet-nutOutletSA', 'nut_outlet'): sa_patch('outlet', 'outletInlet', SA_UNEVALUATED),
    ('atmBoundaryLayerInletVelocity-SA', 'U_inlet'): abl('U', 'atmBoundaryLayerInletVelocity', ' under SpalartAllmaras'),
    ('atmBoundaryLayerInletEpsilon-initABLFalseWithoutK', 'epsilon_inlet'): ABL_EPS_FALSE,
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


def b_second_on_wall(field, entry):
    def b(fx, base):
        """the top wall noSlip, k and nut the fixture's wall functions (kqRWallFunction, nutkWallFunction), its %s %s
        (a fixedValue at 100 times the inlet's). Wrong: %sWallFunction"""
        k, omega, epsilon = fixtures.turbulence_inlet(fx['fluid'])
        v = omega if field == 'omega' else epsilon
        return [rows.arm(field + '_top', field, 'top', [(field, 'top', entry % (100 * v) if '%' in entry else entry)],
                         [(field, 'top', 'type %sWallFunction; value uniform %r;' % (field, v))])]
    b.__doc__ = b.__doc__ % (field, entry.split(';')[0], field)
    return b


def b_io_cells(fx, base):
    """U's outlet inletOutlet, inletValue 0, its `value` the cells' (the speed). Wrong: fixedValue 0"""
    io = 'type inletOutlet; inletValue uniform (0 0 0); value uniform (%r 0 0);' % rows.u_speed(fx)
    return [rows.arm('U_outlet_cells', 'U', 'outlet', [('U', 'outlet', io)],
                     [('U', 'outlet', 'type fixedValue; value uniform (0 0 0);')])]


def b_piov_cells(fx, base):
    """rows_vrow.py's pressureInletOutletVelocity on the opened top, its `value` the cells' (the speed). Wrong:
    inletOutlet with a zero inletValue"""
    e = rows.freestream_top(fx, base, 'type pressureInletOutletVelocity; value uniform (%r 0 0);' % rows.u_speed(fx),
                            rows_vrow.top_pressure(fx))
    w = [('U', 'top', 'type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0);')]
    return [rows.arm('U_top_cells', 'U', 'top', e, w, {'top': 'patch'})]


def b_piov_outflow(fx, base):
    """U's outlet pressureInletOutletVelocity at the cells' speed, every face outflow. Wrong: fixedValue at that
    speed"""
    u = 'uniform (%r 0 0)' % rows.u_speed(fx)
    return [rows.arm('U_outlet', 'U', 'outlet', [('U', 'outlet', 'type pressureInletOutletVelocity; value %s;' % u)],
                     [('U', 'outlet', 'type fixedValue; value %s;' % u)])]


def b_lowre_walls(fx, base):
    """both walls low-Re: k fixedValue 1e-10, omega fixedValue 100 times the inlet's, nut nutLowReWallFunction. Wrong:
    the fixture's wall functions"""
    k, omega, epsilon = fixtures.turbulence_inlet(fx['fluid'])
    e, w = [], []
    for p in rows.walls(fx):
        e += [('k', p, 'type fixedValue; value uniform 1e-10;'), ('omega', p, 'type fixedValue; value uniform %r;'
                                                                   % (100 * omega)),
              ('nut', p, 'type nutLowReWallFunction; value uniform 0;')]
        w += [(f, p, base[f]['patches'][p]) for f in ('k', 'omega', 'nut')]
    return [rows.arm('lowRe_walls', 'nut', 'top', e, w)]


ABL_KIND = {'U': 'atmBoundaryLayerInletVelocity', 'k': 'atmBoundaryLayerInletK', 'omega': 'atmBoundaryLayerInletOmega',
            'epsilon': 'atmBoundaryLayerInletEpsilon'}


def b_abl_set(inits, gate, sa=False, scale=1.0):
    """rows.py's atmospheric profile on the inlet of the fields named, each with initABL as given and the fixture's
    uniform inlet value (an initABL false one's scaled as given), the others the fixture's. Wrong: the gated field
    fixedValue at the fixture's value"""
    def b(fx, base):
        e = []
        for f, on in inits.items():
            init = '' if on else ' initABL false;'
            v = rows.base_value(base, f, 'inlet')
            if not on and scale != 1.0:
                v = 'uniform %r' % (scale * dict(zip(('k', 'omega', 'epsilon'),
                                                     fixtures.turbulence_inlet(fx['fluid'])))[f])
            e.append((f, 'inlet', 'type %s; %s%s value %s;' % (ABL_KIND[f], rows.ABL % rows.u_speed(fx), init, v)))
        w = [(gate, 'inlet', 'type fixedValue; value %s;' % rows.base_value(base, gate, 'inlet'))]
        if sa:
            spal = [('nut', p, SPAL) for p in rows.walls(fx)]
            return [rows.arm(gate + '_inlet', gate, 'inlet', spal + e, spal + w)], sa_extra(fx)
        return [rows.arm(gate + '_inlet', gate, 'inlet', e, w)]
    b.__doc__ = b_abl_set.__doc__.replace('initABL as given', 'initABL ' + ' '.join(
        '%s %s' % (f, 'true' if on else 'false') for f, on in inits.items())).replace('scaled as given', 'times %r' % scale)
    return b


def b_ufg_u_novalue(fx, base):
    """U's outlet uniformFixedGradient without `value`, the gradient a fifth of the speed, restarted from each code's
    own write. Wrong: zeroGradient"""
    gu = 0.2 * rows.u_speed(fx)
    return [rows.arm('U_outlet', 'U', 'outlet',
                     [('U', 'outlet', 'type uniformFixedGradient; uniformGradient uniform (%r 0 0);' % gu)],
                     [('U', 'outlet', 'type zeroGradient;')])]


def b_sa_patch_nut(patch, entry, wrong, nutilda=None, refused=None):
    def b(fx, base):
        """SpalartAllmaras, the %s's nut %s, the walls' nutUSpaldingWallFunction%s. Wrong: %s"""
        w = [('nut', p, SPAL) for p in rows.walls(fx)]
        extra = sa_extra(fx)
        if nutilda:
            extra['fields']['nuTilda']['patches'][patch] = nutilda
        a = rows.arm('nut_' + patch, 'nut', patch, w + [('nut', patch, entry)], w + [('nut', patch, wrong)])
        if refused:
            a['refused'] = refused
        return [a], extra
    b.__doc__ = b.__doc__ % (patch, entry, ', nuTilda there %s' % nutilda if nutilda else '', wrong)
    return b


def b_io_inlet_at_cells(fx, base):
    """U's outlet inletOutlet, its inletValue and `value` the cells' (the speed). Wrong: fixedValue 0"""
    u = 'uniform (%r 0 0)' % rows.u_speed(fx)
    io = 'type inletOutlet; inletValue %s; value %s;' % (u, u)
    return [rows.arm('U_outlet_cells', 'U', 'outlet', [('U', 'outlet', io)],
                     [('U', 'outlet', 'type fixedValue; value uniform (0 0 0);')])]


def b_turb_io_flip(fx, base):
    """k's outlet inletOutlet at ten times the inlet's k, its value the cells', U starting at -1 m/s: the outlet's flux
    is inflow at the start and outflow from the first pEqn on. Wrong: k's outlet fixedValue at that inletValue"""
    k10 = 'uniform %r' % (10.0 * fixtures.turbulence_inlet(fx['fluid'])[0])
    a = rows.arm('k_outlet', 'k', 'outlet',
                 [('k', 'outlet', 'type inletOutlet; inletValue %s; value %s;' % (k10, base['k']['internal']))],
                 [('k', 'outlet', 'type fixedValue; value %s;' % k10)])
    a['internal'] = {'U': 'uniform (-1 0 0)'}
    return [a]


def b_lm_io_outlet(fx, base):
    """kOmegaSSTLM, ReThetat's outlet, then gammaInt's, inletOutlet at twice (half) the inlet's value, its `value` the
    cells', every face outflow. Wrong: fixed at that inletValue"""
    arms = []
    for name, cells, v in (('ReThetat', rows_lm.RE_IN, 2 * rows_lm.RE_IN),
                           ('gammaInt', rows_lm.GAMMA_IN, 0.5 * rows_lm.GAMMA_IN)):
        io = 'type inletOutlet; inletValue uniform %r; value uniform %r;' % (v, cells)
        arms.append(rows.arm(name + '_outlet', name, 'outlet', [(name, 'outlet', io)],
                             [(name, 'outlet', 'type fixedValue; value uniform %r;' % v)]))
    return arms


def b_lm_io_flip(fx, base):
    """b_lm_io_outlet's arms with U starting at -1 m/s: the outlet's flux is inflow at the start and outflow from the
    first pEqn on. Wrong: fixed at that inletValue"""
    arms = b_lm_io_outlet(fx, base)
    for a in arms:
        a['internal'] = {'U': 'uniform (-1 0 0)'}
    return arms


FORCES = """
functions
{
    f1
    {
        type forces; libs (forces); enabled %s; patches (top); rho rhoInf; rhoInf 1; CofR (0 0 0);
    }
}
"""


def b_forces_enabled(word):
    def b(fx, base):
        """a forces object at `enabled %s`, which OpenFOAM's Switch reads as false. Wrong: U's outlet fixedValue 0"""
        a = rows.arm('U_outlet', 'U', 'outlet', [], [('U', 'outlet', 'type fixedValue; value uniform (0 0 0);')])
        a['system'] = {'controlDict': fixtures.control_dict(fx, 20, [20], 1) + FORCES % word}
        return [a]
    b.__doc__ = b.__doc__ % word
    return b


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
    'omegaZeroGradient-nutkWall': ('ras', b_second_on_wall('omega', 'type zeroGradient;'), S, False),
    'omegaFixedValue-nutkWall': ('ras', b_second_on_wall('omega', 'type fixedValue; value uniform %r;'), S, False),
    'epsilonZeroGradient-nutkWall': ('ke', b_second_on_wall('epsilon', 'type zeroGradient;'), S, False),
    'epsilonFixedValue-nutkWall': ('ke', b_second_on_wall('epsilon', 'type fixedValue; value uniform %r;'), S, False),
    'inletOutlet-UStartKE': ('ke', rows_rkeheld.b_inlet_outlet_start, S, False),
    'inletOutlet-UStartLaminar': ('lam', rows_rkeheld.b_inlet_outlet_start, S, False),
    'inletOutlet-UAtCellsKE': ('ke', b_io_cells, S, False),
    'inletOutlet-UAtCellsLaminar': ('lam', b_io_cells, S, False),
    'outletInlet-UStartLaminar': ('lam', rows_oistart.b_outlet_inlet_ustart, S, False),
    'outletInlet-UInflowKE': ('ke', rows_oistart.b_outlet_inlet_uinflow, S, False),
    'outletInlet-UInflowSST': ('ras', rows_oistart.b_outlet_inlet_uinflow, S, False),
    'zeroGradient-nutWallSA': ('ras', b_sa_top('type zeroGradient;'), S, False),
    'uniformFixedGradient-UNoValueRestart': ('ras', b_ufg_u_novalue, S, True),
    'fixedValue-nutWallSAValue': ('ras', b_sa_top('type fixedValue; value uniform 1e-05;'), S, False),
    'calculated-nutWallSAValue': ('ras', b_sa_top('type calculated; value uniform 1e-05;'), S, False),
    'nutLowReWallFunction-omegaFixedValueWalls': ('ras', b_lowre_walls, S, False),
    'inletOutlet-UAtCellsSST': ('ras', b_io_cells, S, False),
    'pressureInletOutletVelocity-UAtCellsKE': ('ke', b_piov_cells, S, False),
    'pressureInletOutletVelocity-UAtCellsLaminar': ('lam', b_piov_cells, S, False),
    'pressureInletOutletVelocity-UAtCellsSST': ('ras', b_piov_cells, S, False),
    'pressureInletOutletVelocity-outflowSST': ('ras', b_piov_outflow, S, False),
    'pressureInletOutletVelocity-outflowKE': ('ke', b_piov_outflow, S, False),
    'pressureInletOutletVelocity-outflowLaminar': ('lam', b_piov_outflow, S, False),
    'atmBoundaryLayerInletVelocity-initABLFalseKE': ('ke', b_abl_set({'U': False}, 'U'), S, False),
    'atmBoundaryLayerInletVelocity-initABLFalseLaminar': ('lam', b_abl_set({'U': False}, 'U'), S, False),
    'atmBoundaryLayerInletVelocity-KE': ('ke', b_abl_set({'U': True}, 'U'), S, False),
    'atmBoundaryLayerInletVelocity-Laminar': ('lam', b_abl_set({'U': True}, 'U'), S, False),
    'atmBoundaryLayerInletVelocity-SA': ('ras', b_abl_set({'U': True}, 'U', sa=True), S, False),
    'atmBoundaryLayerInletK-initABLFalseVelocityKE': ('ke', b_abl_set({'U': True, 'k': False, 'epsilon': False},
                                                                      'epsilon'), S, False),
    'atmBoundaryLayerInletK-initABLFalseOnlyKE': ('ke', b_abl_set({'k': False}, 'k'), S, False),
    'atmBoundaryLayerInletEpsilon-initABLFalseWithoutK': ('ke', b_abl_set({'U': True, 'epsilon': False}, 'epsilon'), S,
                                                          False),
    'atmBoundaryLayerInletK-withVelocityKE': ('ke', b_abl_set({'U': True, 'k': True}, 'k'), S, False),
    'atmBoundaryLayerInletK-initABLFalseOnlySST': ('ras', b_abl_set({'k': False}, 'k'), S, False),
    'atmBoundaryLayerInletEpsilon-withK': ('ke', b_abl_set({'k': True, 'epsilon': True}, 'epsilon'), S, False),
    'atmBoundaryLayerInletOmega-withK': ('ras', b_abl_set({'k': True, 'omega': True}, 'omega'), S, False),
    'atmBoundaryLayerInletOmega-initABLFalseOnly': ('ras', b_abl_set({'omega': False}, 'omega'), S, False),
    'atmBoundaryLayerInletOmega-initABLFalseBesideK': ('ras', b_abl_set({'k': True, 'omega': False}, 'omega'), S,
                                                       False),
    'atmBoundaryLayerInletOmega-initABLFalseOnlyTenth': ('ras', b_abl_set({'omega': False}, 'omega', scale=0.1), S,
                                                         False),
    'atmBoundaryLayerInletOmega-initABLFalseOnlyHundredth': ('ras', b_abl_set({'omega': False}, 'omega', scale=0.01), S,
                                                             False),
    'atmBoundaryLayerInletEpsilon-initABLFalseTenfold': ('ke', b_abl_set({'U': True, 'k': True, 'epsilon': False},
                                                                         'epsilon', scale=10.0), S, False),
    'atmBoundaryLayerInletEpsilon-initABLFalseHundredfold': ('ke', b_abl_set({'U': True, 'k': True, 'epsilon': False},
                                                                             'epsilon', scale=100.0), S, False),
    'fixedValue-nutInletSA': ('ras', b_sa_patch_nut('inlet', 'type fixedValue; value uniform 1e-05;', CALC), S, False),
    'zeroGradient-nutInletSA': ('ras', b_sa_patch_nut('inlet', 'type zeroGradient;', CALC), S, False),
    'fixedValue-nutOutletSA': ('ras', b_sa_patch_nut('outlet', 'type fixedValue; value uniform 1e-05;', CALC), S, False),
    'calculated-nutInletSAValue': ('ras', b_sa_patch_nut('inlet', 'type calculated; value uniform 1e-05;',
                                                         'type fixedValue; value uniform 1e-03;'), S, False),
    'zeroGradient-nutOutletSA': ('ras', b_sa_patch_nut('outlet', 'type zeroGradient;', 'type fixedValue; value uniform '
                                                       '1e-03;'), S, False),
    'freestream-nutInletSA': ('ras', b_sa_patch_nut('inlet', 'type freestream; freestreamValue uniform 1e-05;', CALC), S,
                              False),
    'freestream-nutInletSANuTilda': ('ras', b_sa_patch_nut('inlet', 'type freestream; freestreamValue uniform 4e-05;', CALC,
                                                           'type freestream; freestreamValue uniform 4e-05;'), S, False),
    'inletOutlet-nutInletSA': ('ras', b_sa_patch_nut('inlet', 'type inletOutlet; inletValue uniform 1e-05; value uniform '
                                                     '1e-05;', CALC), S, False),
    'freestream-nutOutletSA': ('ras', b_sa_patch_nut('outlet', 'type freestream; freestreamValue uniform 1e-05;',
                                                     'type fixedValue; value uniform 1e-03;'), S, False),
    'fixedGradient-nutInletSA': ('ras', b_sa_patch_nut('inlet', 'type fixedGradient; gradient uniform 0;', CALC,
                                                       refused=FG_DEFAULT), S, False),
    'outletInlet-nutOutletSA': ('ras', b_sa_patch_nut('outlet', 'type outletInlet; outletValue uniform 1e-05; value '
                                                      'uniform 1e-05;', CALC), S, False),
    'fixedValue-nutBothWallsSA': ('ras', b_sa_walls(FIXED0), S, False),
    'calculated-nutBothWallsSA': ('ras', b_sa_walls(CALC), S, False),
    'inletOutlet-UInletAtCellsSST': ('ras', b_io_inlet_at_cells, S, False),
    'forces-enabledNone': ('ras', b_forces_enabled('none'), S, False),
    'inletOutlet-kOutletFlipKE': ('ke', b_turb_io_flip, S, False),
    'inletOutlet-transitionOutletLM': ('ras', rows_lm.under_lm(b_lm_io_outlet), S, False),
    'inletOutlet-transitionOutletFlipLM': ('ras', rows_lm.under_lm(b_lm_io_flip), S, False),
}
