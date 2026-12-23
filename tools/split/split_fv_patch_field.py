#!/usr/bin/env python3
"""split_fv_patch_field.py: split src/finiteVolume/fields/fv_patch_field.cuh into one file per boundary-condition family.

The split is MECHANICAL. Every line of the file goes, unchanged and in its order, either into a family file under
src/finiteVolume/fields/patchFieldFamilies/<family>/ or stays in fv_patch_field.cuh, and fv_patch_field.cuh includes each
family file once, at the place its lines came from. Text is moved, never edited: inlining every family file back at its
#include (less the comment header this script writes on top of it) gives the original file byte for byte, which this
script checks before it writes anything and again on the files it wrote. fv_patch_field.cuh stays the one include point.

A family file is <name>.H, not .cuh: it is code included in place, as OpenFOAM's solvers include UEqn.H, and not a
header of its own. brae's header search path (cmake/BraeSourceLayout.cmake) and the header audits take every .cuh for a
header; tools/default_audit.py, resize_audit.py, cache_key_audit.py and header_odr_audit.py read a .H where it is
included.

Two kinds of family file:
  * a class file: a run of namespace-scope declarations (classes, helpers, scopes), included inside namespace brae;
  * a factory fragment (`*_factory*.H`): a run of makePatchFieldImpl's branches, included INSIDE that function's body,
    at its place in the chain (the chain is first-match, so its order is part of the factory's meaning).

The boundaries are anchors in the code (PIECES below), not line numbers, so the split re-applies to a later fv_patch_field.cuh
that small edits have changed. An anchor is a regular expression (re.M) that must match exactly once in the whole file, at
the start of a line; the script refuses, writing nothing, if one matches nowhere or more than once, if the pieces it finds
are out of order, empty, or not where their kind says (a fragment's lines are all indented, a class file starts at column
0), or if a file name it would write is the name of another header under src/ or tests/ (brae resolves headers by name).

On a later fv_patch_field.cuh: run --check first. If an edit moved or removed an anchor's text, the script refuses and
names the anchor; fix that one anchor in PIECES (it is a pattern of the code, so a changed number or comment near it does
not matter) and run --check again. A new class or branch lands, unchanged, in whichever piece its lines fall into. After
--apply, check_tu_identity.py (next to this script) compares a translation unit of the build with the unsplit tree's.

usage:
  split_fv_patch_field.py [--root DIR] --check          plan the split and prove it in memory; write nothing
  split_fv_patch_field.py [--root DIR] --apply          write the family files and the new fv_patch_field.cuh
  split_fv_patch_field.py [--root DIR] --verify         on a split tree: the files are exactly this script's split of
                                                        the original they reassemble to
  split_fv_patch_field.py [--root DIR] --reassemble OUT write the original fv_patch_field.cuh, reassembled, to OUT
  split_fv_patch_field.py [--root DIR] --map            the family map: each file, its lines, classes and types
--root defaults to the repository this script sits in. Python standard library only.
"""
import argparse
import bisect
import hashlib
import os
import re
import sys

MAIN = 'src/finiteVolume/fields/fv_patch_field.cuh'
FAMILY_DIR = 'patchFieldFamilies'          # relative to fv_patch_field.cuh's directory

# Each family: its directory under patchFieldFamilies/ and the one line its files' headers say it is.
FAMILIES = {
    'basic': 'the base class and the basic conditions (fixedValue, zeroGradient, fixedGradient, calculated, mixed, '
             'directionMixed, noSlip)',
    'codedExpr': 'the coded and expression conditions (codedFixedValue, codedMixed, exprFixedValue, exprMixed, '
                 'uniformFixedValue expression)',
    'common': 'what every family shares: the patch-entry readers, the factory\'s process flags and the type table',
    'constraint': 'the constraint and coupled conditions (empty, symmetry, slip, wedge, processor, cyclic, cyclicAMI, '
                  'cyclicACMI)',
    'function1': 'the Function1 and profile forms (fixedProfile; the entry forms the factory refuses)',
    'genericUpdate': 'the conditions a driver updates under a GenericUpdateScope (fixedMean, copiedFixedValue, '
                     'fixedShearStress, fluxCorrectedVelocity, pressurePIDControlInletVelocity)',
    'inletOutlet': 'the flux-switched and convective mixed conditions (inletOutlet, outletInlet, freestream, advective, '
                   'acousticWaveTransmissive, atmBoundaryLayerInlet)',
    'jump': 'the jump cyclics and baffles (fan, fixedJump, uniformJump, the AMI jumps, porousBafflePressure, '
            'swirlFanVelocity, activeBaffleVelocity)',
    'mapped': 'the mapped family and timeVaryingMappedFixedValue',
    'multiphase': 'the phase and contact-angle conditions (interFoam\'s)',
    'pressure': 'the pressure family (totalPressure, fanPressure, fixedFluxPressure, the U11 conditions, '
                'outletMachNumberPressure) and its scope',
    'pressureVelocity': 'the pressure-driven velocity conditions (pressureInletOutletVelocity and its relatives)',
    'thermal': 'the thermal conditions on T and G and their scopes',
    'turbulentInlets': 'the turbulent inlets (turbulentDigitalFilterInlet, turbulentDFSEMInlet, turbulentInlet, the RAS '
                       'inlets)',
    'velocityInlets': 'the velocity inlets and outlets by rate, normal or geometry (flowRate, surfaceNormal, swirl, '
                      'cylindrical)',
    'wallFunctions': 'the wall functions (k, epsilon, omega, nut, alphat) and their scope',
    'wallVelocity': 'the wall velocities (moving, rotating, translating) and fixedNormalInletOutletVelocity',
}

KEEP = None   # a piece that stays in fv_patch_field.cuh

# THE PIECES, in the file's order. (target, kind, anchor, title):
#   target  the family file the piece goes to (FAMILY_DIR-relative), or KEEP;
#   kind    'decl': the anchor is a declaration or statement, and the piece starts at the top of the comment lines (and
#           `template <...>` lines) directly above it; 'line': the piece starts at the anchor's line itself;
#   anchor  a regular expression matching once in the file (re.M; it may span lines);
#   title   what the file holds, written in its header (given at a file's first piece).
# A piece runs to the start of the next one. Adjacent pieces with one target make one file; a target may not come back.
PIECES = [
    # the file's head: its includes, `namespace brae {`
    (KEEP, 'line', r'\A#pragma once$', None),
    ('wallFunctions/wall_function_coeffs.H', 'decl', r'^struct WallFunctionCoeffs$',
     'WallFunctionCoeffs, the coefficients each wall function reads from its own entry'),
    ('jump/jump_specs.H', 'decl', r'^struct FanNonDimensional$',
     'the fan curve, the jump-cyclic, porous-baffle and swirl-fan specifications and laws'),
    ('wallFunctions/wall_function_specs.H', 'decl', r'^struct NutWallLawSpec;$',
     'atmospheric z0, the nutTabulated table and kLowRe\'s entries'),
    ('basic/basic_fv_patch_field.H', 'decl', r'^class fvPatchField$',
     'fvPatchField, the base class, and fixedValue'),
    ('basic/basic_fv_patch_field.H', 'decl', r'^class FixedValuePatchField : public fvPatchField<T>$', None),
    ('codedExpr/coded_expr_uniform_fixed_value.H', 'decl',
     r'^class UniformFixedValueExprPatchField : public FixedValuePatchField<T>$',
     'uniformFixedValue with an expression uniformValue'),
    ('pressure/pressure_total.H', 'decl', r'^class TotalPressurePatchField : public FixedValuePatchField<T>$',
     'totalPressure (and fanPressure)'),
    ('velocityInlets/velocity_inlets_normal_flow_rate.H', 'decl',
     r'^class SurfaceNormalFixedValuePatchField : public FixedValuePatchField<vector>$',
     'surfaceNormalFixedValue and flowRateInletVelocity'),
    ('velocityInlets/velocity_inlets_normal_flow_rate.H', 'decl',
     r'^class FlowRateInletVelocityPatchField : public FixedValuePatchField<vector>$', None),
    ('mapped/mapped_time_varying.H', 'decl', r'^class TimeVaryingMappedPatchField : public FixedValuePatchField<T>$',
     'timeVaryingMappedFixedValue'),
    ('basic/basic_zero_gradient.H', 'decl', r'^inline void startMappedFromValue\(PatchList& boundary\)$',
     'startFromValue over a patch list; zeroGradient, fixedInternalValue, extrapolatedCalculated'),
    ('wallFunctions/wall_function_epsilon_k.H', 'decl',
     r'^class EpsilonWallFunctionPatchField : public ZeroGradientPatchField<T>$',
     'epsilonWallFunction, the atmospheric epsilon/omega and kLowReWallFunction classes'),
    ('basic/basic_fixed_gradient.H', 'decl', r'^class FixedGradientPatchField : public fvPatchField<T>$',
     'fixedGradient'),
    ('multiphase/multiphase_contact_angles.H', 'line',
     r'^// constantAlphaContactAngle \(OF alphaContactAngleTwoPhaseFvPatchScalarField',
     'the contact angles (constant, dynamic, timeVarying)'),
    ('pressure/pressure_fixed_flux.H', 'decl',
     r'^class FixedFluxPressurePatchField : public FixedGradientPatchField<scalar>$',
     'fixedFluxPressure, fixedFluxExtrapolatedPressure, constrainHbyA\'s rule'),
    ('basic/basic_no_slip_empty.H', 'decl', r'^class NoSlipPatchField : public fvPatchField<T>$',
     'noSlip and empty'),
    ('constraint/constraint_symmetry_slip.H', 'decl', r'^class SymmetryPlanePatchField : public fvPatchField<T>$',
     'symmetryPlane, symmetry, slip, partialSlip, fixedNormalSlip, maxwellSlipU'),
    ('wallVelocity/wall_velocity_translating.H', 'decl',
     r'^class TranslatingWallVelocityPatchField : public FixedValuePatchField<vector>$',
     'translatingWallVelocity and fixedNormalInletOutletVelocity'),
    ('constraint/constraint_wedge.H', 'decl', r'^class WedgePatchField : public fvPatchField<T>$', 'wedge'),
    ('basic/basic_calculated.H', 'decl', r'^class ExtrapolatedValuePatchField : public fvPatchField<T>$',
     'the read-and-hold value base and calculated'),
    ('wallFunctions/wall_function_nut.H', 'decl', r'^class NutTabulatedPatchField : public CalculatedPatchField<T>$',
     'the nut wall functions'),
    ('basic/basic_mixed.H', 'decl', r'^class MixedPatchField : public ExtrapolatedValuePatchField<T>', 'mixed'),
    ('multiphase/multiphase_flow_rate_alpha.H', 'decl',
     r'^class VariableHeightFlowRatePatchField : public MixedPatchField<scalar>$',
     'variableHeightFlowRate(InletVelocity), outletPhaseMeanVelocity, permeableAlphaPressureInletOutletVelocity'),
    ('pressureVelocity/pressure_velocity_flux.H', 'decl', r'^enum class PressureFluxKind : int$',
     'the pressure-driven velocity inlets (pressureInletVelocity and its relatives)'),
    ('velocityInlets/velocity_inlets_outlets_geometric.H', 'decl', r'^enum class ScaledProfileKind : int$',
     'the flow-rate outlets\' scaled profile, and the geometric inlets (swirl, cylindrical, swirlFlowRate)'),
    ('velocityInlets/velocity_inlets_outlets_geometric.H', 'decl', r'^enum class GeometricInletKind : int$', None),
    ('pressureVelocity/pressure_velocity_par_slip.H', 'decl',
     r'^class PressureInletOutletParSlipVelocityPatchField : public MixedPatchField<vector>$',
     'pressureInletOutletParSlipVelocity'),
    ('multiphase/multiphase_prgh.H', 'decl',
     r'^class PrghPermeableAlphaTotalPressurePatchField : public MixedPatchField<scalar>$',
     'the p_rgh conditions, phaseHydrostaticPressure, interstitialInletVelocity'),
    ('inletOutlet/inlet_outlet_freestream.H', 'decl', r'^class InletOutletPatchField : public MixedPatchField<T>',
     'inletOutlet and freestream with a freestreamBC'),
    ('inletOutlet/inlet_outlet_advective.H', 'decl', r'^class AdvectivePatchField : public MixedPatchField<T>$',
     'advective (and acousticWaveTransmissive)'),
    ('turbulentInlets/turbulent_inlets_synthetic.H', 'decl',
     r'^class TurbulentDigitalFilterInletPatchField : public FixedValuePatchField<vector>$',
     'turbulentDigitalFilterInlet, turbulentDFSEMInlet, turbulentInlet on a vector'),
    ('mapped/mapped_family.H', 'decl', r'^class MappedFixedValuePatchField : public FixedValuePatchField<vector>$',
     'the mapped family'),
    ('turbulentInlets/turbulent_inlets_ras.H', 'decl',
     r'^class TurbulentInletPatchField : public InletOutletPatchField<T>$',
     'the RAS inlets derived from inletOutlet'),
    ('inletOutlet/inlet_outlet_outlet_inlet.H', 'decl', r'^class OutletInletPatchField : public MixedPatchField<T>',
     'outletInlet'),
    ('pressureVelocity/pressure_velocity_piov.H', 'decl', r'^class PressureInletOutletVelocityPatchField : ',
     'pressureInletOutletVelocity'),
    ('constraint/constraint_coupled.H', 'decl', r'^class ProcessorFvPatchField : public fvPatchField<T>$',
     'processor, cyclic and the coupled cyclic'),
    ('jump/jump_cyclic.H', 'decl', r'^class PorousBafflePressurePatchField : public CoupledCyclicPatchField<scalar>$',
     'porousBafflePressure, fan and the jump cyclics, their placeholders, swirlFanVelocity'),
    ('common/common_inlet_or_value.H', 'decl', r'^struct InletOrValue$', 'inletOrValue'),
    ('wallVelocity/wall_velocity_rotating.H', 'decl',
     r'^class RotatingWallVelocityPatchField : public FixedValuePatchField<vector>$', 'rotatingWallVelocity'),
    ('pressure/pressure_family_scope.H', 'decl', r'^enum PressureFamilyCarried : unsigned$',
     'PressureFamilyScope and what it carries'),
    ('thermal/thermal_scopes.H', 'decl', r'^inline bool& thermalPatchesCarried\(\)$',
     'the thermal, radiation, thermal-coupling, fixedRho (and maxwellSlipU) scopes; the thermal refusals'),
    ('common/common_entry_helpers.H', 'decl', r'^inline FoamDict patchEntryDict\($',
     'the patch-entry readers and the case gravity'),
    ('pressure/pressure_u11.H', 'decl',
     r'^class UniformDensityHydrostaticPressurePatchField : public FixedValuePatchField<scalar>$',
     'the U11 conditions, outletMachNumberPressure, supersonicFreestream and the family\'s clock'),
    ('function1/function1_fixed_profile.H', 'decl', r'^inline T genericProfileValue\($', 'fixedProfile'),
    ('basic/basic_direction_mixed.H', 'decl', r'^class DirectionMixedPatchField : public fvPatchField<vector>$',
     'directionMixed'),
    ('genericUpdate/generic_update_conditions.H', 'decl', r'^inline scalar fixedMeanMagnitude\(scalar v\)$',
     'fixedMean(OutletInlet), copiedFixedValue, fixedShearStress, fluxCorrectedVelocity, pressurePIDControl'),
    ('jump/jump_active_baffle.H', 'decl',
     r'^class ActiveBaffleVelocityPatchField : public FixedValuePatchField<vector>$', 'activeBaffleVelocity'),
    ('genericUpdate/generic_update_scope.H', 'decl', r'^enum GenericUpdateCarried : unsigned$',
     'GenericUpdateScope and what it carries'),
    ('wallFunctions/wall_function_scope.H', 'decl', r'^enum WallFunctionCarried : unsigned$',
     'WallFunctionScope and what it carries'),
    # the factory's declaration
    (KEEP, 'decl', r'^std::unique_ptr<fvPatchField<T>> makePatchFieldImpl\(const FvPatch& p, const PatchFieldData<T>& d\);$',
     None),
    ('common/common_process_flags.H', 'decl', r'^inline bool& patchExpressionsEvaluated\(\)$',
     'the factory\'s process flags and registered fields'),
    ('velocityInlets/velocity_inlets_flow_rate_density.H', 'decl', r'^struct FlowRateDensity$',
     'the density a mass flow rate divides by'),
    ('common/common_type_names.H', 'decl',
     r'^inline std::vector<std::pair<std::string, std::string>>& builtExprPatches\(\)$',
     'patchFieldTypeNames, the factory\'s type table'),
    ('velocityInlets/velocity_inlets_make_scaled_profile.H', 'line',
     r'^// ScaledProfileVelocityPatchField from a patch\'s data:', 'makeScaledProfileVelocity'),
    ('wallFunctions/wall_function_blender.H', 'decl', r'^WallBlender resolveWallBlender\(const PatchFieldData<T>& d\)$',
     'the sublayer blender of a patch entry'),
    ('inletOutlet/inlet_outlet_make_freestream_bc.H', 'decl',
     r'^std::unique_ptr<fvPatchField<T>> makePatchField\(const FvPatch& p, const PatchFieldData<T>& d\);$',
     'freestream with a freestreamBC sub-condition (makeFreestreamBC)'),
    # makePatchField, and makePatchFieldImpl's head: the refusal of a type outside the table, the energy family's note
    (KEEP, 'decl', r'^std::unique_ptr<fvPatchField<T>> makePatchField\(const FvPatch& p, const PatchFieldData<T>& d\)$',
     None),
    # ---- makePatchFieldImpl's chain ----
    ('multiphase/multiphase_factory_contact_angles.H', 'line',
     r'^    if constexpr \(std::is_same_v<T, scalar>\)\n    \{\n        if \(d\.type == "constantAlphaContactAngle"\)$',
     'the contact angles'),
    ('basic/basic_factory_fixed_gradient.H', 'decl',
     r'^    if \(d\.type == "fixedGradient" \|\| d\.type == "gradientEnergy"\)$', 'fixedGradient, gradientEnergy'),
    ('pressureVelocity/pressure_velocity_factory_tangential.H', 'decl',
     r'^    if \(d\.type == "pressureInletOutletVelocity" && d\.hasTangentialVelocity\)$',
     'pressureInletOutletVelocity with a tangentialVelocity'),
    ('pressure/pressure_factory_p0_forms.H', 'decl',
     r'^    if \(d\.type == "totalPressure" && d\.hasP0 && d\.totalRefKey != "p0"\)$',
     'the p0 forms totalPressure and uniformTotalPressure refuse'),
    ('inletOutlet/inlet_outlet_factory_abl_function1.H', 'decl', r'^    if \(d\.hasABL && !d\.unsupportedFunction1\.empty\(\)\)$',
     'a time-varying atmBoundaryLayer entry, refused'),
    ('codedExpr/coded_expr_factory_uniform_fixed_value.H', 'decl',
     r'^    if \(d\.type == "uniformFixedValue" && d\.hasPatchExpr\)$', 'uniformFixedValue with an expression uniformValue'),
    ('function1/function1_factory_entry_forms.H', 'decl',
     r'^    if \(d\.type == "uniformFixedValue" && !d\.unsupportedFunction1\.empty\(\)\)$',
     'the Function1 forms refused (uniformFixedValue, the generic family, fixedProfile)'),
    ('genericUpdate/generic_update_factory_fixed_mean.H', 'decl',
     r'^    if \(d\.type == "fixedMean" \|\| d\.type == "fixedMeanOutletInlet"\)$', 'fixedMean, copiedFixedValue'),
    ('basic/basic_factory_direction_mixed_fixed_value.H', 'decl', r'^    if \(d\.type == "directionMixed"\)$',
     'directionMixed and the fixedValue family'),
    ('codedExpr/coded_expr_factory.H', 'decl', r'^    if \(d\.type == "codedMixed"\)$',
     'codedMixed, exprFixedValue, exprMixed'),
    ('basic/basic_factory_no_slip_zero_gradient.H', 'decl',
     r'^    if \(d\.type == "noSlip"\) +return std::make_unique<NoSlipPatchField<T>>\(p\);$',
     'noSlip, zeroGradient, fixedInternalValue'),
    ('pressure/pressure_factory.H', 'decl', r'^    if \(d\.type == "fixedFluxPressure"\)$',
     'fixedFluxPressure to totalPressure: the pressure family'),
    ('multiphase/multiphase_factory_permeable_alpha.H', 'decl',
     r'^    if \(d\.type == "permeableAlphaPressureInletOutletVelocity"\)$', 'permeableAlphaPressureInletOutletVelocity'),
    ('velocityInlets/velocity_inlets_factory_geometric.H', 'decl',
     r'^    if \(d\.type == "swirlInletVelocity" \|\| d\.type == "cylindricalInletVelocity"',
     'swirlInletVelocity, cylindricalInletVelocity, swirlFlowRateInletVelocity'),
    ('pressureVelocity/pressure_velocity_factory_flux.H', 'decl',
     r'^    if \(d\.type == "pressureInletVelocity" \|\| d\.type == "pressureInletUniformVelocity"$',
     'the pressure-driven velocity inlets'),
    ('jump/jump_factory.H', 'decl', r'^    if \(d\.type == "fan"\)$',
     'fan, the AMI jumps, swirlFanVelocity, activeBaffleVelocity, fixedJump, porousBafflePressure'),
    ('multiphase/multiphase_factory.H', 'decl',
     r'^    if \(d\.type == "prghPressure" \|\| d\.type == "prghTotalPressure" \|\| d\.type == "alphaFixedPressure"\)$',
     'the p_rgh and phase conditions'),
    ('velocityInlets/velocity_inlets_factory_flow_rate.H', 'decl',
     r'^    if \(d\.type == "flowRateOutletVelocity" \|\| d\.type == "matchedFlowRateOutletVelocity"\)$',
     'the flow-rate outlets and inlet, surfaceNormalFixedValue'),
    ('mapped/mapped_factory_time_varying.H', 'decl', r'^    if \(d\.type == "timeVaryingMappedFixedValue"\)',
     'timeVaryingMappedFixedValue'),
    # the chain's shared locals: readValueOf, requireInletKey
    (KEEP, 'decl', r'^    auto readValueOf = \[&\]\(\) -> std::vector<T>$', None),
    ('turbulentInlets/turbulent_inlets_factory_synthetic.H', 'decl',
     r'^    if \(d\.type == "turbulentDigitalFilterInlet"\)$', 'turbulentDigitalFilterInlet, turbulentInlet'),
    ('mapped/mapped_factory.H', 'decl', r'^    if \(d\.type == "mapped" \|\| d\.type == "mappedField"',
     'the mapped family'),
    ('turbulentInlets/turbulent_inlets_factory_dfsem.H', 'decl', r'^    if \(d\.type == "turbulentDFSEMInlet"\)$',
     'turbulentDFSEMInlet'),
    ('inletOutlet/inlet_outlet_factory.H', 'decl', r'^    if \(d\.type == "advective"\)$',
     'advective, acousticWaveTransmissive, inletOutlet, outletInlet'),
    ('turbulentInlets/turbulent_inlets_factory_ras.H', 'decl',
     r'^    if \(d\.type == "turbulentIntensityKineticEnergyInlet"', 'the RAS inlets'),
    ('inletOutlet/inlet_outlet_factory_freestream.H', 'decl',
     r'^    if \(d\.type == "freestream" \|\| d\.type == "freestreamVelocity" \|\| d\.type == "freestreamPressure"\)$',
     'the freestream family'),
    ('basic/basic_factory_mixed.H', 'decl', r'^    if \(d\.type == "mixed" \|\| d\.type == "mixedEnergy"\)$',
     'mixed, mixedEnergy'),
    ('pressureVelocity/pressure_velocity_factory_piov.H', 'decl', r'^    if \(d\.type == "pressureInletOutletVelocity"\)$',
     'pressureInletOutletVelocity'),
    ('wallFunctions/wall_function_factory.H', 'decl', r'^    if \(d\.type == "kqRWallFunction"\)',
     'the wall functions'),
    ('constraint/constraint_factory.H', 'decl', r'^    if \(\(d\.type == "cyclic" \|\| d\.type == "cyclicSlip"',
     'the cyclics, the coupled interfaces, empty, symmetry, wedge'),
    ('basic/basic_factory_calculated.H', 'decl', r'^    if \(d\.type == "cellMotion"\)',
     'cellMotion, calculated, extrapolatedCalculated'),
    ('inletOutlet/inlet_outlet_factory_abl.H', 'decl', r'^    auto atmInlet = \[&\]',
     'atmBoundaryLayerInlet{Velocity,K,Epsilon,Omega}'),
    ('multiphase/multiphase_factory_free_surface.H', 'decl',
     r'^    if \(d\.type == "freeSurfacePressure" \|\| d\.type == "freeSurfaceVelocity"\)$',
     'freeSurfacePressure and freeSurfaceVelocity, refused'),
    ('thermal/thermal_factory_coupling.H', 'decl',
     r'^    if \(isThermalCouplingType\(d\.type\) && thermalCouplingCarried\(\)\)$',
     'the coupled thermal conditions, fixedRho, their refusals'),
    ('pressure/pressure_factory_mach_supersonic.H', 'decl', r'^    if \(d\.type == "outletMachNumberPressure"\)$',
     'outletMachNumberPressure, supersonicFreestream'),
    ('thermal/thermal_factory.H', 'decl', r'^    if \(d\.type == "fixedIncidentRadiation"\)$',
     'the thermal conditions on T and the Marshak conditions on G'),
    ('wallVelocity/wall_velocity_factory.H', 'decl', r'^    if \(d\.type == "movingWallVelocity"\)$',
     'the wall velocities, fixedNormalInletOutletVelocity'),
    ('pressureVelocity/pressure_velocity_factory_par_slip_rotating.H', 'decl',
     r'^    if \(d\.type == "pressureInletOutletParSlipVelocity"\)$',
     'pressureInletOutletParSlipVelocity, rotatingPressureInletOutletVelocity'),
    ('genericUpdate/generic_update_factory_conditions.H', 'decl', r'^    if \(d\.type == "fixedShearStress"\)$',
     'fixedShearStress, pressurePIDControlInletVelocity, fluxCorrectedVelocity'),
    ('constraint/constraint_factory_slip.H', 'decl', r'^    if \(d\.type == "maxwellSlipU"\)$',
     'maxwellSlipU, partialSlip, fixedNormalSlip'),
    # the end of the chain
    (KEEP, 'decl',
     r'^    throw std::runtime_error\("brae: unsupported BC type \'" \+ d\.type \+ "\' on patch " \+ p\.name\);$', None),
    ('inletOutlet/inlet_outlet_update_mixed_freestream.H', 'decl', r'^void updateMixedFreestream\($',
     'updateMixedFreestream, the freestream valueFraction update'),
    (KEEP, 'line', r'^\} // namespace brae$', None),
]

LEAD_IN = re.compile(r'^\s*//|^template\s*<.*>\s*$')
INCLUDE = re.compile(r'^#include "(%s/[^"]+)"' % re.escape(FAMILY_DIR))


class Refused(Exception):
    pass


def is_fragment(target):
    return '_factory' in os.path.basename(target)


def preamble(target, title):
    family = target.split('/')[0]
    if is_fragment(target):
        return ('// makePatchFieldImpl (fv_patch_field.cuh), family %s:\n'
                '//     %s\n'
                '// A fragment of the factory\'s body, included there once at its place in the chain of branches; the chain\n'
                '// is first-match, so its order is the factory\'s. It uses the function\'s parameters and the locals\n'
                '// declared before it, and is not a header of its own.\n\n'
                % (family, title))
    return ('// fv_patch_field.cuh, family %s:\n'
            '//     %s\n'
            '// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file\'s order. It uses\n'
            '// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.\n\n'
            % (family, title))


def include_line(target, title):
    return '#include "%s/%s"\n' % (FAMILY_DIR, target)


def split_lines(text):
    """The lines of text, each with its '\\n' (the last one may have none): exactly ''.join(...) == text."""
    return re.findall(r'[^\n]*\n|[^\n]+\Z', text)


def read(path):
    with open(path, 'rb') as f:
        return f.read().decode('utf-8', 'surrogateescape')


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(text.encode('utf-8', 'surrogateescape'))


def sha(text):
    return hashlib.sha256(text.encode('utf-8', 'surrogateescape')).hexdigest()


def plan(text):
    """[(target, title, start, end)] covering every line of `text` in order, adjacent same-target pieces merged."""
    if re.search(INCLUDE.pattern, text, re.M):
        raise Refused('%s already includes family files: it is split (use --verify)' % MAIN)
    lines = split_lines(text)
    starts_off = [0]
    for ln in lines[:-1]:
        starts_off.append(starts_off[-1] + len(ln))
    titles = {}
    found = []
    for target, kind, anchor, title in PIECES:
        if kind not in ('decl', 'line'):
            raise Refused('anchor %r: unknown kind %r' % (anchor, kind))
        matches = list(re.finditer(anchor, text, re.M))
        if len(matches) != 1:
            raise Refused('anchor %r matches %d times (it must match exactly once)' % (anchor, len(matches)))
        off = matches[0].start()
        i = bisect.bisect_right(starts_off, off) - 1
        if starts_off[i] != off:
            raise Refused('anchor %r does not match at the start of a line (line %d)' % (anchor, i + 1))
        if kind == 'decl':
            while i > 0 and LEAD_IN.match(lines[i - 1]):
                i -= 1
        if target is not None:
            if title is not None:
                if target in titles:
                    raise Refused('%s is given a title twice' % target)
                titles[target] = title
            elif target not in titles:
                raise Refused('%s: its first piece must carry the title' % target)
            if target.split('/')[0] not in FAMILIES:
                raise Refused('%s: no family %r in FAMILIES' % (target, target.split('/')[0]))
            if not target.endswith('.H') or target.count('/') != 1:
                raise Refused('%s: a family file is <family>/<name>.H' % target)
        found.append((target, i, anchor))
    if found[0][1] != 0:
        raise Refused('the first piece must start at line 1')
    for (t0, s0, a0), (t1, s1, a1) in zip(found, found[1:]):
        if s1 <= s0:
            raise Refused('piece %r starts at line %d, not after the previous piece %r (line %d): the anchors are out '
                          'of order or a lead-in reaches back into the previous piece' % (a1, s1 + 1, a0, s0 + 1))
    pieces = []
    for k, (target, start, anchor) in enumerate(found):
        end = found[k + 1][1] if k + 1 < len(found) else len(lines)
        if pieces and pieces[-1][0] == target:
            pieces[-1] = (target, pieces[-1][1], pieces[-1][2], end)
        else:
            pieces.append((target, titles.get(target), start, end))
    seen = set()
    for target, title, start, end in pieces:
        if target is None:
            continue
        if target in seen:
            raise Refused('%s would take two runs of the file that are not adjacent; one file is one run' % target)
        seen.add(target)
        body = lines[start:end]
        if is_fragment(target):
            bad = [start + j + 1 for j, ln in enumerate(body) if ln.strip() and not ln.startswith((' ', '\t'))]
            if bad:
                raise Refused('%s is a factory fragment but its line %d is not indented: the piece is not inside the '
                              'factory\'s body' % (target, bad[0]))
        else:
            first = next((ln for ln in body if ln.strip()), '')
            if first[:1] in (' ', '\t'):
                raise Refused('%s is a class file but starts indented (line %d)' % (target, start + 1))
    return lines, pieces


def render(lines, pieces):
    """(new fv_patch_field.cuh, {target: text})."""
    main = []
    files = {}
    for target, title, start, end in pieces:
        if target is None:
            main.extend(lines[start:end])
        else:
            written = include_line(target, title) + preamble(target, title)
            if '"' in title or max(len(ln) for ln in written.split('\n')) > 120:
                raise Refused('%s: its title makes a line over 120 columns, or holds a quote' % target)
            main.append(include_line(target, title))
            files[target] = preamble(target, title) + ''.join(lines[start:end])
    return ''.join(main), files


def reassemble(main_text, read_family):
    """The original fv_patch_field.cuh from a split one: each family #include replaced by its file less its header."""
    titles = {t: ti for t, _, _, ti in PIECES if t is not None and ti is not None}
    out = []
    for ln in split_lines(main_text):
        m = INCLUDE.match(ln)
        if not m:
            out.append(ln)
            continue
        target = m.group(1)[len(FAMILY_DIR) + 1:]
        if target not in titles:
            raise Refused('fv_patch_field.cuh includes %s, which is not one of PIECES\' files' % m.group(1))
        if ln != include_line(target, titles[target]):
            raise Refused('the #include of %s is not the line this script writes:\n  %r' % (target, ln))
        body = read_family(target)
        head = preamble(target, titles[target])
        if not body.startswith(head):
            raise Refused('%s does not begin with the header this script writes' % target)
        out.append(body[len(head):])
    return ''.join(out)


def check_names(root, files):
    """Every family file's name is new under src/ and tests/: brae resolves its headers by name."""
    names = {os.path.basename(t): t for t in files}
    fam_root = os.path.join(root, os.path.dirname(MAIN), FAMILY_DIR)
    clash = []
    for top in ('src', 'tests'):
        for d, dirs, fs in os.walk(os.path.join(root, top)):
            if os.path.abspath(d).startswith(os.path.abspath(fam_root)):
                continue
            for f in fs:
                if f in names:
                    clash.append('%s (the name of %s)' % (os.path.relpath(os.path.join(d, f), root), names[f]))
    if clash:
        raise Refused('family file names already used: ' + '; '.join(clash))
    if len(names) != len(files):
        raise Refused('two family files share a name')


def describe(lines, pieces):
    rows = []
    for target, title, start, end in pieces:
        body = ''.join(lines[start:end])
        # what the piece declares at namespace scope (column 0): classes, structs, enums, functions
        decls = re.findall(r'^(?:class|struct|enum(?: class)?)\s+(\w+)\b(?!\s*;)', body, re.M)
        funcs = [f for f in re.findall(r'^(?![ \t/#])(?!template\b|class\b|struct\b|enum\b)[A-Za-z_][\w:<>,&\* ]*?'
                                       r'[\s\*&]([A-Za-z_]\w*)\([^;]*$', body, re.M)]
        types = []
        for t in re.findall(r'd\.type == "([^"]+)"', body):
            if t not in types:
                types.append(t)
        rows.append((target, title, start + 1, end, decls, funcs, types))
    return rows


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', default=os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', action='store_true')
    g.add_argument('--apply', action='store_true')
    g.add_argument('--verify', action='store_true')
    g.add_argument('--reassemble', metavar='OUT')
    g.add_argument('--map', action='store_true')
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    main_path = os.path.join(root, MAIN)
    fam_root = os.path.join(os.path.dirname(main_path), FAMILY_DIR)
    current = read(main_path)

    def read_family(target):
        return read(os.path.join(fam_root, target))

    try:
        if a.verify or a.reassemble:
            original = reassemble(current, read_family)
            if a.reassemble:
                write(os.path.abspath(a.reassemble), original)
                print('reassembled %s (%d lines, sha256 %s) -> %s'
                      % (MAIN, len(split_lines(original)), sha(original), a.reassemble))
                return 0
            lines, pieces = plan(original)
            new_main, files = render(lines, pieces)
            problems = []
            if new_main != current:
                problems.append('fv_patch_field.cuh differs from the split of its reassembled original')
            for target, text in sorted(files.items()):
                p = os.path.join(fam_root, target)
                if not os.path.exists(p):
                    problems.append('%s is missing' % target)
                elif read(p) != text:
                    problems.append('%s differs from the split' % target)
            extra = []
            for d, _, fs in os.walk(fam_root):
                for f in fs:
                    rel = os.path.relpath(os.path.join(d, f), fam_root)
                    if rel not in files:
                        extra.append(rel)
            problems += ['%s is not a file of the split' % e for e in sorted(extra)]
            for p in problems:
                print('FAIL: ' + p)
            if problems:
                return 1
            print('ok: fv_patch_field.cuh and its %d family files are exactly this script\'s split of the original they '
                  'reassemble to (%d lines, sha256 %s)' % (len(files), len(lines), sha(original)))
            return 0

        lines, pieces = plan(current)
        new_main, files = render(lines, pieces)
        check_names(root, files)
        if reassemble(new_main, lambda t: files[t]) != current:
            raise Refused('the split does not reassemble to the original (a bug in this script)')

        if a.map:
            for target, title, s, e, decls, funcs, types in describe(lines, pieces):
                where = 'fv_patch_field.cuh' if target is None else '%s/%s' % (FAMILY_DIR, target)
                print('%-74s %5d-%-5d %5d lines' % (where, s, e, e - s + 1))
                if decls:
                    print('    declares: ' + ', '.join(decls))
                if funcs:
                    print('    functions: ' + ', '.join(funcs))
                if types:
                    print('    types: ' + ', '.join(types))
            return 0

        kept = sum(e - s for t, _, s, e in pieces if t is None)
        print('plan: %s, %d lines (sha256 %s): %d family files in %d families, %d lines kept in fv_patch_field.cuh '
              '(which becomes %d lines)' % (MAIN, len(lines), sha(current), len(files),
                                           len({t.split('/')[0] for t in files}), kept, len(split_lines(new_main))))
        if a.check:
            for target, title, s, e in pieces:
                print('  %5d-%-5d %-62s %s' % (s + 1, e, target or '(kept)', title or ''))
            print('ok: the split reassembles to the original byte for byte (in memory; nothing written)')
            return 0

        # --apply
        existing = [t for t in files if os.path.exists(os.path.join(fam_root, t))]
        if existing:
            raise Refused('family files exist already (%s): restore the tree before splitting again' % existing[0])
        for target, text in files.items():
            write(os.path.join(fam_root, target), text)
        write(main_path, new_main)
        back = reassemble(read(main_path), read_family)
        if back != current:
            raise Refused('the files written do not reassemble to the original')
        print('ok: wrote %d family files under %s and the new %s; read back, they reassemble to the original byte for '
              'byte (sha256 %s)' % (len(files), os.path.relpath(fam_root, root), MAIN, sha(back)))
        return 0
    except Refused as e:
        print('REFUSED: %s' % e, file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
