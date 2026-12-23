#!/usr/bin/env python3
"""Split src/applications/solvers/simpleFoam/device_simple_foam.cu into in-place fragments, by code anchors.

device_simple_foam.cu is DeviceSimpleSolver, the driver simpleFoam, pimpleFoam and rhoSimpleFoam share. Its boundary
conditions live in it in three shapes: the construction-time set-up of each family (inside the constructor), the
families' own member functions, and the call blocks where the steps run the updates at OpenFOAM's points (the fvMatrix
constructors, the evaluates). This script moves each such region, unchanged, into a file of its own under
device_simple_foam/, and leaves an `#include` of that file where the region was. The .cu stays ONE translation unit:
the preprocessor puts every region back where it came from, so the compiled unit is the same text
(tools/split/check_tu_identity.py proves it, preprocessed source and SASS).

The fragments are `.H` files, as OpenFOAM's solvers include UEqn.H and pEqn.H inside main(): code included in place,
not headers. The header search path (cmake/BraeSourceLayout.cmake, directories that hold a .cuh) does not change, and
the tree's text audits (tools/default_audit.py, resize_audit.py, cache_key_audit.py) read such a file where it is
included.

A region is named by anchors, never by line numbers, so the split can be made again after the monolithic file moves:
`first` and `last` are text found on exactly one line of the region's scope -- the whole file for a namespace-scope
region, the function's body for one inside a function -- and the region is every complete item (definition or
statement, with its leading comment) from the item holding `first` to the item holding `last`. A missing or ambiguous
anchor, a region that does not begin and end on whole items, or one that uses __LINE__/__FILE__/assert is refused,
and nothing is written.

usage:
  split_device_simple_foam.py [--repo DIR] [--from-rev REV] --map    the region map, in source order
  split_device_simple_foam.py [--repo DIR] [--from-rev REV] --write  apply the split to the working tree
  split_device_simple_foam.py [--repo DIR] --join [--out FILE]       put the fragments back: the monolithic text
  split_device_simple_foam.py [--repo DIR] --verify REV              the joined working tree == REV's file, byte for byte
The monolithic input is REV's file (--from-rev), else the working file, joined first when it is already split.

To split again after the monolithic file has changed on the base branch: start from the base, take this script,
run `--from-rev HEAD --write` and `--verify HEAD`, then compare the translation unit (check_tu_identity.py --before
HEAD --after WORKTREE). An anchor the change removed or duplicated is refused by name; move it in REGIONS.
Python standard library only.
"""
import argparse
import os
import re
import subprocess
import sys
import textwrap

SOURCE = 'src/applications/solvers/simpleFoam/device_simple_foam.cu'
FRAGDIR = 'device_simple_foam'          # beside SOURCE
EXT = '.H'
INCLUDE = re.compile(r'^(?P<indent>[ \t]*)#include "' + FRAGDIR + r'/(?P<name>\w+)' + re.escape(EXT) + r'"')

# ---------------------------------------------------------------------------------------------------------------------
# the region map. scope 'ns': definitions at namespace scope; scope 'fn': statements at the top level of the body of
# the function whose head line holds `within` (with `block`, of the block inside it whose head line holds `block`,
# a loop's or a branch's). `lead` (optional) starts the region at that line of the first item's
# leading comment, leaving the comment lines above it (which describe what follows the region) where they are. `outer`
# (namespace scope only) takes the item one namespace out: the whole `namespace { ... }` that holds the anchor.
# `title` is the fragment's first line; `serves` says which families and which OpenFOAM points the region carries
# (printed by --map). A region inside a function that declares a name the function reads after it says so in its
# header (found from the code, not written here).
# ---------------------------------------------------------------------------------------------------------------------
CTOR = 'DeviceSimpleSolver::DeviceSimpleSolver('
MOM = 'void DeviceSimpleSolver::solveMomentumPredictor(DeviceSimpleResidual& res)'
PRS = 'void DeviceSimpleSolver::correctPressureVelocity('
TRB = 'void DeviceSimpleSolver::correctTurbulence(bool releaseGradUMemo)'
RHO = 'DeviceSimpleResidual DeviceSimpleSolver::rhoSimpleStep()'
NONORTH = 'for (int nonOrthPass = 0; nonOrthPass < nPass; ++nonOrthPass)'

REGIONS = [
    # --- helpers in the file's anonymous namespace -------------------------------------------------------------------
    dict(name='bc_wall_function_kernels', scope='ns',
         first='void kLowReWallKernel(', last='void nutkRoughWallKernel(',
         title="kLowReWallFunction's and nutkRoughWallFunction's per-face kernels",
         serves='wall functions (k, nut): the kernels updateKLowReWall and applyNutkRoughWall launch'),
    dict(name='bc_turbulence_switch_rules', scope='ns',
         first='bool switchesAtTurbulenceCorrection(const DeviceSimpleControls& c)',
         last='bool mixingLengthInletPatchCmu(const DeviceSimpleControls& c)',
         title="which closures switch k and epsilon|omega at the turbulence correction; the mixing-length inlets' Cmu",
         serves='inletOutlet switching on k/epsilon/omega/nuTilda (update instant), turbulent inlets'),
    dict(name='bc_start_value_helpers', scope='ns',
         first='bool collectMappedStart(', last='void refuseHeldStart(',
         title="the patches that start from the file's value: mapped starts, held uniformFixedGradient/uniformMixed",
         serves='start-from-value patches (timeVaryingMappedFixedValue, uniformNormalFixedValue, rotatingWallVelocity, '
                'uniformFixedGradient, uniformMixed) and their refusal'),
    # --- the constructor: each family's set-up -----------------------------------------------------------------------
    dict(name='setup_jump_pairs', scope='fn', within=CTOR,
         first='// fan pairs (FanPatchField on p): the owner patch',
         last='// fixedJumpAMI and uniformJumpAMI on p (the placeholder',
         title='set-up: the jump pairs on p (fan, fixedJump, uniformJump, porousBafflePressure; the AMI jumps)',
         serves='cyclic and cyclicAMI jump families on p; their refusals'),
    dict(name='setup_start_values', scope='fn', within=CTOR,
         first='mappedStartPending_[0] = collectMappedStart(U, fvp, mappedStartIdx_[0], mappedStartVal_[0]);',
         last='// uniformFixedGradient and uniformMixed with a `value` on U or p',
         title="set-up: U's and p's start-from-value patches (mapped starts, held starts)",
         serves='start-from-value patches on U and p (applyMappedStart, holdStartUpdate)'),
    dict(name='setup_swirl_fan', scope='fn', within=CTOR,
         first='// swirlFanVelocity on U (SwirlFanSpec)', last='// swirlFanVelocity on U (SwirlFanSpec)',
         title='set-up: swirlFanVelocity pairs on U',
         serves='swirlFanVelocity (a jump pair on U)'),
    dict(name='setup_pressure_constraint', scope='fn', within=CTOR,
         first='// fixedFluxPressure: the pressure corrector runs constrainPressure',
         last='// fixedFluxPressure: the pressure corrector runs constrainPressure',
         title="set-up: fixedFluxPressure's faces and pcorr's boundary",
         serves='fixedFluxPressure (constrainPressure), CorrectPhi pcorr boundary'),
    dict(name='setup_wall_nut', scope='fn', within=CTOR,
         first='wall_ = buildDeviceWallData(m, g, fvp, U, ctl_.turbWallPatch);',
         last='// all-extrapolated boundary -> gathers a cell field to boundary faces',
         title="set-up: the wall data and nut's patches (wall functions, calculated nut), the wall-face map",
         serves='wall functions on nut/epsilon/omega, calculated nut, boundary nuEff'),
    dict(name='setup_velocity_patches', scope='fn', within=CTOR,
         first='if (U.boundary[pi]->wedgeFaceT())   // axisymmetric wedge: the value is the ROTATED cell value',
         last="// p's fixedFluxExtrapolatedPressure faces where U fixes its value",
         title="set-up: U's patch kinds the corrector reads (wedge, inletOutlet, fixedGradient, permeable, "
               "pressure-driven inlets, fixedFluxExtrapolatedPressure)",
         serves='wedge, inletOutlet U, fixedGradient U, permeableAlphaPressureInletOutletVelocity, '
                'pressure-driven velocity inlets, fixedFluxExtrapolatedPressure'),
    dict(name='setup_pressure_family', scope='fn', within=CTOR,
         first="// p's uniformDensityHydrostaticPressure patches (updateHydrostaticP)",
         last="// p's rotatingTotalPressure patches (updateTotalPressure)",
         title="set-up: p's pressure family (hydrostatic, syringe, plenum, outletMachNumber, rotatingTotalPressure) "
               "and supersonicFreestream",
         serves='pressure-family updates at the pressure assembly; supersonicFreestream U'),
    dict(name='setup_flow_rate_patches', scope='fn', within=CTOR,
         first="// U's swirlFlowRateInletVelocity patches (see updateSwirlFlowRateMassU)",
         last='setActiveBaffles(g, fvp, U, cyclics);',
         title="set-up: U's flow-rate patches (swirlFlowRate, flow-rate outlets), the generic updates, PID, baffles",
         serves='flow-rate sums (swirlFlowRateInletVelocity, flowRateOutletVelocity, scaledProfile), fixedMean, '
                'copiedFixedValue, directionMixed, pressurePIDControlInletVelocity, activeBaffleVelocity'),
    dict(name='setup_stored_mixed', scope='fn', within=CTOR,
         first='// any freestreamVelocity/Pressure (mixed) far-field patch present',
         last='// ADVECTIVE U patches: which faces',
         title='set-up: the mixed patches with stored values (freestream family, advective)',
         serves='freestreamVelocity/Pressure, advective: stored mixed values'),
    dict(name='setup_turbulent_inlets', scope='fn', within=CTOR,
         first='// DIGITAL-FILTER INLETS:', last='// DIGITAL-FILTER INLETS:',
         title='set-up: the digital-filter, DFSEM and turbulentInlet inlets',
         serves='turbulentDigitalFilterInlet, turbulentDFSEMInlet, turbulentInlet (per-step random inlets)'),
    dict(name='setup_mapped', scope='fn', within=CTOR,
         first='// THE REST OF THE MAPPED FAMILY ON U (unit U04)', last='// THE REST OF THE MAPPED FAMILY ON U (unit MAP2)',
         title='set-up: the mapped family on U',
         serves='mapped inlets: timeVaryingMappedFixedValue, outletMappedUniformInlet, mappedFlowRate, mappedMixed, '
                'mappedFixedInternalValue and the rest'),
    dict(name='setup_start_evaluate', scope='fn', within=CTOR,
         first="// U's inletOutlet faces as read (InletOutletPatchField keeps the file's value",
         last="if (ctl_.turbulent && ((ctl_.sst && !sstStartEvaluate) || (ctl_.les && !lesStartEvaluate)))",
         title="set-up: the start's patch values (inletOutlet U as read; the closures' first evaluate)",
         serves='inletOutlet stored values at the start; SST/LES start evaluate'),
    dict(name='setup_update_flags', scope='fn', within=CTOR,
         first='// any pressureInletOutletVelocity (directionMixed) U patch present',
         last='// any totalPressure p patch -> recompute its fixedValue refValue',
         title='set-up: which per-step updates run (PIOV, symmetry, the shared diagonal, flowRateInlet, totalPressure)',
         serves='pressureInletOutletVelocity, symmetry/slip, flowRateInletVelocity, totalPressure'),
    dict(name='setup_wall_functions', scope='fn', within=CTOR,
         first='// per-boundary-face wall mask + nearWallDist y',
         last='// kLowReWallFunction on k: which faces',
         title='set-up: the wall mask, the wall distance on the patches, kLowReWallFunction',
         serves='wall functions (nutkWallFunction wall mask, kLowReWallFunction)'),
    dict(name='setup_wedge_start', scope='fn', within=CTOR,
         first="// a wedge's value as its constructor leaves it", last='if (hasWedge_ && !wedgeStartBlend)',
         title="set-up: a wedge's value as its constructor leaves it",
         serves='wedge (the start value)'),
    dict(name='setup_turbulence_fields', scope='fn', within=CTOR,
         first='nv = nut->internal;   // nut is the ONLY turbulence field', last='nv = nut->internal;   // nut is the ONLY turbulence field',
         title="set-up: the turbulence fields' boundaries (k|nuTilda, epsilon|omega, the transition fields)",
         serves='turbulence-field patches: held starts and fixedInternalValue refused, inletOutlet fresh faces, mapped '
                'starts'),
    dict(name='setup_boundary_masks', scope='fn', within=CTOR,
         first='// flat boundary face centres (patch order, cyclic/cyclicAMI excluded)',
         last="// fvc::ddtCorr's per-boundary-face coefficient mask.",
         title="set-up: the boundary face centres, adjustPhi's adjustable mask, ddtCorr's boundary mask",
         serves='absolute-position patches (Cf), adjustPhi on the patch types, ddtCorr on fixed-value patches'),
    # --- member functions by family ---------------------------------------------------------------------------------
    dict(name='bc_coded_expr', scope='ns',
         first='void DeviceSimpleSolver::addCodedBC(', last='DeviceSimpleSolver::codedMixedState(int target) const',
         title='the coded and expression conditions (codedFixedValue, codedMixed, exprFixedValue, exprMixed)',
         serves='coded*/expr* on U, p, k, epsilon|omega: set-up, updateCoeffs, evaluate, stored state'),
    dict(name='bc_rho_start_state', scope='ns',
         first='void DeviceSimpleSolver::pBoundaryHeld(DeviceBuffer<scalar>& pb)',
         last='void DeviceSimpleSolver::revalidateAfterThermo(const std::vector<scalar>* rhoBndSeed)',
         title="rhoSimpleFoam's start: p's held patch values for the thermo, the start state after the thermo",
         serves='freestream p stored values; jump/swirl pairs, flowRateInletVelocity at the compressible start'),
    dict(name='bc_atm_wall_z0', scope='ns',
         first='void DeviceSimpleSolver::applyAtmZ0Time()', last='void DeviceSimpleSolver::applyAtmZ0Time()',
         title="the atmospheric wall functions' z0 at the step's time",
         serves='wall functions: atmEpsilon/atmOmega/atmNutk/atmNut z0 tables of time'),
    dict(name='stage_turbulence_updates', scope='fn', within=TRB,
         first='applyMappedStart(2);', last='if (hasSym_ && symCheckOn())',
         title="the turbulence correction's patch updates (k and epsilon|omega|nuTilda), in the closures' order",
         serves='update stage: turbulence->correct() (kEpsilon.C:247/273, kOmegaSSTBase.C:541/600): mapped starts, '
                'inletOutlet switching, turbulent inlets, coded/expr, copiedFixedValue, kLowReWallFunction; the '
                'symmetry check'),
    dict(name='bc_flow_rate_inlet', scope='ns',
         first='void DeviceSimpleSolver::updateFlowRateInlets()', last='void DeviceSimpleSolver::updateFlowRateInlets()',
         title="flowRateInletVelocity's updateCoeffs",
         serves='flow-rate sums: flowRateInletVelocity (volumetric and mass), at the momentum assembly'),
    dict(name='bc_nut_boundary', scope='ns',
         first='void DeviceSimpleSolver::boundaryNuEff(', last='void DeviceSimpleSolver::refreshNutBoundary()',
         title="nut's and nuEff's patch values: the wall functions, calculated nut, the held boundary",
         serves='wall functions on nut (nutk/nutU/Spalding/rough/low-Re/atm), calculated nut, epsilon wall '
                'coefficients, correctNut patch nut'),
    dict(name='bc_thermo_patch_values', scope='ns', outer=True,
         first='// dst[i] = src[i] wherever mask[i]', last='void DeviceSimpleSolver::validateNutBoundary()',
         title="the energy and density patch values the thermo and the flow-rate patches read; validate()'s nut",
         serves='inletOutlet T held (stored mixed), thermo:rho on the patches (flowRateDensity), the turbulence '
                'rho_b, validate() boundary nut'),
    dict(name='bc_start_values', scope='ns',
         first='void DeviceSimpleSolver::holdStartUpdate(int field)', last='void DeviceSimpleSolver::applyMappedStart(int field)',
         title="the start-from-value patches' first update and release",
         serves='held starts (uniformFixedGradient, uniformMixed), mapped starts on U, p, k, epsilon|omega'),
    dict(name='bc_fixed_mean_p', scope='ns',
         first='void DeviceSimpleSolver::updateFixedMean()', last='void DeviceSimpleSolver::updateFixedMean()',
         title="fixedMean's updateCoeffs on p",
         serves='patch reduction: fixedMean/fixedMeanOutletInlet on p'),
    dict(name='bc_normal_ramps', scope='ns',
         first='void DeviceSimpleSolver::updateNormalRamps()', last='void DeviceSimpleSolver::updateNormalRamps()',
         title="surfaceNormalFixedValue's ramp(t)",
         serves='per-step inlet update: surfaceNormalFixedValue with a ramp'),
    dict(name='bc_pressure_family', scope='ns', outer=True,
         first='__global__ void totalPressurePsiSimpleK(', last='void DeviceSimpleSolver::updateTotalPressure()',
         title='the pressure family: totalPressure (and its psi form), hydrostatic, syringe, plenum, p tables',
         serves='pressure-family updates at the pressure assembly; plenum/syringe state; patch reductions (plenum)'),
    # --- solveMomentumPredictor: U's fvMatrix constructor and the solve's evaluate ---------------------------------
    dict(name='stage_ueqn_first_updates', scope='fn', within=MOM,
         first='updateOutletMachP(0);', last='updateSwirlJump(time_, false);',
         title="UEqn's fvMatrix constructor, first: outletMachNumber's old levels, baffles, mapped start, swirl fan",
         serves='update stage: momentum assembly (fvMatrix.C:396), before anything reads U'),
    dict(name='stage_ueqn_updates', scope='fn', within=MOM,
         first='deviceUpdateInletOutlet(dbU_, phiBnd_);', last='evaluateExprBCs(pMask | turbMask);',
         title="UEqn's fvMatrix constructor: every patch's updateCoeffs at the momentum assembly",
         serves='update stage: momentum assembly. inletOutlet switching (U, p, he, k, epsilon), flowRateInlet, '
                "prevIter copies, freestream, DFM/DFSEM, mapped family, advective, PIOV, flux-driven U, fixedMean U, PID, "
                'maxwellSlip, supersonic, symmetry, wedge, totalPressure/fixedMean/p tables (legacy points), ramps, '
                'coded, expr'),
    dict(name='stage_ueqn_nut_boundary', scope='fn', within=MOM,
         first='// nuEff at boundary FACES, and the boundary nut with it', last='updateFixedShearStressU();',
         title="UEqn's nuEff on the patches (held from correctNut, or evaluated), and fixedShearStress",
         serves='update stage: momentum assembly, the wall functions\' nut as the stress reads it; fixedShearStress'),
    dict(name='stage_ueqn_solve_evaluate', scope='fn', within=MOM,
         first='updateFluxCorrectedU();', last='codedEvaluate(0);',
         title="the momentum solve's U.correctBoundaryConditions()",
         serves='update stage: evaluate after the momentum solve (fluxCorrected, stored freestream/inletOutlet values, '
                'held start release, coded evaluate)'),
    dict(name='bc_constrain_pressure', scope='ns',
         first='void DeviceSimpleSolver::constrainPressureGradients(',
         last='void DeviceSimpleSolver::constrainPressureGradients(',
         title="constrainPressure: fixedFluxPressure's gradient",
         serves='fixedFluxPressure, fixedFluxExtrapolatedPressure (every pressure assembly)'),
    # --- correctPressureVelocity: the jump at the top, HbyA's boundary, p's fvMatrix, p.relax(), U's evaluate ------
    dict(name='stage_pceqn_rho_boundary', scope='fn', within=PRS,
         first="// ...and rho's BOUNDARY with them: `rho = thermo.rho()` is GeometricField::operator=",
         last='// ...but a fixedRho patch, which the assignment leaves as it is (holdFixedRho)',
         title="pcEqn.H's `rho = thermo.rho()` at the top of the corrector, on the patches: rho_b, fixedRho held",
         serves='update stage: the consistent corrector\'s rho refresh (rhoSimpleFoam), fixedRho'),
    dict(name='stage_peqn_fan_jump', scope='fn', within=PRS,
         first='bool fanThermoRho = false;', last='if (fanJumpAtTop)',
         title="the fan's jump as this corrector's pressure assembly will compute it",
         serves='update stage: pressure assembly, the jump pairs (fan, porousBafflePressure)'),
    dict(name='stage_hbya_boundary', scope='fn', within=PRS,
         first="// OF's U.correctBoundaryConditions() -- which solve() runs at the end of the momentum predictor",
         last='if (hasFfepP_)',
         title="HbyA's patch values: U's evaluate before it, constrainHbyA",
         serves='update stage: constrainHbyA (wedge, symmetry, PIOV evaluate; mixed, freestream, inletOutlet, '
                'fixedGradient, directionMixed, permeable, pressure-flux, fluxCorrected, fixedFluxExtrapolatedPressure)'),
    dict(name='stage_peqn_updates', scope='fn', within=PRS,
         lead="// freestreamPressure's updateCoeffs, inside the pressure fvMatrix constructor",
         first="// freestreamPressure's updateCoeffs, inside the pressure fvMatrix constructor",
         last='deviceUpdateInletOutlet(dbP_, phiBnd_);',
         title="pEqn's fvMatrix constructor: p's updateCoeffs at the pressure assembly",
         serves='update stage: pressure assembly. freestreamPressure, totalPressure, hydrostatic, pressure family state, '
                'outletMachNumber, p tables, fixedMean p, coded/expr p, mapped start p, fan jump, inletOutlet p'),
    dict(name='stage_peqn_pass_updates', scope='fn', within=PRS, block=NONORTH,
         first='// fixedMean again, on the cells the last pass solved', last='updateOutletMachP(1);',
         title="each later non-orthogonal pass's pEqn constructor: fixedMean, coded/expr and outletMachNumber on p again",
         serves='update stage: pressure assembly, the non-orthogonal passes after the first (fixedMean, coded/expr p, '
                'outletMachNumberPressure)'),
    dict(name='stage_p_solve_evaluate', scope='fn', within=PRS, block=NONORTH,
         first='releaseHeldStart(1);', last='codedEvaluate(1);',
         title="the pressure solve's p.correctBoundaryConditions(): a held p face released, coded p evaluated",
         serves='update stage: evaluate after each pressure solve (held start on p, coded p)'),
    dict(name='stage_p_relax', scope='fn', within=PRS,
         first="// The last pass's solve ended in p.correctBoundaryConditions(), so p's freestream faces hold the blend",
         last='cudaCheck(cudaGetLastError(), "fixedFluxPressure relaxed boundary");',
         title="p.relax() and its boundary: the relaxed patch values, p's evaluate after it",
         serves='update stage: p.relax() (freestream, totalPressure, fixedMean, hydrostatic, p tables, '
                'fixedFluxPressure)'),
    dict(name='stage_u_correct', scope='fn', within=PRS,
         first='evaluateSwirlPressure();', last='if (compressible_ && ofUpdatePoints_ && !flowRateAssemblyOnly)',
         title="pEqn.H's U.correctBoundaryConditions(): every U patch's evaluate after the correction",
         serves='update stage: U evaluate after the pressure correction (swirl, mapped, wedge, maxwellSlip, '
                'supersonic, symmetry, advective, permeable, pressure-flux, coded, swirlFlowRate, scaledProfile, '
                'fixedMean U, fixedShearStress, PID, fluxCorrected, freestream, inletOutlet, PIOV, flowRateInlet)'),
    dict(name='stage_simple_update_points', scope='fn', within='DeviceSimpleResidual DeviceSimpleSolver::step()',
         first="// simpleFoam's boundary updates at OpenFOAM's points", last='enterOpenFoamUpdatePoints();',
         title="simpleFoam's step takes OpenFOAM's update points",
         serves='update points (step)'),
    dict(name='bc_update_points', scope='ns',
         first='std::vector<label> DeviceSimpleSolver::ioFreshAtConstruction(',
         last='void DeviceSimpleSolver::enterOpenFoamUpdatePoints()',
         title="the switch to OpenFOAM's update points, and the inletOutlet faces fresh at construction",
         serves='update points (which stage runs which update); inletOutlet stored values at the start'),
    dict(name='bc_random_inlets', scope='ns',
         first='void DeviceSimpleSolver::updateDfmInlets()', last='void DeviceSimpleSolver::updateDfmInlets()',
         title="the digital-filter, DFSEM and turbulentInlet inlets' per-step value",
         serves='per-step inlet updates: turbulentDigitalFilterInlet, turbulentDFSEMInlet, turbulentInlet'),
    dict(name='bc_mapped', scope='ns',
         first='DeviceSimpleSolver::MappedInlet DeviceSimpleSolver::mappedInletOf(',
         last='std::vector<label> DeviceSimpleSolver::nearestPatchFaces(',
         title='the mapped family on U',
         serves='mapped inlets: mapped, mappedFlowRate, outletMappedUniformInlet, timeVaryingMappedFixedValue, '
                'mappedMixed, the internal-value kinds; patch reductions (setAverage, flow rate)'),
    dict(name='bc_advective_ddt_scheme', scope='ns',
         first='void DeviceSimpleSolver::setAdvectiveDdtScheme(const std::string& entry)',
         last='void DeviceSimpleSolver::setAdvectiveDdtScheme(const std::string& entry)',
         title="advective's ddt scheme",
         serves='advective (its ddt scheme entry)'),
    dict(name='bc_flux_driven_u', scope='ns',
         first='void DeviceSimpleSolver::updatePermeableU()', last='void DeviceSimpleSolver::updateScaledProfileU()',
         title='the flux-driven U patches: permeable, pressure-driven inlets, swirlFlowRate (mass), scaled profiles',
         serves='permeableAlphaPressureInletOutletVelocity, pressureInletVelocity family, swirlFlowRateInletVelocity, '
                'flowRateOutletVelocity/scaled profile: patch reductions'),
    dict(name='bc_generic_updates_setup', scope='ns',
         first='void DeviceSimpleSolver::setGenericUpdates(', last='void DeviceSimpleSolver::setGenericUpdates(',
         title="set-up of the generic updates: fixedMean, fixedMeanOutletInlet, copiedFixedValue, directionMixed",
         serves='fixedMean, fixedMeanOutletInlet, copiedFixedValue, directionMixed: set-up and refusals'),
    dict(name='bc_u_patch_updates', scope='ns',
         first='void DeviceSimpleSolver::fluxCorrectedSnGradValuesU(DeviceBuffer<scalar>* ub)',
         last='void DeviceSimpleSolver::updateFluxCorrectedU()',
         title="U's generic updates: fixedMean, copiedFixedValue (k), fixedShearStress, fluxCorrectedVelocity",
         serves='fixedMean U (patch reduction), copiedFixedValue, fixedShearStress, fluxCorrectedVelocity'),
    dict(name='bc_pid_control_u', scope='ns',
         first='void DeviceSimpleSolver::setPidControlU(', last='void DeviceSimpleSolver::updatePIDControlU()',
         title='pressurePIDControlInletVelocity',
         serves='pressurePIDControlInletVelocity: set-up, updateCoeffs (patch reductions)'),
    dict(name='bc_active_baffles', scope='ns',
         first='void DeviceSimpleSolver::setActiveBaffles(', last='void DeviceSimpleSolver::updateActiveBaffles()',
         title='activeBaffleVelocity and activePressureForceBaffleVelocity',
         serves='active baffles: set-up, updateCoeffs (patch reductions)'),
    dict(name='bc_u_patch_state', scope='ns',
         first='DeviceSimpleSolver::UPatchStateEntries(int precision) const',
         last='void DeviceSimpleSolver::updateAdvective()',
         title="U's patch state written with the field; advective's updateCoeffs",
         serves='patch state entries (restart), advective (stored mixed)'),
    dict(name='bc_wall_lowre_rough', scope='ns',
         first='void DeviceSimpleSolver::setKLowReWallY(', last='void DeviceSimpleSolver::applyNutkRoughWall(',
         title='kLowReWallFunction and nutkRoughWallFunction',
         serves='wall functions: kLowReWallFunction (k), nutkRoughWallFunction (nut)'),
    dict(name='bc_energy_held_start', scope='ns',
         first='void DeviceSimpleSolver::holdEnergyStart(', last='void DeviceSimpleSolver::setHeldEnergyFresh(label fresh)',
         title="the energy's held start",
         serves='start-from-value patches on the energy'),
    dict(name='bc_alphat_thermal', scope='ns',
         first='void DeviceSimpleSolver::setAlphatPrt(const std::vector<scalar>& prtFace)',
         last='void DeviceSimpleSolver::alphaEffThermalPatches(DeviceBuffer<scalar>& alphaEffBnd) const',
         title="alphat's thermal conditions (alphatJayatilleke, alphatWallFunction and the rest)",
         serves='wall functions on alphat'),
    dict(name='bc_thermal_patches', scope='ns', outer=True,
         first='class DefaultPathTExprContext : public PatchExprContext', last='void DeviceSimpleSolver::holdFixedRho()',
         title="T's patches: expressions, tables, the thermal conditions, fixed rho",
         serves='energy patches: externalWallHeatFlux, convectiveHeatTransfer, coupled baffles, T expressions/tables, '
                'fixed rho'),
    dict(name='bc_maxwell_slip', scope='ns',
         first='void DeviceSimpleSolver::setMaxwellSlip(std::vector<MaxwellSlipPatch> patches)',
         last='std::vector<vector> DeviceSimpleSolver::UPatchValuesNow() const',
         title='maxwellSlipU (and the slip patches\' values now)',
         serves='maxwellSlipU (stored mixed values), smoluchowski partner'),
    dict(name='bc_outlet_mach_supersonic', scope='ns',
         first='void DeviceSimpleSolver::updateOutletMachP(int stage)',
         last='void DeviceSimpleSolver::updateSupersonicFreestreamU(const DeviceBuffer<scalar>& pb)',
         title='outletMachNumberPressure and supersonicFreestream',
         serves='pressure family (outletMachNumberPressure), supersonicFreestream U (stored mixed)'),
    dict(name='bc_energy_patch_updates', scope='ns',
         first='void DeviceSimpleSolver::setTHeatAddition(const std::vector<THeatAdditionPatch>& patches)',
         last='void DeviceSimpleSolver::evaluateTExpressions()',
         title="T's per-step updates: heat addition, fixed patch T, expressions",
         serves='energy patch updates at the EEqn construction'),
    # --- rhoSimpleStep: the energy and the pressure limit ------------------------------------------------------------
    dict(name='stage_rho_update_points', scope='fn', within=RHO,
         first="// rhoSimpleFoam's boundary updates at OpenFOAM's points", last='if (!rhoLegacyPoints)',
         title="rhoSimpleFoam's step takes OpenFOAM's update points",
         serves='update points (rhoSimpleStep)'),
    dict(name='stage_rho_thermo_boundary', scope='fn', within=RHO,
         first='// Boundary rho and mu for this iteration.',
         last='deviceCopy(nuBndConst_, muBnd_);',
         title="rhoSimpleFoam's patch thermo for the iteration: T_b, mu_b and nu_w, an inletOutlet T held",
         serves='update stage: the iteration\'s thermo boundary (T_b, mu_b, nu_w; inletOutlet T held)'),
    dict(name='stage_eeqn_updates', scope='fn', within=RHO,
         first='// alphaEff on the PATCHES, so the alphatWallFunction actually reaches the wall heat flux.',
         last='// T on its inletOutlet faces as this EEqn\'s assembly evaluates it',
         title="EEqn's fvMatrix constructor: alphaEff on the patches, the thermal conditions, inletOutlet T",
         serves='update stage: energy assembly (alphat thermal, thermal patches, inletOutlet T)'),
    dict(name='stage_rho_thermo_correct_boundary', scope='fn', within=RHO,
         first="// ...and its patches: T_b from the solved energy, an inletOutlet face's held",
         last='deviceThermoRhoBoundaryFromValues(pbHeld, TBnd_, tc_, rhoBndEEqn_);',
         title="thermo.correct()'s patches after the energy solve: T_b, an inletOutlet T held, heRhoThermo's rho_b",
         serves='update stage: thermo.correct() after EEqn (T_b, inletOutlet T, rho_b)'),
    dict(name='stage_rho_p_limit_evaluate', scope='fn', within=RHO,
         first="// pEqn.H:102-105, `if (pLimited || closedVolume) p.correctBoundaryConditions();`",
         last='if ((rc_.limitMaxP || rc_.limitMinP) && ofUpdatePoints_ && !pLimitNoEval && !fsRelaxedKept && freestreamStored())',
         title="pressureControl's limit and p.correctBoundaryConditions() after it",
         serves='update stage: p evaluate after pressureControl::limit (totalPressure, fan, swirl, coded/expr, '
                'fixedMean, freestream)'),
    dict(name='stage_rho_relax_boundary', scope='fn', within=RHO,
         first='// ...and the BOUNDARY half of the same field, with the same factor.',
         last='// a fixedRho patch keeps its value through both (holdFixedRho)',
         title="rho.relax()'s boundary half: T_b, rho_b relaxed, fixedRho held",
         serves='update stage: rho = thermo.rho(); rho.relax() on the patches (inletOutlet T, fixedRho)'),
    dict(name='stage_rho_turbulence', scope='fn', within=RHO,
         first="// What kEpsilon|kOmegaSST::correct() reads at the patches",
         last="// correctNut's alphat_.correctBoundaryConditions() on alphat's thermal conditions, after the patch nut",
         title="rhoSimpleFoam's turbulence correction: its patch inputs, correctNut's patch nut, alphat's thermal update",
         serves='update stage: turbulence->correct() and correctNut on rhoSimpleFoam (mu_b, nu_w; alphat thermal)'),
    # --- jump pairs and swirl fans ------------------------------------------------------------------------------------
    dict(name='bc_jump_pairs', scope='ns',
         first='void DeviceSimpleSolver::setAmiJumpPair(', last='bool DeviceSimpleSolver::applyFanJump()',
         title="the jump pairs' jump (fan, fixedJump, uniformJump, porousBafflePressure, the AMI jumps)",
         serves='jump families on p: computeFanJump (patch reductions over the fan), rho on the pair, start pressure'),
    dict(name='bc_patch_write_values', scope='ns',
         first='DeviceSimpleSolver::fixedFluxPressureGradients(', last='DeviceSimpleSolver::fanPatchValues(',
         title="the patch values written with p: fixedFluxPressure's gradient, the fans' jump",
         serves='write-out of patch state (fixedFluxPressure gradient, fan jump)'),
    dict(name='bc_les_nut_patches', scope='ns',
         first='void DeviceSimpleSolver::lesCalculatedNut(', last='void DeviceSimpleSolver::lesCalculatedNut(',
         title="the LES closures' calculated nut patches",
         serves='calculated nut on the LES closures'),
    dict(name='bc_swirl_fan', scope='ns',
         first='void DeviceSimpleSolver::uploadSwirlJump()', last='DeviceSimpleSolver::swirlWriteEntries(int precision) const',
         title='swirlFanVelocity',
         serves='swirlFanVelocity: jump, pair rho, start pressure, written state (patch geometry)'),
]


class SplitError(Exception):
    pass


# ---------------------------------------------------------------------------------------------------------------------
# scanning: comments and literals blanked, braces matched
# ---------------------------------------------------------------------------------------------------------------------
POSITION_TOKENS = ('__LINE__', '__FILE__', '__FILE_NAME__', '__BASE_FILE__', '__INCLUDE_LEVEL__', '__COUNTER__')


def blank(src):
    """(src with comments and literals replaced by spaces, newlines kept; [(start, end)] of multi-line ones)"""
    out = []
    spans = []
    n = len(src)
    i = 0
    while i < n:
        c = src[i]
        if c == '/' and src.startswith('//', i):
            j = src.find('\n', i)
            j = n if j < 0 else j
            out.append(' ' * (j - i))
            i = j
            continue
        if c == '/' and src.startswith('/*', i):
            j = src.find('*/', i + 2)
            if j < 0:
                raise SplitError('unterminated block comment at offset %d' % i)
            j += 2
            out.append(''.join('\n' if ch == '\n' else ' ' for ch in src[i:j]))
            spans.append((i, j))
            i = j
            continue
        if c == '"' and i > 0 and src[i - 1] == 'R' and (i < 2 or not (src[i - 2].isalnum() or src[i - 2] == '_')):
            k = src.find('(', i)
            delim = src[i + 1:k]
            j = src.find(')' + delim + '"', k)
            if k < 0 or j < 0:
                raise SplitError('unterminated raw string at offset %d' % i)
            j += len(delim) + 2
            out.append(''.join('\n' if ch == '\n' else ' ' for ch in src[i:j]))
            spans.append((i, j))
            i = j
            continue
        # a ' between two alphanumerics is a digit separator (1'000), not a character literal
        if c == '"' or (c == "'" and not (i > 0 and src[i - 1].isalnum() and src[i + 1:i + 2].isalnum())):
            j = i + 1
            while j < n and src[j] != c:
                if src[j] == '\\':
                    j += 1
                elif src[j] == '\n':
                    raise SplitError('newline inside a literal at offset %d' % i)
                j += 1
            j += 1
            out.append(' ' * (j - i))
            i = j
            continue
        out.append(c)
        i += 1
    return ''.join(out), spans


class Source:
    def __init__(self, text):
        self.text = text
        self.lines = text.split('\n')
        self.clean, spans = blank(text)
        self.cleanLines = self.clean.split('\n')
        self.starts = [0]
        for k, ch in enumerate(text):
            if ch == '\n':
                self.starts.append(k + 1)
        # a line boundary inside a multi-line comment or literal must not be cut
        self.cutInside = set()
        for a, b in spans:
            for ln in range(self.lineOf(a) + 1, self.lineOf(b - 1) + 1):
                self.cutInside.add(ln)
        self.match = {}
        self.parent = {}           # brace offset -> enclosing brace offset (None at file scope)
        self.isNamespace = {}
        stack = []
        for k, ch in enumerate(self.clean):
            if ch == '{':
                self.isNamespace[k] = bool(re.search(r'\bnamespace(\s+\w+)?\s*$', self.clean[max(0, k - 200):k]))
                self.parent[k] = stack[-1] if stack else None
                stack.append(k)
            elif ch == '}':
                if not stack:
                    raise SplitError('unbalanced } at line %d' % (self.lineOf(k) + 1))
                self.match[stack.pop()] = k
        if stack:
            raise SplitError('unbalanced {: %d left open' % len(stack))
        self.braces = sorted(self.match)

    def lineOf(self, offset):
        lo, hi = 0, len(self.starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.starts[mid] <= offset:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def enclosing(self, offset):
        """The innermost brace whose block holds `offset` (None at file scope)."""
        best = None
        for b in self.braces:
            if b > offset:
                break
            if self.match[b] > offset:
                best = b
        return best

    def anchorLine(self, anchor, lo, hi, what):
        hits = [ln for ln in range(lo, hi) if anchor in self.lines[ln]]
        if not hits:
            raise SplitError('%s: anchor not found: %r' % (what, anchor))
        if len(hits) > 1:
            raise SplitError('%s: anchor on %d lines (%s): %r'
                             % (what, len(hits), ', '.join(str(h + 1) for h in hits[:8]), anchor))
        return hits[0]

    def functionBody(self, anchor, lo=0, hi=None, what='function'):
        """The `{` of the body whose head line holds `anchor` (unique within lines lo..hi): a function's, or a block's."""
        ln = self.anchorLine(anchor, lo, len(self.lines) if hi is None else hi, what)
        k = self.starts[ln]
        paren = 0
        while k < len(self.clean):
            ch = self.clean[k]
            if ch in '([':
                paren += 1
            elif ch in ')]':
                paren -= 1
            elif ch == ';' and paren == 0:
                raise SplitError('%s %r: a statement, not a body' % (what, anchor))
            elif ch == '{' and paren == 0:
                return k
            k += 1
        raise SplitError('%s %r: no body' % (what, anchor))

    def itemEnd(self, k):
        """Offset of the last character of the statement or definition that starts at offset `k`."""
        n = len(self.clean)
        paren = brace = 0
        first = re.match(r'\w+', self.clean[k:k + 32])
        isDo = bool(first) and first.group(0) == 'do'
        i = k
        while i < n:
            ch = self.clean[i]
            end = None
            if ch in '([':
                paren += 1
            elif ch in ')]':
                paren -= 1
                if paren < 0:
                    raise SplitError('line %d: an item closes a parenthesis it did not open' % (self.lineOf(i) + 1))
            elif ch == '{':
                brace += 1
            elif ch == '}':
                brace -= 1
                if brace < 0:
                    raise SplitError('line %d: an item closes a brace it did not open' % (self.lineOf(i) + 1))
                if brace == 0 and paren == 0:
                    end = i
            elif ch == ';' and brace == 0 and paren == 0:
                end = i
            if end is not None:
                m = re.match(r'\s*(\w+|\S)?', self.clean[end + 1:end + 200])
                nxt = m.group(1) if m else None
                if nxt in ('else', 'catch') or (isDo and ch == '}' and nxt == 'while'):
                    i = end + 1
                    continue
                if ch == '}':
                    if nxt == ';':
                        return end + 1 + self.clean[end + 1:].index(';')
                    if nxt is not None and not (nxt[0].isalnum() or nxt[0] in '_}{~#'):
                        i = end + 1          # `T{...} * x`: the braces were an expression's
                        continue
                return end
            i += 1
        raise SplitError('line %d: an item does not end' % (self.lineOf(k) + 1))

    def items(self, brace):
        """[(comment line, head line, end line, head offset, end offset)] of the items in the block `brace` opens."""
        out = []
        pos = brace + 1
        close = self.match[brace]
        nonspace = re.compile(r'\S')
        while True:
            m = nonspace.search(self.clean, pos, close)
            if not m:
                break
            head = m.start()
            end = self.itemEnd(head)
            if end >= close:
                raise SplitError('line %d: an item runs past its block' % (self.lineOf(head) + 1))
            hl = self.lineOf(head)
            cl = hl
            while cl > 0 and self.lines[cl - 1].strip().startswith('//') and not self.cleanLines[cl - 1].strip():
                cl -= 1
            out.append((cl, hl, self.lineOf(end), head, end))
            pos = end + 1
        return out


KEYWORDS = {'if', 'for', 'while', 'return', 'switch', 'do', 'else', 'throw', 'delete', 'case', 'goto', 'break',
            'continue', 'using', 'typedef', 'try', 'catch', 'new', 'static_assert'}
DECLARATION = re.compile(r'\s*(?:(?:static|const|constexpr|thread_local)\s+)*[\w:]+(?:<[^;{}()]*?>)?(?:\s*[*&]+\s*|\s+)'
                         r'(?:const\s+)?(\w+)\s*([=;({\[,])')


def declared(stmt):
    """The names a statement declares at its own level (`T a = 1, *b;` -> a, b), or [] when it is no declaration."""
    first = re.match(r'\s*(\w+)', stmt)
    d = DECLARATION.match(stmt)
    if not d or (first and first.group(1) in KEYWORDS) or d.group(1) in KEYWORDS:
        return []
    names = [d.group(1)]
    depth = 0
    rest = stmt[d.end(1):]
    for k, ch in enumerate(rest):
        if ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth -= 1
        elif ch == ',' and depth == 0:
            m = re.match(r'\s*[*&]*\s*(\w+)', rest[k + 1:])
            if m:
                names.append(m.group(1))
    return names


def locate(src, r):
    """(first line, last line, item count, where) of region `r`, 0-based and inclusive, or SplitError."""
    name = r['name']
    if r['scope'] == 'fn':
        body = src.functionBody(r['within'])
        if r.get('block'):
            fn = body
            body = src.functionBody(r['block'], src.lineOf(fn) + 1, src.lineOf(src.match[fn]), name + ' block')
            if src.match[body] > src.match[fn]:
                raise SplitError('%s: the block runs past its function' % name)
        lo, hi = src.lineOf(body) + 1, src.lineOf(src.match[body])
        where = whereOf(r)
        scopes = [body]
    else:
        lo, hi = 0, len(src.lines)
        where = whereOf(r)
        scopes = None
    fl = src.anchorLine(r['first'], lo, hi, name + ' first')
    ll = src.anchorLine(r['last'], lo, hi, name + ' last')
    if scopes is None:
        # the innermost namespace holding the first anchor's line, or the one outside it
        b = src.enclosing(src.starts[fl])
        while b is not None and not src.isNamespace[b]:
            b = src.parent[b]
        if b is None:
            raise SplitError('%s: line %d is outside every namespace' % (name, fl + 1))
        if r.get('outer'):
            b = src.parent[b]
            while b is not None and not src.isNamespace[b]:
                b = src.parent[b]
            if b is None:
                raise SplitError('%s: no namespace outside line %d\'s' % (name, fl + 1))
        scopes = [b]
    its = src.items(scopes[0])

    def holder(ln, which):
        for idx, (cl, hl, el, _, _) in enumerate(its):
            if cl <= ln <= el:
                return idx
        raise SplitError('%s: the %s anchor (line %d) is not in an item of the region\'s scope' % (name, which, ln + 1))
    i, j = holder(fl, 'first'), holder(ll, 'last')
    if j < i:
        raise SplitError('%s: the last anchor\'s item comes before the first\'s' % name)
    start = its[i][0]
    if r.get('lead'):
        ld = src.anchorLine(r['lead'], its[i][0], its[i][1] + 1, name + ' lead')
        start = ld
    end = its[j][2]
    # whole lines: nothing of another item on the first or last line
    if src.clean[src.starts[its[i][1]]:its[i][3]].strip():
        raise SplitError('%s: line %d holds code before the region\'s first item' % (name, its[i][1] + 1))
    lineEnd = src.starts[end + 1] - 1 if end + 1 < len(src.starts) else len(src.clean)
    if src.clean[its[j][4] + 1:lineEnd].strip():
        raise SplitError('%s: line %d holds code after the region\'s last item' % (name, end + 1))
    if j + 1 < len(its) and its[j + 1][1] == end:
        raise SplitError('%s: the next item starts on the region\'s last line %d' % (name, end + 1))
    for ln in (start, end + 1):
        if ln in src.cutInside:
            raise SplitError('%s: line %d starts inside a comment or literal' % (name, ln + 1))
    text = '\n'.join(src.cleanLines[start:end + 1])
    for t in POSITION_TOKENS:
        if re.search(r'\b%s\b' % t, text):
            raise SplitError('%s: the region uses %s, whose value depends on the file that holds it' % (name, t))
    if re.search(r'\bassert\s*\(', text):
        raise SplitError('%s: the region calls assert(), whose message names its file and line' % name)
    if any(src.lines[k].lstrip().startswith('#') for k in range(start, end + 1)):
        raise SplitError('%s: the region holds a preprocessor directive' % name)
    # inside a function: the names the region declares that the function reads after it
    exports = []
    if r['scope'] == 'fn':
        after = src.clean[src.starts[end + 1]:src.match[scopes[0]]]
        for _, _, _, h, e in its[i:j + 1]:
            exports += [n for n in declared(src.clean[h:e + 1])
                        if n not in exports and re.search(r'\b%s\b' % re.escape(n), after)]
    return start, end, j - i + 1, where, exports


def whereOf(r):
    if r['scope'] == 'fn':
        where = 'inside ' + re.search(r'([\w:~]+)\s*\(', r['within']).group(1)
        return where + (', in the block of `%s`' % r['block'] if r.get('block') else '')
    return 'at namespace scope'


HEADER_END = ('// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py '
              'made it.')


def header(r):
    """The fragment's first lines: its title, where it is included, what it declares that the function reads after
    it, wrapped to 120; HEADER_END last."""
    lines = textwrap.wrap(r['title'], 117, initial_indent='// ', subsequent_indent='// ', break_on_hyphens=False)
    lines.extend(textwrap.wrap('In place in device_simple_foam.cu, %s.' % r['where'], 117, initial_indent='// ',
                               subsequent_indent='// ', break_on_hyphens=False))
    if r['exports']:
        e = r['exports']
        names = ', '.join(e[:-1]) + ' and ' + e[-1] if len(e) > 1 else e[0]
        lines.extend(textwrap.wrap('It declares %s, which the %s reads after it.'
                                   % (names, 'block' if r.get('block') else 'function'), 117,
                                   initial_indent='// ', subsequent_indent='// ', break_on_hyphens=False))
    lines.append(HEADER_END)
    return '\n'.join(lines) + '\n'


def plan(text):
    """The regions located in the monolithic `text`, in source order, overlaps refused."""
    if HEADER_END in text.split('\n'):
        raise SplitError('the monolithic text holds the fragment header line; it is not the monolithic file')
    src = Source(text)
    names = set()
    out = []
    for r in REGIONS:
        if r['name'] in names:
            raise SplitError('region name %s twice' % r['name'])
        names.add(r['name'])
        s, e, n, where, exports = locate(src, r)
        out.append(dict(r, start=s, end=e, items=n, where=where, exports=exports))
    out.sort(key=lambda x: x['start'])
    for a, b in zip(out, out[1:]):
        if b['start'] <= a['end']:
            raise SplitError('regions %s (lines %d-%d) and %s (lines %d-%d) overlap'
                             % (a['name'], a['start'] + 1, a['end'] + 1, b['name'], b['start'] + 1, b['end'] + 1))
    return src, out


def split(text):
    """(main text, {fragment name: fragment text}, plan)"""
    src, regions = plan(text)
    lines = src.lines          # text ends with '\n', so the last element is ''
    main = []
    frags = {}
    pos = 0
    for r in regions:
        main.extend(lines[pos:r['start']])
        firstCode = next(lines[k] for k in range(r['start'], r['end'] + 1)
                         if not lines[k].strip().startswith('//'))
        indent = firstCode[:len(firstCode) - len(firstCode.lstrip())]
        main.append('%s#include "%s/%s%s"' % (indent, FRAGDIR, r['name'], EXT))
        frags[r['name']] = header(r) + '\n'.join(lines[r['start']:r['end'] + 1]) + '\n'
        pos = r['end'] + 1
    main.extend(lines[pos:])
    return '\n'.join(main), frags, regions


def join(mainText, readFragment):
    """The monolithic text: every fragment include replaced by the fragment's region (its header, the lines through
    HEADER_END, removed). The region table is not read: what the fragments hold now is what is joined."""
    seen = set()
    out = []
    for line in mainText.split('\n'):
        m = INCLUDE.match(line)
        if not m:
            out.append(line)
            continue
        name = m.group('name')
        if name in seen:
            raise SplitError('%s: included twice' % name)
        seen.add(name)
        frag = readFragment(name).split('\n')
        if HEADER_END not in frag:
            raise SplitError('%s: no header line %r; join cannot tell the region from it' % (name, HEADER_END))
        if frag[-1] != '':
            raise SplitError('%s: does not end with a newline' % name)
        out.extend(frag[frag.index(HEADER_END) + 1:-1])
    return '\n'.join(out)


def git(repo, *args):
    return subprocess.run(['git', '-C', repo] + list(args), check=True, stdout=subprocess.PIPE).stdout.decode()


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--repo', default=os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
    ap.add_argument('--from-rev', help='take the monolithic file from this git revision')
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--map', action='store_true', help='print the region map')
    mode.add_argument('--write', action='store_true', help='write the split into the working tree')
    mode.add_argument('--join', action='store_true', help='print (or --out) the joined monolithic text')
    mode.add_argument('--verify', metavar='REV', help="join the working tree and compare with REV's file")
    ap.add_argument('--out', help='with --join: write here instead of stdout')
    a = ap.parse_args(argv)

    path = os.path.join(a.repo, SOURCE)
    fragdir = os.path.join(os.path.dirname(path), FRAGDIR)

    def readFragment(name):
        p = os.path.join(fragdir, name + EXT)
        if not os.path.exists(p):
            raise SplitError('%s is included but %s does not exist' % (name, p))
        with open(p, newline='') as f:
            return f.read()

    def working():
        with open(path, newline='') as f:
            t = f.read()
        if any(INCLUDE.match(l) for l in t.split('\n')):
            return join(t, readFragment), True
        return t, False

    try:
        if a.join or a.verify:
            text, wasSplit = working()
            if not wasSplit:
                raise SplitError('%s is not split' % SOURCE)
            if a.join:
                if a.out:
                    with open(a.out, 'w', newline='') as f:
                        f.write(text)
                else:
                    sys.stdout.write(text)
                return 0
            ref = git(a.repo, 'show', '%s:%s' % (a.verify, SOURCE))
            if text != ref:
                rl, tl = ref.split('\n'), text.split('\n')
                k = next((i for i in range(min(len(rl), len(tl))) if rl[i] != tl[i]), min(len(rl), len(tl)))
                print('DIFFERENT: the joined working tree and %s:%s part at line %d' % (a.verify, SOURCE, k + 1))
                return 1
            print('IDENTICAL: the joined working tree is %s:%s byte for byte (%d bytes, %d fragments)'
                  % (a.verify, SOURCE, len(ref), sum(1 for l in open(path) if INCLUDE.match(l))))
            return 0

        if a.from_rev:
            text = git(a.repo, 'show', '%s:%s' % (a.from_rev, SOURCE))
            wasSplit = False
        else:
            text, wasSplit = working()
        mainText, frags, regions = split(text)
        if join(mainText, lambda n: frags[n]) != text:
            raise SplitError('internal: the split does not join back to its input')

        if a.map:
            total = len(text.split('\n')) - 1
            moved = sum(r['end'] - r['start'] + 1 for r in regions)
            print('# %s: %d lines, %d regions, %d lines moved, %d stay'
                  % (SOURCE, total, len(regions), moved, total - moved))
            print('# fragment\tmonolithic lines\tlines\titems\twhere\ttitle\tserves\tdeclares, read after it')
            for r in regions:
                print('%s%s\t%d-%d\t%d\t%d\t%s\t%s\t%s\t%s' % (r['name'], EXT, r['start'] + 1, r['end'] + 1,
                                                           r['end'] - r['start'] + 1, r['items'], r['where'],
                                                           r['title'], r['serves'], ' '.join(r['exports']) or '-'))
            return 0

        # --write
        if wasSplit and not a.from_rev:
            raise SplitError('%s is already split; give --from-rev REV to split REV\'s monolithic file again' % SOURCE)
        os.makedirs(fragdir, exist_ok=True)
        known = {r['name'] + EXT for r in REGIONS}
        stray = sorted(f for f in os.listdir(fragdir) if f not in known)
        if stray:
            raise SplitError('%s holds files the region map does not name: %s' % (fragdir, ', '.join(stray)))
        for name, body in sorted(frags.items()):
            with open(os.path.join(fragdir, name + EXT), 'w', newline='') as f:
                f.write(body)
        with open(path, 'w', newline='') as f:
            f.write(mainText)
        print('wrote %s (%d lines) and %d fragments in %s'
              % (SOURCE, len(mainText.split('\n')) - 1, len(frags), os.path.relpath(fragdir, a.repo)))
        return 0
    except SplitError as e:
        print('split_device_simple_foam: REFUSED: %s' % e, file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
