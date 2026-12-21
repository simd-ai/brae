# Boundary conditions

This page lists every boundary-condition type that OpenFOAM v2412 offers the five public solvers, one row per solver
and type: 789 rows. Each row has a status, the tests that back it, and the variants it supports. A form brae does not
support stops at start-up and names itself.

Most rows are held by a registered test `bc_row_<solver>_<condition>` (tests/bc_rows/row_gate.py). It puts the
condition on a small 2-D channel and runs it through `brae -case`, the default path, against serial OpenFOAM v2412,
every linear system solved tight in both codes. Every field and every patch's written values must agree within a
relative L2 bound, 1e-8 unless the row says why not. OpenFOAM's own run of the nearest plausible wrong form of the
condition is the control, and a condition that keeps state is also stopped and restarted. A condition the stock
tutorials use is held by its tutorial and feature gates as well. "and N more" in the Tests column counts the tests not
named; `ctest -N -R bc_row_<solver>_<condition>` lists a row's `bc_row_` tests.

## Counts

| Solver | Inventory | Approved scope | Point motion, excluded | Validated | Partial | Outside the scope: validated | Outside the scope: implemented | Outside the scope: excluded |
|---|---|---|---|---|---|---|---|---|
| simpleFoam | 148 | 119 | 0 | 117 | 2 | 0 | 0 | 29 |
| pimpleFoam | 150 | 127 | 2 | 123 | 2 | 2 | 8 | 13 |
| rhoSimpleFoam | 157 | 139 | 0 | 138 | 1 | 3 | 0 | 15 |
| interFoam | 163 | 151 | 5 | 146 | 0 | 0 | 2 | 10 |
| rhoCentralFoam | 171 | 141 | 2 | 133 | 6 | 0 | 0 | 30 |
| **All five** | 789 | 677 | 9 | 657 | 11 | 5 | 10 | 97 |

The approved scope is 677 rows. Nine of them are point-motion conditions, excluded below, which leaves 668: 657
validated and 11 partial. Outside the scope, 5 more rows are validated and 10 are implemented without an OpenFOAM
comparison. The other 97 are excluded, by reason:

| Solver | Unported model | Unported component | Does not apply | Parallel-only |
|---|---|---|---|---|
| simpleFoam | 19 | 7 | 1 | 2 |
| pimpleFoam | 3 | 7 | 1 | 2 |
| rhoSimpleFoam | 4 | 6 | 3 | 2 |
| interFoam | 2 | 5 | 1 | 2 |
| rhoCentralFoam | 17 | 6 | 5 | 2 |
| **All five** | 45 | 31 | 11 | 10 |

## What a status means

- **validated**: the row's comparison against OpenFOAM v2412 ran and passed. Each variant in the scope (an entry that
  changes what the condition does) is compared on an arm of its own; a variant OpenFOAM cannot run, or one it reads and
  never uses, has none. On 13 rows a variant needs a model brae does not port: the row's notes name it, and it is
  excluded, not counted.
- **partial**: part of the condition runs and is compared; the rest is refused by name, or has no passing comparison
  yet. The notes say which.
- **implemented**: the condition is reachable from the solver's run, with no OpenFOAM comparison yet. Not counted as
  validated.
- **excluded**: not run, and never counted as validated. The reasons:
  - *point motion* (9 rows, in the scope). `exprValue` and `value` on pimpleFoam, interFoam and rhoCentralFoam, and
    `edgeSlipDisplacement` and `pointAttraction` on interFoam: OpenFOAM v2412 stops on each under an fv motion solver
    (fvMotionSolverTemplates.C:36-67 hands the cell motion field the point condition's type, which fvPatchField::New
    does not know), so there is no OpenFOAM run to compare with. `lumpedPointDisplacement` on interFoam: OpenFOAM runs
    it with `libs (lumpedPointMotion)`, and its lumpedPointMovement model, coupled to an external structural code, is
    not ported. brae refuses all nine by name (tests/bc_rows/red.txt).
  - *unported model* (45). The condition's field exists only under a model or motion solver brae does not run in that
    solver: the point-motion conditions on simpleFoam, which runs no motion solver; the point-displacement conditions
    on rhoCentralFoam, which runs velocity motion solvers only; the velocity-motion conditions on interFoam; the
    edgeMesh and lumpedPointMovement conditions on pimpleFoam; the radiation models other than P1 on rhoSimpleFoam; and
    the epsilon closures on rhoCentralFoam.
  - *unported component* (31). brae does not port the condition or the component it belongs to: the adjoint
    conditions, external coupling, the film and shell conditions, and finite-area free-surface tracking.
  - *does not apply* (11). A type OpenFOAM's own code creates (`cellMotion`, `fixedEnergy`, `gradientEnergy`,
    `mixedEnergy`), or one OpenFOAM v2412 does not accept in that solver (`fixedRho` on rhoCentralFoam).
  - *parallel-only* (10). `processor` and `processorCyclic`, which exist only in a decomposed case. These solvers run a
    case undecomposed.

## Partial rows

| Solver | Condition | What runs and is compared | What is refused or open |
|---|---|---|---|
| simpleFoam, pimpleFoam | `cyclic` | its own row | a U `smoothSolver` runs OpenFOAM's Gauss-Seidel sweep across the pair, the sweep it shares with `cyclicAMI`, which has no passing comparison on a non-conforming cyclicAMI yet |
| simpleFoam, pimpleFoam, rhoSimpleFoam | `cyclicAMI` | its own rows, a rotational pair included | a U `smoothSolver` across a non-conforming cyclicAMI has no passing comparison yet |
| rhoCentralFoam | `fixedJump`, `uniformJump`, `porousBafflePressure` | the jump on T across a cyclic | on p or U refused by name |
| rhoCentralFoam | `fixedJumpAMI`, `uniformJumpAMI` | the jump on T across a cyclicAMI | on p or U refused by name |
| rhoCentralFoam | `fan` | the jump on T across a cyclic, and on p across a cyclic where `swirlFanVelocity` reads it | on U refused by name |

rhoCentralFoam builds p from rho and psi and interpolates rho, rhoU, rPsi and e, so a jump on p or U would not reach its
fluxes (src/applications/solvers/rhoCentralFoam/rhoCentralControls.cu, refusedSharedType).

## Refused by name within the validated conditions

These run in OpenFOAM but are not ported, so brae stops at start-up and names them instead of running them:

- **interFoam**: `turbulentIntensityKineticEnergyInlet` on k under kOmegaSST. On RAS/waterChannel's atmosphere both
  closures sat 6.3e-05 off OpenFOAM in k at one wall/inlet corner cell, and no stock tutorial uses the pairing. The
  inlet is supported under kEpsilon. Gate: `interfoam_refusals`.
- **pimpleFoam**: a `transportModel` other than `Newtonian` (the driver carries one constant nu). Gate: `pimple_guards`.
- **simpleFoam, pimpleFoam, rhoSimpleFoam, rhoCentralFoam**: a `cyclicPeriodicAMI` whose period is a rotation, or one
  with a `transform` of its own. A translational period runs and is compared (`bc_row_<solver>_cyclicPeriodicAMI`; on
  pimpleFoam also `pimple_periodic_ami_refusal`, on the oscillatingInletPeriodicAMI2D tutorial made static). The
  refusals are in src/OpenFOAM/meshes/interface/ami_interface.cuh and, on rhoCentralFoam, rhoCentralControls.cu; no
  test holds them yet.
- **every solver**: an AMI key (`AMIMethod`, `requireMatch`, `lowWeightCorrection`, `rotationAngle`, ...) on a
  `cyclicAMI`, `cyclicACMI` or `cyclicPeriodicAMI` at a value other than its default, refused at the mesh read
  (src/OpenFOAM/meshes/primitive_mesh.cu, refuseUnhonouredAmiKeys). Gate: `bc_row_<solver>_cyclicAMI_amiKeys`.

## simpleFoam

148 rows: 117 validated and 2 partial, all in the scope, and 29 excluded.

| Condition | Status | Tests | Supported variants and notes |
|---|---|---|---|
| `activeBaffleVelocity` | validated | `bc_row_simpleFoam_activeBaffleVelocity` |  |
| `activePressureForceBaffleVelocity` | validated | `bc_row_simpleFoam_activePressureForceBaffleVelocity` |  |
| `atmBoundaryLayerInletEpsilon` | validated | `bc_row_simpleFoam_atmBoundaryLayerInletEpsilon`, `simple_atm_boundary_layer_vs_openfoam`, `turbinesiting_cuda_vs_openfoam`, `abl_vs_openfoam` | inletOutlet on the flux sign; non-constant Function1 entries refused |
| `atmBoundaryLayerInletK` | validated | `bc_row_simpleFoam_atmBoundaryLayerInletK`, `simple_atm_boundary_layer_vs_openfoam`, `turbinesiting_cuda_vs_openfoam`, `abl_vs_openfoam`, and 1 more | inletOutlet on the flux sign; non-constant Function1 entries refused |
| `atmBoundaryLayerInletOmega` | validated | `bc_row_simpleFoam_atmBoundaryLayerInletOmega` |  |
| `atmBoundaryLayerInletVelocity` | validated | `bc_row_simpleFoam_atmBoundaryLayerInletVelocity`, `simple_atm_boundary_layer_vs_openfoam`, `turbinesiting_cuda_vs_openfoam`, `abl_vs_openfoam` | inletOutlet on the flux sign, the log-law profile as refValue; non-constant Function1 entries refused |
| `atmEpsilonWallFunction` | validated | `bc_row_simpleFoam_atmEpsilonWallFunction` and 4 more |  |
| `atmNutkWallFunction` | validated | `bc_row_simpleFoam_atmNutkWallFunction`, `simple_atm_boundary_layer_vs_openfoam`, `turbinesiting_cuda_vs_openfoam`, and 3 more | z0 per patch; one nut wall function per case |
| `atmNutUWallFunction` | validated | `bc_row_simpleFoam_atmNutUWallFunction` and 3 more |  |
| `atmNutWallFunction` | validated | `bc_row_simpleFoam_atmNutWallFunction` and 2 more |  |
| `atmOmegaWallFunction` | validated | `bc_row_simpleFoam_atmOmegaWallFunction` and 2 more |  |
| `calculated` | validated | `bc_row_simpleFoam_calculated`, `motorbike_tight_vs_openfoam`, `tutorial_squarebend`, and 1 more |  |
| `codedFixedValue` | validated | `bc_row_simpleFoam_codedFixedValue`, `coupledinterfacescheme_vs_openfoam`, and 1 more | coded p/k/epsilon would update at the momentum assembly, not at their own equation; no simpleFoam tutorial uses them |
| `codedMixed` | validated | `bc_row_simpleFoam_codedMixed` and 1 more |  |
| `copiedFixedValue` | validated | `bc_row_simpleFoam_copiedFixedValue` |  |
| `cyclic` | partial | `bc_row_simpleFoam_cyclic` | its own row passes; a U `smoothSolver` runs OpenFOAM's Gauss-Seidel sweep across the pair, the sweep it shares with `cyclicAMI`, and that sweep has no passing comparison on a non-conforming cyclicAMI yet |
| `cyclicACMI` | validated | `bc_row_simpleFoam_cyclicACMI` | an AMI key (`AMIMethod`, `requireMatch`, `lowWeightCorrection`, `rotationAngle`, ...) at a value other than its default refused by name at the mesh read |
| `cyclicAMI` | partial | `bc_row_simpleFoam_cyclicAMI` and 2 more | its own rows pass; a U `smoothSolver` across a non-conforming cyclicAMI has no passing comparison yet; a rotational pair compared (`bc_row_simpleFoam_cyclicAMI_rotational`); an AMI key (`AMIMethod`, `requireMatch`, `lowWeightCorrection`, `rotationAngle`, ...) at a value other than its default refused by name at the mesh read (`bc_row_simpleFoam_cyclicAMI_amiKeys`) |
| `cyclicPeriodicAMI` | validated | `bc_row_simpleFoam_cyclicPeriodicAMI` | a translational period; a rotational period, or a `transform` of the patch's own, refused by name; an AMI key (`AMIMethod`, `requireMatch`, `lowWeightCorrection`, `rotationAngle`, ...) at a value other than its default refused by name at the mesh read |
| `cyclicSlip` | validated | `bc_row_simpleFoam_cyclicSlip` |  |
| `cylindricalInletVelocity` | validated | `bc_row_simpleFoam_cylindricalInletVelocity` |  |
| `directionMixed` | validated | `bc_row_simpleFoam_directionMixed` and 1 more |  |
| `empty` | validated | `bc_row_simpleFoam_empty` |  |
| `epsilonWallFunction` | validated | `bc_row_simpleFoam_epsilonWallFunction`, `tutorial_turbulentflatplate_kepsilon`, `tutorial_squarebend`, and 4 more |  |
| `exprFixedValue` | validated | `bc_row_simpleFoam_exprFixedValue` |  |
| `exprMixed` | validated | `bc_row_simpleFoam_exprMixed` and 1 more |  |
| `extrapolatedCalculated` | validated | `bc_row_simpleFoam_extrapolatedCalculated` |  |
| `fan` | validated | `bc_row_simpleFoam_fan` and 3 more |  |
| `fanPressure` | validated | `bc_row_simpleFoam_fanPressure` and 4 more |  |
| `fixedFluxExtrapolatedPressure` | validated | `bc_row_simpleFoam_fixedFluxExtrapolatedPressure` |  |
| `fixedFluxPressure` | validated | `ffpi_vs_openfoam`, `simple_fixed_flux_pressure_write_vs_openfoam`, `v2_mrf_fixedfluxpressure_refusal` |  |
| `fixedGradient` | validated | `bc_row_simpleFoam_fixedGradient` |  |
| `fixedInternalValue` | validated | `bc_row_simpleFoam_fixedInternalValue` |  |
| `fixedJump` | validated | `bc_row_simpleFoam_fixedJump` |  |
| `fixedJumpAMI` | validated | `bc_row_simpleFoam_fixedJumpAMI` and 1 more |  |
| `fixedMean` | validated | `bc_row_simpleFoam_fixedMean` |  |
| `fixedMeanOutletInlet` | validated | `bc_row_simpleFoam_fixedMeanOutletInlet` |  |
| `fixedNormalInletOutletVelocity` | validated | `bc_row_simpleFoam_fixedNormalInletOutletVelocity` |  |
| `fixedNormalSlip` | validated | `bc_row_simpleFoam_fixedNormalSlip` |  |
| `fixedProfile` | validated | `bc_row_simpleFoam_fixedProfile` and 1 more |  |
| `fixedShearStress` | validated | `bc_row_simpleFoam_fixedShearStress` |  |
| `fixedValue` | validated | `bc_row_simpleFoam_fixedValue`, `default_path_simplefoam_rotatingcylinders`, `tutorial_rotatingcylinders`, and 1 more |  |
| `flowRateInletVelocity` | validated | `bc_row_simpleFoam_flowRateInletVelocity` and 3 more |  |
| `flowRateOutletVelocity` | validated | `bc_row_simpleFoam_flowRateOutletVelocity` and 1 more |  |
| `fluxCorrectedVelocity` | validated | `bc_row_simpleFoam_fluxCorrectedVelocity` |  |
| `freestream` | validated | `bc_row_simpleFoam_freestream`, `sa_gradlimit_vs_openfoam`, `airfoil2d_sa_freestream_vs_openfoam`, and 3 more | the `freestreamBC` sub-dictionary carried, a fixedValue or a timeVaryingMappedFixedValue sub-condition, and written back for restarts (`bc_row_simpleFoam_freestream_freestreamBC`, `bc_row_simpleFoam_freestream_freestreamBCtable`) |
| `freestreamPressure` | validated | `airfoil2d_sa_freestream_vs_openfoam`, `simple_freestream_stored_vs_openfoam` |  |
| `freestreamVelocity` | validated | `bc_row_simpleFoam_freestreamVelocity`, `simple_freestream_stored_vs_openfoam`, `airfoil2d_sa_freestream_vs_openfoam`, and 1 more |  |
| `inletOutlet` | validated | `hbya_inletoutlet`, `motorbike_tight_vs_openfoam`, `simple_update_points_vs_openfoam`, `tutorial_squarebend`, and 2 more | an inletOutlet without inletValue takes the patch value where OpenFOAM requires the key; no tutorial omits it |
| `kLowReWallFunction` | validated | `bc_row_simpleFoam_kLowReWallFunction` and 2 more |  |
| `kqRWallFunction` | validated | `bc_row_simpleFoam_kqRWallFunction`, `motorbike_tight_vs_openfoam`, `tutorial_squarebend` |  |
| `mapped` | validated | `bc_row_simpleFoam_mapped` and 5 more |  |
| `mappedField` | validated | `bc_row_simpleFoam_mappedField` and 1 more | the `sampleDatabase`, `sampleWorld` variants need a model brae does not port: excluded, not counted |
| `mappedFixedInternalValue` | validated | `bc_row_simpleFoam_mappedFixedInternalValue` and 2 more |  |
| `mappedFixedPushedInternalValue` | validated | `bc_row_simpleFoam_mappedFixedPushedInternalValue` and 2 more |  |
| `mappedFlowRate` | validated | `bc_row_simpleFoam_mappedFlowRate` |  |
| `mappedMixed` | validated | `bc_row_simpleFoam_mappedMixed` and 2 more |  |
| `mappedMixedField` | validated | `bc_row_simpleFoam_mappedMixedField` and 1 more | the `sampleDatabase`, `sampleWorld` variants need a model brae does not port: excluded, not counted |
| `mappedVelocityFlux` | validated | `bc_row_simpleFoam_mappedVelocityFlux` and 2 more |  |
| `matchedFlowRateOutletVelocity` | validated | `bc_row_simpleFoam_matchedFlowRateOutletVelocity` |  |
| `mixed` | validated | `airfoil2d_sa_freestream_vs_openfoam` |  |
| `movingWallVelocity` | validated | `bc_row_simpleFoam_movingWallVelocity` |  |
| `nonuniformTransformCyclic` | validated | `bc_row_simpleFoam_nonuniformTransformCyclic` |  |
| `noSlip` | validated | `bc_row_simpleFoam_noSlip`, `default_path_simplefoam_rotatingcylinders`, `tutorial_rotatingcylinders`, and 1 more |  |
| `nutkRoughWallFunction` | validated | `bc_row_simpleFoam_nutkRoughWallFunction` and 1 more |  |
| `nutkWallFunction` | validated | `bc_row_simpleFoam_nutkWallFunction`, `motorbike_tight_vs_openfoam`, `tutorial_turbulentflatplate_kepsilon`, and 3 more |  |
| `nutLowReWallFunction` | validated | `bc_row_simpleFoam_nutLowReWallFunction`, `tutorial_bump2d_spalartallmaras`, `tutorial_bump2d_komegasst` |  |
| `nutTabulatedWallFunction` | validated | `bc_row_simpleFoam_nutTabulatedWallFunction` and 1 more |  |
| `nutUBlendedWallFunction` | validated | `bc_row_simpleFoam_nutUBlendedWallFunction`, `tutorial_backwardfacingstep2d`, and 1 more |  |
| `nutURoughWallFunction` | validated | `bc_row_simpleFoam_nutURoughWallFunction` and 1 more |  |
| `nutUSpaldingWallFunction` | validated | `bc_row_simpleFoam_nutUSpaldingWallFunction_coeffs`, `tutorial_turbulentflatplate_komegasst`, `sa_gradlimit_vs_openfoam`, and 3 more | one nut wall function per case; a second refused |
| `nutUWallFunction` | validated | `bc_row_simpleFoam_nutUWallFunction` and 2 more |  |
| `omegaWallFunction` | validated | `bc_row_simpleFoam_omegaWallFunction`, `motorbike_tight_vs_openfoam`, `tutorial_turbulentflatplate_komegasst`, and 4 more |  |
| `outletInlet` | validated | `bc_row_simpleFoam_outletInlet` |  |
| `outletMappedUniformInlet` | validated | `bc_row_simpleFoam_outletMappedUniformInlet` and 1 more |  |
| `partialSlip` | validated | `bc_row_simpleFoam_partialSlip` |  |
| `permeableAlphaPressureInletOutletVelocity` | validated | `bc_row_simpleFoam_permeableAlphaPressureInletOutletVelocity` |  |
| `plenumPressure` | validated | `bc_row_simpleFoam_plenumPressure` and 1 more |  |
| `porousBafflePressure` | validated | `bc_row_simpleFoam_porousBafflePressure` and 1 more |  |
| `pressureDirectedInletOutletVelocity` | validated | `bc_row_simpleFoam_pressureDirectedInletOutletVelocity` |  |
| `pressureDirectedInletVelocity` | validated | `bc_row_simpleFoam_pressureDirectedInletVelocity` |  |
| `pressureInletOutletParSlipVelocity` | validated | `bc_row_simpleFoam_pressureInletOutletParSlipVelocity` |  |
| `pressureInletOutletVelocity` | validated | `bc_row_simpleFoam_pressureInletOutletVelocity`, `simple_piov_vs_openfoam`, `simple_v2_restart_vs_openfoam`, `simple_update_points_vs_openfoam` | `tangentialVelocity` carried and compared (the tangential arm of `bc_row_simpleFoam_pressureInletOutletVelocity`); a tilted piov not gated on simpleFoam (#91's tilted fix is gated on pimpleFoam) |
| `pressureInletUniformVelocity` | validated | `bc_row_simpleFoam_pressureInletUniformVelocity` |  |
| `pressureInletVelocity` | validated | `bc_row_simpleFoam_pressureInletVelocity` |  |
| `pressureNormalInletOutletVelocity` | validated | `bc_row_simpleFoam_pressureNormalInletOutletVelocity` |  |
| `pressurePIDControlInletVelocity` | validated | `bc_row_simpleFoam_pressurePIDControlInletVelocity` |  |
| `rotatingPressureInletOutletVelocity` | validated | `bc_row_simpleFoam_rotatingPressureInletOutletVelocity` |  |
| `rotatingTotalPressure` | validated | `bc_row_simpleFoam_rotatingTotalPressure` and 1 more |  |
| `rotatingWallVelocity` | validated | `bc_row_simpleFoam_rotatingWallVelocity` |  |
| `scaledFixedValue` | validated | `bc_row_simpleFoam_scaledFixedValue` |  |
| `slip` | validated | `bc_row_simpleFoam_slip`, `motorbike_tight_vs_openfoam`, `tutorial_turbulentflatplate_komegasst`, and 1 more |  |
| `surfaceNormalFixedValue` | validated | `bc_row_simpleFoam_surfaceNormalFixedValue_rampSine`, `simple_surface_normal_ramp_vs_openfoam`, and 1 more | refValue*nf*ramp(t) at the iteration's time; the ramp is written back for restarts |
| `swirlFanVelocity` | validated | `bc_row_simpleFoam_swirlFanVelocity` and 2 more |  |
| `swirlFlowRateInletVelocity` | validated | `bc_row_simpleFoam_swirlFlowRateInletVelocity` |  |
| `swirlInletVelocity` | validated | `bc_row_simpleFoam_swirlInletVelocity` and 2 more |  |
| `symmetry` | validated | `bc_row_simpleFoam_symmetry` |  |
| `symmetryPlane` | validated | `bc_row_simpleFoam_symmetryPlane` |  |
| `syringePressure` | validated | `bc_row_simpleFoam_syringePressure` |  |
| `timeVaryingMappedFixedValue` | validated | `bc_row_simpleFoam_timeVaryingMappedFixedValue`, `tutorial_pitzdailyexptinlet`, `tvm_planar_vs_openfoam`, and 4 more | on U, boundaryData with more than one time interpolated in the run's time (`bc_row_simpleFoam_timeVaryingMappedFixedValue`); on another field more than one boundaryData time refused by name |
| `totalPressure` | validated | `bc_row_simpleFoam_totalPressure_psi_kinematic`, `simple_v2_restart_vs_openfoam`, `simple_update_points_vs_openfoam` | p0 is a field, as in OpenFOAM: `uniform`, `nonuniform` or `$internalField`; a table, `constant` or bare p0 refused by name where OpenFOAM stops on it too (`total_pressure_p0_field_vs_openfoam`); a time-varying p0 is uniformTotalPressure's; psi named on the kinematic p is not read, as in OpenFOAM (`bc_row_simpleFoam_totalPressure_psi_kinematic`) |
| `translatingWallVelocity` | validated | `bc_row_simpleFoam_translatingWallVelocity` |  |
| `turbulentDFSEMInlet` | validated | `bc_row_simpleFoam_turbulentDFSEMInlet` |  |
| `turbulentDigitalFilterInlet` | validated | `bc_row_simpleFoam_turbulentDigitalFilterInlet` |  |
| `turbulentInlet` | validated | `bc_row_simpleFoam_turbulentInlet` |  |
| `turbulentIntensityKineticEnergyInlet` | validated | `bc_row_simpleFoam_turbulentIntensityKineticEnergyInlet`, `tutorial_squarebend`, `coupledinterfacescheme_vs_openfoam`, and 2 more |  |
| `turbulentMixingLengthDissipationRateInlet` | validated | `bc_row_simpleFoam_turbulentMixingLengthDissipationRateInlet`, `tutorial_squarebend`, `coupledinterfacescheme_vs_openfoam`, and 2 more |  |
| `turbulentMixingLengthFrequencyInlet` | validated | `bc_row_simpleFoam_turbulentMixingLengthFrequencyInlet` |  |
| `uniformDensityHydrostaticPressure` | validated | `bc_row_simpleFoam_uniformDensityHydrostaticPressure` |  |
| `uniformFixedGradient` | validated | `bc_row_simpleFoam_uniformFixedGradient` |  |
| `uniformFixedValue` | validated | `bc_row_simpleFoam_uniformFixedValue_forms`, `linearinterfacescheme_vs_openfoam`, `simplec_interface_vs_openfoam`, `coupledinterfacescheme_vs_openfoam`, and 3 more | on p, a uniformValue of time in a Function1 form (a table, a `sine`, a constant `scale`d by a polynomial) evaluated at every iteration (`bc_row_simpleFoam_uniformFixedValue_forms`, `bc_row_simpleFoam_uniformFixedValue_tableBounds`); a uniformValue that varies on U, and an `expression` uniformValue, refused by name |
| `uniformInletOutlet` | validated | `bc_row_simpleFoam_uniformInletOutlet` |  |
| `uniformJump` | validated | `bc_row_simpleFoam_uniformJump` and 1 more |  |
| `uniformJumpAMI` | validated | `bc_row_simpleFoam_uniformJumpAMI` |  |
| `uniformMixed` | validated | `bc_row_simpleFoam_uniformMixed` |  |
| `uniformNormalFixedValue` | validated | `bc_row_simpleFoam_uniformNormalFixedValue` |  |
| `uniformTotalPressure` | validated | `bc_row_simpleFoam_uniformTotalPressure` and 2 more |  |
| `wedge` | validated | `bc_row_simpleFoam_wedge` |  |
| `zeroGradient` | validated | `bc_row_simpleFoam_zeroGradient`, `default_path_simplefoam_rotatingcylinders`, `tutorial_rotatingcylinders`, and 1 more |  |

Excluded, 29:

- unported model (19): `angularOscillatingDisplacement`, `angularOscillatingVelocity`, `edgeSlipDisplacement`,
  `exprValue`, `lumpedPointDisplacement`, `oscillatingDisplacement`, `oscillatingVelocity`, `pointAttraction`,
  `sixDoFRigidBodyDisplacement`, `solidBodyMotionDisplacement`, `surfaceDisplacement`, `surfaceSlipDisplacement`,
  `timeVaryingUniformFixedValue`, `uncoupledSixDoFRigidBodyDisplacement`, `uniformInterpolatedDisplacement`, `value`,
  `waveDisplacement`, `waveMaker`, `zeroFixedValue`
- unported component (7): `adjointOutletFlux`, `adjointZeroInlet`, `externalCoupled`, `freeSurfacePressure`,
  `freeSurfaceVelocity`, `velocityFilmShell`, `vibrationShell`
- does not apply (1): `cellMotion`
- parallel-only (2): `processor`, `processorCyclic`

## pimpleFoam

150 rows: 123 validated and 2 partial in the scope; outside it, 2 validated and 8 implemented; 15 excluded.

| Condition | Status | Tests | Supported variants and notes |
|---|---|---|---|
| `acousticWaveTransmissive` | validated | `bc_row_pimpleFoam_acousticWaveTransmissive` |  |
| `activeBaffleVelocity` | validated | `bc_row_pimpleFoam_activeBaffleVelocity` |  |
| `activePressureForceBaffleVelocity` | validated | `bc_row_pimpleFoam_activePressureForceBaffleVelocity` |  |
| `advective` | validated | `pimple_advective_vs_openfoam` | advective on p refused by name (arm A6); advective on a moving mesh refused |
| `angularOscillatingDisplacement` | implemented, outside the approved scope | none | reachable through pimpleFoam's displacementLaplacian motion solver; no OpenFOAM comparison on pimpleFoam yet |
| `angularOscillatingVelocity` | validated | `bc_row_pimpleFoam_angularOscillatingVelocity` |  |
| `atmBoundaryLayerInletEpsilon` | validated | `bc_row_pimpleFoam_atmBoundaryLayerInletEpsilon` |  |
| `atmBoundaryLayerInletK` | validated | `bc_row_pimpleFoam_atmBoundaryLayerInletK` and 1 more |  |
| `atmBoundaryLayerInletOmega` | validated | `bc_row_pimpleFoam_atmBoundaryLayerInletOmega` |  |
| `atmBoundaryLayerInletVelocity` | validated | `bc_row_pimpleFoam_atmBoundaryLayerInletVelocity` |  |
| `atmEpsilonWallFunction` | validated | `bc_row_pimpleFoam_atmEpsilonWallFunction` and 4 more |  |
| `atmNutkWallFunction` | validated | `bc_row_pimpleFoam_atmNutkWallFunction` and 3 more |  |
| `atmNutUWallFunction` | validated | `bc_row_pimpleFoam_atmNutUWallFunction` and 3 more |  |
| `atmNutWallFunction` | validated | `bc_row_pimpleFoam_atmNutWallFunction` and 2 more |  |
| `atmOmegaWallFunction` | validated | `bc_row_pimpleFoam_atmOmegaWallFunction` and 2 more |  |
| `calculated` | validated | `pimple_les_patch_nut_vs_openfoam`, `pimple_tjunction_nut_vs_openfoam`, `pimple_tjunction_boundary_vs_openfoam`, and 1 more |  |
| `codedFixedValue` | validated | `bc_row_pimpleFoam_codedFixedValue` and 1 more |  |
| `codedMixed` | validated | `bc_row_pimpleFoam_codedMixed` and 1 more |  |
| `copiedFixedValue` | validated | `bc_row_pimpleFoam_copiedFixedValue` |  |
| `cyclic` | partial | `bc_row_pimpleFoam_cyclic` | its own row passes; a U `smoothSolver` runs OpenFOAM's Gauss-Seidel sweep across the pair, the sweep it shares with `cyclicAMI`, and that sweep has no passing comparison on a non-conforming cyclicAMI yet |
| `cyclicACMI` | validated | `bc_row_pimpleFoam_cyclicACMI` | an AMI key (`AMIMethod`, `requireMatch`, `lowWeightCorrection`, `rotationAngle`, ...) at a value other than its default refused by name at the mesh read |
| `cyclicAMI` | partial | `bc_row_pimpleFoam_cyclicAMI` and 2 more | its own rows pass; a U `smoothSolver` across a non-conforming cyclicAMI has no passing comparison yet; a rotational pair compared (`bc_row_pimpleFoam_cyclicAMI_rotational`); an AMI key (`AMIMethod`, `requireMatch`, `lowWeightCorrection`, `rotationAngle`, ...) at a value other than its default refused by name at the mesh read (`bc_row_pimpleFoam_cyclicAMI_amiKeys`) |
| `cyclicPeriodicAMI` | validated | `bc_row_pimpleFoam_cyclicPeriodicAMI` | a translational period; a rotational period, or a `transform` of the patch's own, refused by name (`pimple_periodic_ami_refusal`, whose arm A1 compares the translational port on oscillatingInletPeriodicAMI2D); an AMI key (`AMIMethod`, `requireMatch`, `lowWeightCorrection`, `rotationAngle`, ...) at a value other than its default refused by name at the mesh read |
| `cyclicSlip` | validated | `bc_row_pimpleFoam_cyclicSlip` |  |
| `cylindricalInletVelocity` | validated | `bc_row_pimpleFoam_cylindricalInletVelocity` |  |
| `directionMixed` | validated | `bc_row_pimpleFoam_directionMixed` and 1 more |  |
| `empty` | validated | `bc_row_pimpleFoam_empty` |  |
| `epsilonWallFunction` | validated | `bc_row_pimpleFoam_epsilonWallFunction`, `pimple_wall_nut_vs_openfoam`, `pimple_tjunction_boundary_vs_openfoam`, `pimple_pressure_reference_developed`, and 4 more |  |
| `exprFixedValue` | validated | `bc_row_pimpleFoam_exprFixedValue` |  |
| `exprMixed` | validated | `bc_row_pimpleFoam_exprMixed` and 1 more |  |
| `extrapolatedCalculated` | validated | `bc_row_pimpleFoam_extrapolatedCalculated` |  |
| `fan` | validated | `bc_row_pimpleFoam_fan`, `pimple_fan_vs_openfoam`, and 3 more | the tutorial runs kEpsilon + limitedLinearV: the fan is compared laminar with Gauss linear only |
| `fanPressure` | validated | `bc_row_pimpleFoam_fanPressure`, `pimple_tjunction_boundary_vs_openfoam`, `total_bc_roundtrip_vs_openfoam`, and 4 more | kEpsilon + limitedLinearV (the tutorial) not compared |
| `fixedFluxExtrapolatedPressure` | validated | `bc_row_pimpleFoam_fixedFluxExtrapolatedPressure` |  |
| `fixedFluxPressure` | validated | `bc_row_pimpleFoam_fixedFluxPressure`, `pimple_fixed_flux_pressure_vs_openfoam`, `pimple_ami_coupling_vs_openfoam` |  |
| `fixedGradient` | validated | `bc_row_pimpleFoam_fixedGradient` | the stock laminar/contaminatedDroplet2D uses it on C, in a finite-area interface-tracking case whose free-surface conditions are outside the scope |
| `fixedInternalValue` | validated | `bc_row_pimpleFoam_fixedInternalValue` |  |
| `fixedJump` | validated | `bc_row_pimpleFoam_fixedJump` |  |
| `fixedJumpAMI` | validated | `bc_row_pimpleFoam_fixedJumpAMI` |  |
| `fixedMean` | validated | `bc_row_pimpleFoam_fixedMean`, `pimple_fixed_mean_vs_openfoam` | constant meanValue (shift and scale branches); a table meanValue or a missing meanValue refused by name |
| `fixedMeanOutletInlet` | validated | `bc_row_pimpleFoam_fixedMeanOutletInlet` |  |
| `fixedNormalInletOutletVelocity` | validated | `bc_row_pimpleFoam_fixedNormalInletOutletVelocity` |  |
| `fixedNormalSlip` | validated | `bc_row_pimpleFoam_fixedNormalSlip` |  |
| `fixedProfile` | validated | `bc_row_pimpleFoam_fixedProfile` and 1 more |  |
| `fixedShearStress` | validated | `bc_row_pimpleFoam_fixedShearStress` |  |
| `fixedValue` | validated | `pimple_wall_nut_vs_openfoam`, `pimple_tjunction_boundary_vs_openfoam`, `pimple_pressure_reference_developed`, and 1 more |  |
| `flowRateInletVelocity` | validated | `bc_row_pimpleFoam_flowRateInletVelocity` and 3 more |  |
| `flowRateOutletVelocity` | validated | `bc_row_pimpleFoam_flowRateOutletVelocity` and 1 more |  |
| `fluxCorrectedVelocity` | validated | `bc_row_pimpleFoam_fluxCorrectedVelocity` |  |
| `freestream` | validated | `bc_row_pimpleFoam_freestream` and 3 more |  |
| `freestreamPressure` | validated | `airfoil2d_sa_freestream_vs_openfoam` |  |
| `freestreamVelocity` | validated | `airfoil2d_sa_freestream_vs_openfoam` |  |
| `inletOutlet` | validated | `pimple_tjunction_boundary_vs_openfoam`, `pimple_tjunction_nut_vs_openfoam`, `pimple_tjunction_sa_vs_openfoam`, `simple_ahmed_limited_vs_openfoam` |  |
| `kLowReWallFunction` | validated | `bc_row_pimpleFoam_kLowReWallFunction` and 2 more |  |
| `kqRWallFunction` | validated | `bc_row_pimpleFoam_kqRWallFunction`, `pimple_tjunction_boundary_vs_openfoam`, `pimple_pressure_reference_developed`, `simple_ahmed_limited_vs_openfoam` |  |
| `mapped` | validated | `bc_row_pimpleFoam_mapped` and 5 more |  |
| `mappedField` | validated | `bc_row_pimpleFoam_mappedField` and 1 more | the `sampleDatabase`, `sampleWorld` variants need a model brae does not port: excluded, not counted |
| `mappedFixedInternalValue` | validated | `bc_row_pimpleFoam_mappedFixedInternalValue` and 2 more |  |
| `mappedFixedPushedInternalValue` | validated | `bc_row_pimpleFoam_mappedFixedPushedInternalValue` and 2 more |  |
| `mappedFlowRate` | validated | `bc_row_pimpleFoam_mappedFlowRate` |  |
| `mappedMixed` | validated | `bc_row_pimpleFoam_mappedMixed` and 2 more |  |
| `mappedMixedField` | validated | `bc_row_pimpleFoam_mappedMixedField` and 1 more | the `sampleDatabase`, `sampleWorld` variants need a model brae does not port: excluded, not counted |
| `mappedVelocityFlux` | validated | `bc_row_pimpleFoam_mappedVelocityFlux` and 2 more |  |
| `matchedFlowRateOutletVelocity` | validated | `bc_row_pimpleFoam_matchedFlowRateOutletVelocity` |  |
| `mixed` | validated | `airfoil2d_sa_freestream_vs_openfoam` |  |
| `movingWallVelocity` | validated | `bc_row_pimpleFoam_movingWallVelocity`, `pimple_moving_cone_flow_vs_openfoam`, `pimple_ami_coupling_vs_openfoam`, `pimple_wall_function_wall_velocity_vs_openfoam` |  |
| `nonuniformTransformCyclic` | validated | `bc_row_pimpleFoam_nonuniformTransformCyclic` |  |
| `noSlip` | validated | `bc_row_pimpleFoam_noSlip`, `pimple_tjunction_boundary_vs_openfoam`, `simple_ahmed_limited_vs_openfoam` |  |
| `nutkRoughWallFunction` | validated | `bc_row_pimpleFoam_nutkRoughWallFunction` and 1 more |  |
| `nutkWallFunction` | validated | `bc_row_pimpleFoam_nutkWallFunction`, `pimple_tjunction_boundary_vs_openfoam`, `pimple_pressure_reference_developed`, `simple_ahmed_limited_vs_openfoam`, and 3 more |  |
| `nutLowReWallFunction` | validated | `bc_row_pimpleFoam_nutLowReWallFunction`, `pimple_tjunction_nut_vs_openfoam` |  |
| `nutTabulatedWallFunction` | validated | `bc_row_pimpleFoam_nutTabulatedWallFunction` and 1 more |  |
| `nutUBlendedWallFunction` | validated | `bc_row_pimpleFoam_nutUBlendedWallFunction_coeffs` |  |
| `nutURoughWallFunction` | validated | `bc_row_pimpleFoam_nutURoughWallFunction` and 1 more |  |
| `nutUSpaldingWallFunction` | validated | `bc_row_pimpleFoam_nutUSpaldingWallFunction_coeffs`, `pimple_wall_nut_vs_openfoam`, `pimple_des_step_vs_openfoam`, `pimple_les_patch_nut_vs_openfoam`, and 3 more |  |
| `nutUWallFunction` | validated | `bc_row_pimpleFoam_nutUWallFunction` and 2 more |  |
| `omegaWallFunction` | validated | `bc_row_pimpleFoam_omegaWallFunction`, `pimple_tjunction_sst_vs_openfoam`, `simple_ahmed_limited_vs_openfoam`, and 3 more |  |
| `oscillatingDisplacement` | implemented, outside the approved scope | none | reachable through pimpleFoam's displacementLaplacian motion solver; no OpenFOAM comparison on pimpleFoam yet |
| `oscillatingVelocity` | validated | `bc_row_pimpleFoam_oscillatingVelocity` |  |
| `outletInlet` | validated | `pimple_tjunction_boundary_vs_openfoam`, `pimple_tjunction_nut_vs_openfoam` | p and nut, switched on the flux sign at OpenFOAM's update point |
| `outletMappedUniformInlet` | validated | `bc_row_pimpleFoam_outletMappedUniformInlet` and 1 more |  |
| `partialSlip` | validated | `bc_row_pimpleFoam_partialSlip` |  |
| `permeableAlphaPressureInletOutletVelocity` | validated | `bc_row_pimpleFoam_permeableAlphaPressureInletOutletVelocity` |  |
| `plenumPressure` | validated | `bc_row_pimpleFoam_plenumPressure` and 1 more |  |
| `porousBafflePressure` | validated | `bc_row_pimpleFoam_porousBafflePressure` and 1 more |  |
| `pressureDirectedInletOutletVelocity` | validated | `bc_row_pimpleFoam_pressureDirectedInletOutletVelocity` |  |
| `pressureDirectedInletVelocity` | validated | `bc_row_pimpleFoam_pressureDirectedInletVelocity` |  |
| `pressureInletOutletParSlipVelocity` | validated | `bc_row_pimpleFoam_pressureInletOutletParSlipVelocity` |  |
| `pressureInletOutletVelocity` | validated | `bc_row_pimpleFoam_pressureInletOutletVelocity`, `pimple_tjunction_boundary_vs_openfoam` | `tangentialVelocity` carried and compared (the tangential arm of `bc_row_pimpleFoam_pressureInletOutletVelocity`) |
| `pressureInletUniformVelocity` | validated | `bc_row_pimpleFoam_pressureInletUniformVelocity` |  |
| `pressureInletVelocity` | validated | `bc_row_pimpleFoam_pressureInletVelocity` |  |
| `pressureNormalInletOutletVelocity` | validated | `bc_row_pimpleFoam_pressureNormalInletOutletVelocity` |  |
| `pressurePIDControlInletVelocity` | validated | `bc_row_pimpleFoam_pressurePIDControlInletVelocity` |  |
| `rotatingPressureInletOutletVelocity` | validated | `bc_row_pimpleFoam_rotatingPressureInletOutletVelocity` |  |
| `rotatingTotalPressure` | validated | `bc_row_pimpleFoam_rotatingTotalPressure` and 1 more |  |
| `rotatingWallVelocity` | validated | `bc_row_pimpleFoam_rotatingWallVelocity` |  |
| `scaledFixedValue` | validated | `bc_row_pimpleFoam_scaledFixedValue` |  |
| `sixDoFRigidBodyDisplacement` | validated, outside the approved scope | `bc_row_pimpleFoam_sixDoFRigidBodyDisplacement` | the sixDoFRigidBodyMotion model, run through displacementLaplacian; `rho rhoInf` compared (pimpleFoam registers no rho field for the other form) |
| `slip` | validated | `bc_row_pimpleFoam_slip`, `pimple_wall_nut_vs_openfoam` |  |
| `solidBodyMotionDisplacement` | implemented, outside the approved scope | none | reachable through pimpleFoam's displacementLaplacian motion solver; no OpenFOAM comparison on pimpleFoam yet |
| `surfaceDisplacement` | implemented, outside the approved scope | none | reachable through pimpleFoam's displacementLaplacian motion solver; no OpenFOAM comparison on pimpleFoam yet |
| `surfaceNormalFixedValue` | validated | `bc_row_pimpleFoam_surfaceNormalFixedValue` |  |
| `surfaceSlipDisplacement` | implemented, outside the approved scope | none | reachable through pimpleFoam's displacementLaplacian motion solver; no OpenFOAM comparison on pimpleFoam yet |
| `swirlFanVelocity` | validated | `bc_row_pimpleFoam_swirlFanVelocity` and 3 more |  |
| `swirlFlowRateInletVelocity` | validated | `bc_row_pimpleFoam_swirlFlowRateInletVelocity` |  |
| `swirlInletVelocity` | validated | `bc_row_pimpleFoam_swirlInletVelocity` and 2 more |  |
| `symmetry` | validated | `bc_row_pimpleFoam_symmetry` |  |
| `symmetryPlane` | validated | `bc_row_pimpleFoam_symmetryPlane` |  |
| `syringePressure` | validated | `bc_row_pimpleFoam_syringePressure` |  |
| `timeVaryingMappedFixedValue` | validated | `bc_row_pimpleFoam_timeVaryingMappedFixedValue`, `tvm_planar_vs_openfoam`, `mapped_start_value_vs_openfoam`, `pimple_surfacemountedcube_vs_openfoam`, and 4 more | on U, boundaryData with more than one time interpolated in the run's time (`bc_row_pimpleFoam_timeVaryingMappedFixedValue`); on another field more than one boundaryData time refused by name |
| `timeVaryingUniformFixedValue` | validated | `bc_row_pimpleFoam_timeVaryingUniformFixedValue` |  |
| `totalPressure` | validated | `bc_row_pimpleFoam_totalPressure`, `pimple_moving_cone_flow_vs_openfoam`, and 1 more | p0 is a field, as in OpenFOAM: `uniform`, `nonuniform` or `$internalField`; a table, `constant` or bare p0 refused by name where OpenFOAM stops on it too (`total_pressure_p0_field_vs_openfoam`); a time-varying p0 is uniformTotalPressure's; psi named on the kinematic p is not read, as in OpenFOAM (`bc_row_pimpleFoam_totalPressure_psi_kinematic`) |
| `translatingWallVelocity` | validated | `bc_row_pimpleFoam_translatingWallVelocity` |  |
| `turbulentDFSEMInlet` | validated | `bc_row_pimpleFoam_turbulentDFSEMInlet`, `pimple_dfsem_inlet_vs_openfoam`, `pimple_surfacemountedcube_vs_openfoam` |  |
| `turbulentDigitalFilterInlet` | validated | `bc_row_pimpleFoam_turbulentDigitalFilterInlet`, `pimple_dfm_inlet_vs_openfoam` | DFM on a moving mesh refused |
| `turbulentInlet` | validated | `bc_row_pimpleFoam_turbulentInlet` |  |
| `turbulentIntensityKineticEnergyInlet` | validated | `pimple_tjunction_boundary_vs_openfoam` |  |
| `turbulentMixingLengthDissipationRateInlet` | validated | `bc_row_pimpleFoam_turbulentMixingLengthDissipationRateInlet`, `pimple_tjunction_boundary_vs_openfoam`, and 1 more |  |
| `turbulentMixingLengthFrequencyInlet` | validated | `pimple_tjunction_sst_vs_openfoam`, `pimple_ami_coupling_vs_openfoam` |  |
| `uncoupledSixDoFRigidBodyDisplacement` | validated, outside the approved scope | `bc_row_pimpleFoam_uncoupledSixDoFRigidBodyDisplacement` and 1 more | as sixDoFRigidBodyDisplacement |
| `uniformDensityHydrostaticPressure` | validated | `bc_row_pimpleFoam_uniformDensityHydrostaticPressure` |  |
| `uniformFixedGradient` | validated | `bc_row_pimpleFoam_uniformFixedGradient` |  |
| `uniformFixedValue` | validated | `bc_row_pimpleFoam_uniformFixedValue_forms` and 2 more | on p, a uniformValue of time in a Function1 form (a table, a `sine`, a constant `scale`d by a polynomial) evaluated at every step (`bc_row_pimpleFoam_uniformFixedValue_forms`, `bc_row_pimpleFoam_uniformFixedValue_tableBounds`); a uniformValue that varies on U, and an `expression` uniformValue, refused by name |
| `uniformInletOutlet` | validated | `bc_row_pimpleFoam_uniformInletOutlet` |  |
| `uniformInterpolatedDisplacement` | implemented, outside the approved scope | none | reachable through pimpleFoam's displacementLaplacian motion solver; no OpenFOAM comparison on pimpleFoam yet |
| `uniformJump` | validated | `bc_row_pimpleFoam_uniformJump` and 1 more |  |
| `uniformJumpAMI` | validated | `bc_row_pimpleFoam_uniformJumpAMI` |  |
| `uniformMixed` | validated | `bc_row_pimpleFoam_uniformMixed` |  |
| `uniformNormalFixedValue` | validated | `bc_row_pimpleFoam_uniformNormalFixedValue` |  |
| `uniformTotalPressure` | validated | `bc_row_pimpleFoam_uniformTotalPressure_p0Sine`, `pimple_tjunction_boundary_vs_openfoam`, and 1 more | p0 a Function1 of time: a `sine` and a table with `outOfBounds` compared (`bc_row_pimpleFoam_uniformTotalPressure_p0Sine`, `bc_row_pimpleFoam_uniformTotalPressure_tableBounds`) |
| `waveDisplacement` | implemented, outside the approved scope | none | reachable through pimpleFoam's displacementLaplacian motion solver; no OpenFOAM comparison on pimpleFoam yet |
| `waveMaker` | implemented, outside the approved scope | none | reachable through pimpleFoam's displacementLaplacian motion solver; no OpenFOAM comparison on pimpleFoam yet |
| `wedge` | validated | `pimple_wedge_laplacian_vs_openfoam` |  |
| `zeroFixedValue` | validated | `bc_row_pimpleFoam_zeroFixedValue` |  |
| `zeroGradient` | validated | `pimple_tjunction_nut_vs_openfoam`, `pimple_wall_nut_vs_openfoam`, `pimple_tjunction_boundary_vs_openfoam`, and 2 more |  |

Excluded, 15:

- point motion, in the scope (2): `exprValue`, `value`, which OpenFOAM stops on under an fv motion solver
- unported model (3): `edgeSlipDisplacement`, `lumpedPointDisplacement`, `pointAttraction`
- unported component (7): `adjointOutletFlux`, `adjointZeroInlet`, `externalCoupled`, `freeSurfacePressure`,
  `freeSurfaceVelocity`, `velocityFilmShell`, `vibrationShell`
- does not apply (1): `cellMotion`
- parallel-only (2): `processor`, `processorCyclic`

## rhoSimpleFoam

157 rows: 138 validated and 1 partial in the scope; outside it, 3 validated; 15 excluded.

| Condition | Status | Tests | Supported variants and notes |
|---|---|---|---|
| `activeBaffleVelocity` | validated | `bc_row_rhoSimpleFoam_activeBaffleVelocity` |  |
| `activePressureForceBaffleVelocity` | validated | `bc_row_rhoSimpleFoam_activePressureForceBaffleVelocity` |  |
| `atmBoundaryLayerInletEpsilon` | validated | `bc_row_rhoSimpleFoam_atmBoundaryLayerInletEpsilon` |  |
| `atmBoundaryLayerInletK` | validated | `bc_row_rhoSimpleFoam_atmBoundaryLayerInletK` and 1 more |  |
| `atmBoundaryLayerInletOmega` | validated | `bc_row_rhoSimpleFoam_atmBoundaryLayerInletOmega` |  |
| `atmBoundaryLayerInletVelocity` | validated | `bc_row_rhoSimpleFoam_atmBoundaryLayerInletVelocity` |  |
| `atmEpsilonWallFunction` | validated | `bc_row_rhoSimpleFoam_atmEpsilonWallFunction` and 4 more |  |
| `atmNutkWallFunction` | validated | `bc_row_rhoSimpleFoam_atmNutkWallFunction` and 3 more |  |
| `atmNutUWallFunction` | validated | `bc_row_rhoSimpleFoam_atmNutUWallFunction` and 3 more |  |
| `atmNutWallFunction` | validated | `bc_row_rhoSimpleFoam_atmNutWallFunction` and 2 more |  |
| `atmOmegaWallFunction` | validated | `bc_row_rhoSimpleFoam_atmOmegaWallFunction` and 2 more |  |
| `calculated` | validated | `bc_row_rhoSimpleFoam_calculated`, `transonic_vs_openfoam`, `naca_vs_openfoam` |  |
| `codedFixedValue` | validated | `bc_row_rhoSimpleFoam_codedFixedValue` and 1 more |  |
| `codedMixed` | validated | `bc_row_rhoSimpleFoam_codedMixed` and 1 more |  |
| `compressible::alphatJayatillekeWallFunction` | validated | `bc_row_rhoSimpleFoam_compressible_alphatJayatillekeWallFunction` and 1 more |  |
| `compressible::alphatWallFunction` | validated | `bc_row_rhoSimpleFoam_compressible_alphatWallFunction_Prt`, `rho_update_points_vs_openfoam`, `ti_vs_openfoam`, `ke_vs_openfoam`, and 1 more | alphat written as OpenFOAM writes it, rho*nut/Prt in the cells and the condition on the patch, and compared by its row |
| `compressible::thermalBaffle1D<hConstSolidThermoPhysics>` | validated | `bc_row_rhoSimpleFoam_compressible_thermalBaffle1D<hConstSolidThermoPhysics>` and 1 more |  |
| `compressible::thermalBaffle1D<hPowerSolidThermoPhysics>` | validated | `bc_row_rhoSimpleFoam_compressible_thermalBaffle1D<hPowerSolidThermoPhysics>` and 1 more |  |
| `compressible::turbulentTemperatureCoupledBaffleMixed` | validated | `bc_row_rhoSimpleFoam_compressible_turbulentTemperatureCoupledBaffleMixed` and 3 more |  |
| `compressible::turbulentTemperatureRadCoupledMixed` | validated | `bc_row_rhoSimpleFoam_compressible_turbulentTemperatureRadCoupledMixed` and 6 more |  |
| `convectiveHeatTransfer` | validated | `bc_row_rhoSimpleFoam_convectiveHeatTransfer` |  |
| `copiedFixedValue` | validated | `bc_row_rhoSimpleFoam_copiedFixedValue` |  |
| `cyclic` | validated | `bc_row_rhoSimpleFoam_cyclic` |  |
| `cyclicACMI` | validated | `bc_row_rhoSimpleFoam_cyclicACMI` | an AMI key (`AMIMethod`, `requireMatch`, `lowWeightCorrection`, `rotationAngle`, ...) at a value other than its default refused by name at the mesh read |
| `cyclicAMI` | partial | `bc_row_rhoSimpleFoam_cyclicAMI` and 2 more | its own rows pass; a U `smoothSolver` across a non-conforming cyclicAMI has no passing comparison yet; a rotational pair compared (`bc_row_rhoSimpleFoam_cyclicAMI_rotational`); an AMI key (`AMIMethod`, `requireMatch`, `lowWeightCorrection`, `rotationAngle`, ...) at a value other than its default refused by name at the mesh read (`bc_row_rhoSimpleFoam_cyclicAMI_amiKeys`) |
| `cyclicPeriodicAMI` | validated | `bc_row_rhoSimpleFoam_cyclicPeriodicAMI` | a translational period; a rotational period, or a `transform` of the patch's own, refused by name; an AMI key (`AMIMethod`, `requireMatch`, `lowWeightCorrection`, `rotationAngle`, ...) at a value other than its default refused by name at the mesh read |
| `cyclicSlip` | validated | `bc_row_rhoSimpleFoam_cyclicSlip` |  |
| `cylindricalInletVelocity` | validated | `bc_row_rhoSimpleFoam_cylindricalInletVelocity` |  |
| `directionMixed` | validated | `bc_row_rhoSimpleFoam_directionMixed` and 1 more |  |
| `empty` | validated | `bc_row_rhoSimpleFoam_empty` |  |
| `epsilonWallFunction` | validated | `bc_row_rhoSimpleFoam_epsilonWallFunction`, `transonic_vs_openfoam`, `ke_vs_openfoam`, and 4 more |  |
| `exprFixedValue` | validated | `bc_row_rhoSimpleFoam_exprFixedValue` |  |
| `exprMixed` | validated | `bc_row_rhoSimpleFoam_exprMixed` and 1 more |  |
| `externalWallHeatFluxTemperature` | validated | `bc_row_rhoSimpleFoam_externalWallHeatFluxTemperature_flux` and 6 more |  |
| `extrapolatedCalculated` | validated | `bc_row_rhoSimpleFoam_extrapolatedCalculated` |  |
| `fan` | validated | `bc_row_rhoSimpleFoam_fan` and 5 more |  |
| `fanPressure` | validated | `bc_row_rhoSimpleFoam_fanPressure` and 5 more |  |
| `fixedFluxExtrapolatedPressure` | validated | `bc_row_rhoSimpleFoam_fixedFluxExtrapolatedPressure` |  |
| `fixedFluxPressure` | validated | `bc_row_rhoSimpleFoam_fixedFluxPressure` |  |
| `fixedGradient` | validated | `bc_row_rhoSimpleFoam_fixedGradient` |  |
| `fixedIncidentRadiation` | validated, outside the approved scope | `bc_row_rhoSimpleFoam_fixedIncidentRadiation` | with the P1 radiation model; every `kappaMethod` compared |
| `fixedInternalValue` | validated | `bc_row_rhoSimpleFoam_fixedInternalValue` |  |
| `fixedJump` | validated | `bc_row_rhoSimpleFoam_fixedJump` |  |
| `fixedJumpAMI` | validated | `bc_row_rhoSimpleFoam_fixedJumpAMI` |  |
| `fixedMean` | validated | `bc_row_rhoSimpleFoam_fixedMean` |  |
| `fixedMeanOutletInlet` | validated | `bc_row_rhoSimpleFoam_fixedMeanOutletInlet` |  |
| `fixedNormalInletOutletVelocity` | validated | `bc_row_rhoSimpleFoam_fixedNormalInletOutletVelocity` |  |
| `fixedNormalSlip` | validated | `bc_row_rhoSimpleFoam_fixedNormalSlip` |  |
| `fixedProfile` | validated | `bc_row_rhoSimpleFoam_fixedProfile` and 1 more |  |
| `fixedRho` | validated | `bc_row_rhoSimpleFoam_fixedRho` |  |
| `fixedShearStress` | validated | `bc_row_rhoSimpleFoam_fixedShearStress` |  |
| `fixedValue` | validated | `bc_row_rhoSimpleFoam_fixedValue`, `default_path_rhosimplefoam_rhobox`, `transonic_vs_openfoam`, and 1 more |  |
| `flowRateInletVelocity` | validated | `bc_row_rhoSimpleFoam_flowRateInletVelocity`, `fr_vs_openfoam`, `flowrate_vs_openfoam`, `transonic_vs_openfoam`, and 3 more | coded massFlowRate (squareBendLiq) refused on the default path: flowRateValue() throws; only the mirror evaluates it per iteration |
| `flowRateOutletVelocity` | validated | `bc_row_rhoSimpleFoam_flowRateOutletVelocity` and 1 more |  |
| `fluxCorrectedVelocity` | validated | `bc_row_rhoSimpleFoam_fluxCorrectedVelocity` |  |
| `freestream` | validated | `bc_row_rhoSimpleFoam_freestream` and 3 more |  |
| `freestreamPressure` | validated | `bc_row_rhoSimpleFoam_freestreamPressure`, `naca_vs_openfoam`, and 2 more |  |
| `freestreamVelocity` | validated | `bc_row_rhoSimpleFoam_freestreamVelocity`, `naca_vs_openfoam`, and 1 more |  |
| `humidityTemperatureCoupledMixed` | validated | `bc_row_rhoSimpleFoam_humidityTemperatureCoupledMixed` and 3 more | the `mode` variant needs a model brae does not port: excluded, not counted |
| `inletOutlet` | validated | `io_vs_openfoam`, `rho_tutorials_vs_openfoam`, `rho_update_points_vs_openfoam`, `transonic_vs_openfoam`, and 1 more |  |
| `inletOutletTotalTemperature` | validated | `bc_row_rhoSimpleFoam_inletOutletTotalTemperature` |  |
| `kLowReWallFunction` | validated | `bc_row_rhoSimpleFoam_kLowReWallFunction` and 2 more |  |
| `kqRWallFunction` | validated | `bc_row_rhoSimpleFoam_kqRWallFunction`, `transonic_vs_openfoam`, `naca_vs_openfoam` |  |
| `lumpedMassWallTemperature` | validated | `bc_row_rhoSimpleFoam_lumpedMassWallTemperature` |  |
| `mapped` | validated | `bc_row_rhoSimpleFoam_mapped` and 5 more |  |
| `mappedField` | validated | `bc_row_rhoSimpleFoam_mappedField` and 1 more | the `sampleDatabase`, `sampleWorld` variants need a model brae does not port: excluded, not counted |
| `mappedFixedInternalValue` | validated | `bc_row_rhoSimpleFoam_mappedFixedInternalValue` and 2 more |  |
| `mappedFixedPushedInternalValue` | validated | `bc_row_rhoSimpleFoam_mappedFixedPushedInternalValue` and 2 more |  |
| `mappedFlowRate` | validated | `bc_row_rhoSimpleFoam_mappedFlowRate` |  |
| `mappedMixed` | validated | `bc_row_rhoSimpleFoam_mappedMixed` and 2 more |  |
| `mappedMixedField` | validated | `bc_row_rhoSimpleFoam_mappedMixedField` and 1 more | the `sampleDatabase`, `sampleWorld` variants need a model brae does not port: excluded, not counted |
| `mappedVelocityFlux` | validated | `bc_row_rhoSimpleFoam_mappedVelocityFlux` and 2 more |  |
| `MarshakRadiation` | validated, outside the approved scope | `bc_row_rhoSimpleFoam_MarshakRadiation` | with the P1 radiation model |
| `MarshakRadiationFixedTemperature` | validated, outside the approved scope | `bc_row_rhoSimpleFoam_MarshakRadiationFixedTemperature` | with the P1 radiation model |
| `matchedFlowRateOutletVelocity` | validated | `bc_row_rhoSimpleFoam_matchedFlowRateOutletVelocity` |  |
| `maxwellSlipU` | validated | `bc_row_rhoSimpleFoam_maxwellSlipU` and 1 more |  |
| `mixed` | validated | `bc_row_rhoSimpleFoam_mixed` |  |
| `movingWallVelocity` | validated | `bc_row_rhoSimpleFoam_movingWallVelocity` |  |
| `nonuniformTransformCyclic` | validated | `bc_row_rhoSimpleFoam_nonuniformTransformCyclic` |  |
| `noSlip` | validated | `bc_row_rhoSimpleFoam_noSlip`, `default_path_rhosimplefoam_rhobox`, `transonic_vs_openfoam` |  |
| `nutkRoughWallFunction` | validated | `bc_row_rhoSimpleFoam_nutkRoughWallFunction` and 1 more |  |
| `nutkWallFunction` | validated | `bc_row_rhoSimpleFoam_nutkWallFunction`, `transonic_vs_openfoam`, `naca_vs_openfoam`, and 3 more |  |
| `nutLowReWallFunction` | validated | `bc_row_rhoSimpleFoam_nutLowReWallFunction` |  |
| `nutTabulatedWallFunction` | validated | `bc_row_rhoSimpleFoam_nutTabulatedWallFunction` and 1 more |  |
| `nutUBlendedWallFunction` | validated | `bc_row_rhoSimpleFoam_nutUBlendedWallFunction` and 1 more |  |
| `nutURoughWallFunction` | validated | `bc_row_rhoSimpleFoam_nutURoughWallFunction` and 1 more |  |
| `nutUSpaldingWallFunction` | validated | `bc_row_rhoSimpleFoam_nutUSpaldingWallFunction` and 2 more |  |
| `nutUWallFunction` | validated | `bc_row_rhoSimpleFoam_nutUWallFunction`, `rho_default_nutu_vs_openfoam`, `nut_wall_function_vs_openfoam`, `nut_wallfn_patchkey_vs_openfoam`, and 2 more | every `blending` compared (`bc_row_rhoSimpleFoam_nutUWallFunction_blending`), stepwise the default; one nut wall function per case |
| `omegaWallFunction` | validated | `bc_row_rhoSimpleFoam_omegaWallFunction`, `naca_vs_openfoam`, `sst_vs_openfoam`, and 3 more |  |
| `outletInlet` | validated | `bc_row_rhoSimpleFoam_outletInlet` |  |
| `outletMachNumberPressure` | validated | `bc_row_rhoSimpleFoam_outletMachNumberPressure` |  |
| `outletMappedUniformInlet` | validated | `bc_row_rhoSimpleFoam_outletMappedUniformInlet` and 1 more |  |
| `outletMappedUniformInletHeatAddition` | validated | `bc_row_rhoSimpleFoam_outletMappedUniformInletHeatAddition` and 1 more |  |
| `partialSlip` | validated | `bc_row_rhoSimpleFoam_partialSlip` |  |
| `permeableAlphaPressureInletOutletVelocity` | validated | `bc_row_rhoSimpleFoam_permeableAlphaPressureInletOutletVelocity` |  |
| `plenumPressure` | validated | `bc_row_rhoSimpleFoam_plenumPressure` |  |
| `porousBafflePressure` | validated | `bc_row_rhoSimpleFoam_porousBafflePressure` and 2 more |  |
| `pressureDirectedInletOutletVelocity` | validated | `bc_row_rhoSimpleFoam_pressureDirectedInletOutletVelocity` |  |
| `pressureDirectedInletVelocity` | validated | `bc_row_rhoSimpleFoam_pressureDirectedInletVelocity` |  |
| `pressureInletOutletParSlipVelocity` | validated | `bc_row_rhoSimpleFoam_pressureInletOutletParSlipVelocity` |  |
| `pressureInletOutletVelocity` | validated | `bc_row_rhoSimpleFoam_pressureInletOutletVelocity`, `rho_update_points_vs_openfoam`, `tp_vs_openfoam` |  |
| `pressureInletUniformVelocity` | validated | `bc_row_rhoSimpleFoam_pressureInletUniformVelocity` |  |
| `pressureInletVelocity` | validated | `bc_row_rhoSimpleFoam_pressureInletVelocity` |  |
| `pressureNormalInletOutletVelocity` | validated | `bc_row_rhoSimpleFoam_pressureNormalInletOutletVelocity` |  |
| `pressurePIDControlInletVelocity` | validated | `bc_row_rhoSimpleFoam_pressurePIDControlInletVelocity` |  |
| `rotatingPressureInletOutletVelocity` | validated | `bc_row_rhoSimpleFoam_rotatingPressureInletOutletVelocity` |  |
| `rotatingTotalPressure` | validated | `bc_row_rhoSimpleFoam_rotatingTotalPressure` and 3 more |  |
| `rotatingWallVelocity` | validated | `bc_row_rhoSimpleFoam_rotatingWallVelocity` |  |
| `scaledFixedValue` | validated | `bc_row_rhoSimpleFoam_scaledFixedValue` |  |
| `slip` | validated | `bc_row_rhoSimpleFoam_slip`, `flowrate_vs_openfoam` |  |
| `smoluchowskiJumpT` | validated | `bc_row_rhoSimpleFoam_smoluchowskiJumpT` |  |
| `supersonicFreestream` | validated | `bc_row_rhoSimpleFoam_supersonicFreestream` |  |
| `surfaceNormalFixedValue` | validated | `bc_row_rhoSimpleFoam_surfaceNormalFixedValue` |  |
| `swirlFanVelocity` | validated | `bc_row_rhoSimpleFoam_swirlFanVelocity` and 2 more |  |
| `swirlFlowRateInletVelocity` | validated | `bc_row_rhoSimpleFoam_swirlFlowRateInletVelocity` and 1 more |  |
| `swirlInletVelocity` | validated | `bc_row_rhoSimpleFoam_swirlInletVelocity` and 2 more |  |
| `symmetry` | validated | `bc_row_rhoSimpleFoam_symmetry` |  |
| `symmetryPlane` | validated | `bc_row_rhoSimpleFoam_symmetryPlane` |  |
| `syringePressure` | validated | `bc_row_rhoSimpleFoam_syringePressure` |  |
| `timeVaryingMappedFixedValue` | validated | `bc_row_rhoSimpleFoam_timeVaryingMappedFixedValue` and 4 more |  |
| `totalFlowRateAdvectiveDiffusive` | validated | `bc_row_rhoSimpleFoam_totalFlowRateAdvectiveDiffusive` |  |
| `totalPressure` | validated | `bc_row_rhoSimpleFoam_totalPressure` and 2 more |  |
| `totalTemperature` | validated | `bc_row_rhoSimpleFoam_totalTemperature` |  |
| `translatingWallVelocity` | validated | `bc_row_rhoSimpleFoam_translatingWallVelocity` |  |
| `turbulentDFSEMInlet` | validated | `bc_row_rhoSimpleFoam_turbulentDFSEMInlet` |  |
| `turbulentDigitalFilterInlet` | validated | `bc_row_rhoSimpleFoam_turbulentDigitalFilterInlet` |  |
| `turbulentInlet` | validated | `bc_row_rhoSimpleFoam_turbulentInlet` |  |
| `turbulentIntensityKineticEnergyInlet` | validated | `bc_row_rhoSimpleFoam_turbulentIntensityKineticEnergyInlet`, `rho_update_points_vs_openfoam`, `ti_vs_openfoam`, `transonic_vs_openfoam` |  |
| `turbulentMixingLengthDissipationRateInlet` | validated | `bc_row_rhoSimpleFoam_turbulentMixingLengthDissipationRateInlet`, `rho_update_points_vs_openfoam`, `transonic_vs_openfoam`, `flowrate_vs_openfoam` |  |
| `turbulentMixingLengthFrequencyInlet` | validated | `bc_row_rhoSimpleFoam_turbulentMixingLengthFrequencyInlet` |  |
| `uniformDensityHydrostaticPressure` | validated | `bc_row_rhoSimpleFoam_uniformDensityHydrostaticPressure` |  |
| `uniformFixedGradient` | validated | `bc_row_rhoSimpleFoam_uniformFixedGradient` |  |
| `uniformFixedValue` | validated | `bc_row_rhoSimpleFoam_uniformFixedValue`, `rho_default_t_expression_vs_openfoam`, `frozen_bc_guard`, `frozen_bc_refusals_vs_openfoam`, and 2 more | T: a constant uniformValue, a Function1 of time (a table, a `sine`, a constant `scale`d by a polynomial: `bc_row_rhoSimpleFoam_uniformFixedValue_forms`), or an `expression` reading T's cells and patch, U's cells, snGrad(T), time() and deltaT(), evaluated at the EEqn; any other name, a referenced functions<> entry, or an expression on another field refused by name |
| `uniformInletOutlet` | validated | `bc_row_rhoSimpleFoam_uniformInletOutlet` |  |
| `uniformJump` | validated | `bc_row_rhoSimpleFoam_uniformJump` and 1 more |  |
| `uniformJumpAMI` | validated | `bc_row_rhoSimpleFoam_uniformJumpAMI` |  |
| `uniformMixed` | validated | `bc_row_rhoSimpleFoam_uniformMixed` |  |
| `uniformNormalFixedValue` | validated | `bc_row_rhoSimpleFoam_uniformNormalFixedValue` |  |
| `uniformTotalPressure` | validated | `bc_row_rhoSimpleFoam_uniformTotalPressure_p0Sine` and 4 more |  |
| `wallHeatTransfer` | validated | `bc_row_rhoSimpleFoam_wallHeatTransfer` and 1 more |  |
| `wedge` | validated | `bc_row_rhoSimpleFoam_wedge` |  |
| `zeroGradient` | validated | `bc_row_rhoSimpleFoam_zeroGradient`, `default_path_rhosimplefoam_rhobox`, `transonic_vs_openfoam` |  |

Excluded, 15:

- unported model (4): `greyDiffusiveRadiation`, `greyDiffusiveRadiationViewFactor`, `specularRadiation`,
  `wideBandDiffusiveRadiation`
- unported component (6): `adjointOutletFlux`, `adjointZeroInlet`, `compressible::thermalShell`, `externalCoupled`,
  `externalCoupledTemperature`, `velocityFilmShell`
- does not apply (3): `fixedEnergy`, `gradientEnergy`, `mixedEnergy`
- parallel-only (2): `processor`, `processorCyclic`

## interFoam

163 rows: 146 validated in the scope; outside it, 2 implemented; 15 excluded.

Eleven rows are case-solver rows: their test runs brae with the case's own pressure solver
(`BRAE_PRESSURE_CASE_SOLVER=1`; tests/bc_rows/rows.py, `CASE_SOLVER`) in place of the default AMG-PCG. The two stop at
different iterates of the same p_rgh system, and on a moving free surface that difference shows; each row's reason in
rows.py carries the default path's measured figure. They count as validated.

| Condition | Status | Tests | Supported variants and notes |
|---|---|---|---|
| `acousticWaveTransmissive` | validated | `bc_row_interFoam_acousticWaveTransmissive` |  |
| `activeBaffleVelocity` | validated | `bc_row_interFoam_activeBaffleVelocity` |  |
| `activePressureForceBaffleVelocity` | validated | `bc_row_interFoam_activePressureForceBaffleVelocity` |  |
| `advective` | validated | `bc_row_interFoam_advective` and 1 more |  |
| `alphaFixedPressure` | validated | `bc_row_interFoam_alphaFixedPressure` |  |
| `angularOscillatingDisplacement` | validated | `bc_row_interFoam_angularOscillatingDisplacement` | a case-solver row (above the table) |
| `atmBoundaryLayerInletEpsilon` | validated | `bc_row_interFoam_atmBoundaryLayerInletEpsilon` |  |
| `atmBoundaryLayerInletK` | validated | `bc_row_interFoam_atmBoundaryLayerInletK` and 1 more |  |
| `atmBoundaryLayerInletOmega` | validated | `bc_row_interFoam_atmBoundaryLayerInletOmega` |  |
| `atmBoundaryLayerInletVelocity` | validated | `bc_row_interFoam_atmBoundaryLayerInletVelocity` |  |
| `atmEpsilonWallFunction` | validated | `bc_row_interFoam_atmEpsilonWallFunction` and 4 more |  |
| `atmNutkWallFunction` | validated | `bc_row_interFoam_atmNutkWallFunction` and 3 more |  |
| `atmNutUWallFunction` | validated | `bc_row_interFoam_atmNutUWallFunction` and 3 more |  |
| `atmNutWallFunction` | validated | `bc_row_interFoam_atmNutWallFunction` and 2 more |  |
| `atmOmegaWallFunction` | validated | `bc_row_interFoam_atmOmegaWallFunction` and 2 more |  |
| `calculated` | validated | `bc_row_interFoam_calculated`, `interfoam_write_core_ras`, `interfoam_write_tutorial_angledDuct` |  |
| `codedFixedValue` | validated | `bc_row_interFoam_codedFixedValue` and 1 more |  |
| `codedMixed` | validated | `bc_row_interFoam_codedMixed` and 1 more |  |
| `constantAlphaContactAngle` | validated | `bc_row_interFoam_constantAlphaContactAngle`, `interfoam_write_tutorial_capillaryRise`, `interfoam_capillaryrise_vs_openfoam`, and 1 more | no `limit` entry refused |
| `copiedFixedValue` | validated | `bc_row_interFoam_copiedFixedValue` |  |
| `cyclic` | validated | `bc_row_interFoam_cyclic` |  |
| `cyclicACMI` | validated | `bc_row_interFoam_cyclicACMI` | an AMI key (`AMIMethod`, `requireMatch`, `lowWeightCorrection`, `rotationAngle`, ...) at a value other than its default refused by name at the mesh read |
| `cyclicAMI` | validated | `bc_row_interFoam_cyclicAMI` and 1 more | an AMI key (`AMIMethod`, `requireMatch`, `lowWeightCorrection`, `rotationAngle`, ...) at a value other than its default refused by name at the mesh read (`bc_row_interFoam_cyclicAMI_amiKeys`) |
| `cyclicPeriodicAMI` | validated | `bc_row_interFoam_cyclicPeriodicAMI` | an AMI key (`AMIMethod`, `requireMatch`, `lowWeightCorrection`, `rotationAngle`, ...) at a value other than its default refused by name at the mesh read |
| `cyclicSlip` | validated | `bc_row_interFoam_cyclicSlip` |  |
| `cylindricalInletVelocity` | validated | `bc_row_interFoam_cylindricalInletVelocity` |  |
| `directionMixed` | validated | `bc_row_interFoam_directionMixed` and 1 more |  |
| `dynamicAlphaContactAngle` | validated | `bc_row_interFoam_dynamicAlphaContactAngle` |  |
| `empty` | validated | `bc_row_interFoam_empty` |  |
| `epsilonWallFunction` | validated | `bc_row_interFoam_epsilonWallFunction`, `interfoam_write_core_ras`, `interfoam_write_tutorial_angledDuct`, and 4 more |  |
| `exprFixedValue` | validated | `bc_row_interFoam_exprFixedValue` |  |
| `exprMixed` | validated | `bc_row_interFoam_exprMixed` and 1 more |  |
| `extrapolatedCalculated` | validated | `bc_row_interFoam_extrapolatedCalculated` |  |
| `fan` | validated | `bc_row_interFoam_fan` and 3 more |  |
| `fanPressure` | validated | `bc_row_interFoam_fanPressure` and 3 more |  |
| `fixedFluxExtrapolatedPressure` | validated | `bc_row_interFoam_fixedFluxExtrapolatedPressure` |  |
| `fixedFluxPressure` | validated | `interfoam_dambreak_vs_openfoam`, `interfoam_write_tutorial_capillaryRise`, `interfoam_write_core_values`, `interfoam_write_core_ras` | MRF + fixedFluxPressure refused |
| `fixedGradient` | validated | `bc_row_interFoam_fixedGradient` |  |
| `fixedInternalValue` | validated | `bc_row_interFoam_fixedInternalValue` |  |
| `fixedJump` | validated | `bc_row_interFoam_fixedJump` |  |
| `fixedJumpAMI` | validated | `bc_row_interFoam_fixedJumpAMI` and 1 more |  |
| `fixedMean` | validated | `bc_row_interFoam_fixedMean` |  |
| `fixedMeanOutletInlet` | validated | `bc_row_interFoam_fixedMeanOutletInlet` |  |
| `fixedNormalInletOutletVelocity` | validated | `bc_row_interFoam_fixedNormalInletOutletVelocity` |  |
| `fixedNormalSlip` | validated | `bc_row_interFoam_fixedNormalSlip` |  |
| `fixedProfile` | validated | `bc_row_interFoam_fixedProfile` and 1 more |  |
| `fixedShearStress` | validated | `bc_row_interFoam_fixedShearStress` |  |
| `fixedValue` | validated | `bc_row_interFoam_fixedValue`, `interfoam_write_core_waterchannel` |  |
| `flowRateInletVelocity` | validated | `bc_row_interFoam_flowRateInletVelocity`, `interfoam_write_tutorial_angledDuct`, `interfoam_angledduct_vs_openfoam`, `interfoam_write_core_waterchannel`, and 4 more | only constant Function1 rates are used and gated |
| `flowRateOutletVelocity` | validated | `bc_row_interFoam_flowRateOutletVelocity` and 1 more |  |
| `fluxCorrectedVelocity` | validated | `bc_row_interFoam_fluxCorrectedVelocity` |  |
| `freestream` | validated | `bc_row_interFoam_freestream` and 2 more |  |
| `freestreamPressure` | validated | `bc_row_interFoam_freestreamPressure` and 2 more |  |
| `freestreamVelocity` | validated | `bc_row_interFoam_freestreamVelocity` and 1 more |  |
| `inletOutlet` | validated | `bc_row_interFoam_inletOutlet`, `interfoam_write_core_values`, `interfoam_write_core_ras` | a flux other than phi/rhoPhi named on the patch refused; device runs rhoPhi (device_flux_rhoPhi, device_Uflux_rhoPhi) |
| `interfaceCompression` | validated | `bc_row_interFoam_interfaceCompression` |  |
| `interstitialInletVelocity` | validated | `bc_row_interFoam_interstitialInletVelocity` |  |
| `kLowReWallFunction` | validated | `bc_row_interFoam_kLowReWallFunction` and 2 more |  |
| `kqRWallFunction` | validated | `bc_row_interFoam_kqRWallFunction`, `interfoam_write_core_ras`, `interfoam_write_core_waterchannel` |  |
| `mapped` | validated | `bc_row_interFoam_mapped` and 6 more |  |
| `mappedField` | validated | `bc_row_interFoam_mappedField` and 1 more | the `sampleDatabase`, `sampleWorld` variants need a model brae does not port: excluded, not counted |
| `mappedFixedInternalValue` | validated | `bc_row_interFoam_mappedFixedInternalValue` and 2 more |  |
| `mappedFixedPushedInternalValue` | validated | `bc_row_interFoam_mappedFixedPushedInternalValue` and 2 more |  |
| `mappedFlowRate` | validated | `bc_row_interFoam_mappedFlowRate` |  |
| `mappedMixed` | validated | `bc_row_interFoam_mappedMixed` and 1 more | the `meshAMI` sample mode runs but is not counted: 1.06e-08 off OpenFOAM, over the 1e-8 bound, where the pressure solve stops rather than in the sampling (tests/bc_rows/red.txt) |
| `mappedMixedField` | validated | `bc_row_interFoam_mappedMixedField` | `requireMatch false` runs but is not counted: 1.06e-08 off OpenFOAM, over the 1e-8 bound, where the pressure solve stops rather than in the sampling (tests/bc_rows/red.txt); the `sampleDatabase`, `sampleWorld` variants need a model brae does not port: excluded, not counted |
| `mappedVelocityFlux` | validated | `bc_row_interFoam_mappedVelocityFlux` and 2 more |  |
| `matchedFlowRateOutletVelocity` | validated | `bc_row_interFoam_matchedFlowRateOutletVelocity` |  |
| `mixed` | validated | `bc_row_interFoam_mixed` |  |
| `movingWallVelocity` | validated | `bc_row_interFoam_movingWallVelocity`, `interfoam_write_tutorial_sloshingTank2D` |  |
| `nonuniformTransformCyclic` | validated | `bc_row_interFoam_nonuniformTransformCyclic` |  |
| `noSlip` | validated | `bc_row_interFoam_noSlip`, `interfoam_write_core_values`, `interfoam_write_core_ras` |  |
| `nutkRoughWallFunction` | validated | `bc_row_interFoam_nutkRoughWallFunction`, `interfoam_write_tutorial_DTCHull_device`, and 1 more | under kEpsilon refused by name; SST entry checks sst_nutkRough*; device runs it under SST (arm device_sstNutkRough) |
| `nutkWallFunction` | validated | `bc_row_interFoam_nutkWallFunction`, `interfoam_write_core_ras`, `interfoam_write_core_waterchannel`, and 2 more |  |
| `nutLowReWallFunction` | validated | `bc_row_interFoam_nutLowReWallFunction` |  |
| `nutTabulatedWallFunction` | validated | `bc_row_interFoam_nutTabulatedWallFunction` and 1 more |  |
| `nutUBlendedWallFunction` | validated | `bc_row_interFoam_nutUBlendedWallFunction` and 1 more |  |
| `nutURoughWallFunction` | validated | `bc_row_interFoam_nutURoughWallFunction` and 1 more |  |
| `nutUSpaldingWallFunction` | validated | `bc_row_interFoam_nutUSpaldingWallFunction` and 2 more |  |
| `nutUWallFunction` | validated | `bc_row_interFoam_nutUWallFunction` and 2 more |  |
| `omegaWallFunction` | validated | `bc_row_interFoam_omegaWallFunction`, `interfoam_write_core_waterchannel`, `interfoam_write_tutorial_motorBike_device`, and 3 more | every `blending` compared (`bc_row_interFoam_omegaWallFunction_blending`); under kOmegaSST a wall without omegaWallFunction refused (sst_wallWithoutOmegaWF) |
| `oscillatingDisplacement` | validated | `bc_row_interFoam_oscillatingDisplacement` | a case-solver row (above the table) |
| `outletInlet` | validated | `bc_row_interFoam_outletInlet` |  |
| `outletMappedUniformInlet` | validated | `bc_row_interFoam_outletMappedUniformInlet` and 1 more |  |
| `outletPhaseMeanVelocity` | validated | `interfoam_dtchull_ras_device`, `interfoam_refusals`, `interfoam_write_tutorial_DTCHull_device` | no Umean/value, another alpha, a dry patch refused; device runs (arm device_opmv) |
| `partialSlip` | validated | `bc_row_interFoam_partialSlip` |  |
| `permeableAlphaPressureInletOutletVelocity` | validated | `bc_row_interFoam_permeableAlphaPressureInletOutletVelocity_alpha`, `interfoam_write_tutorial_damBreakPermeable`, `interfoam_permeable_vs_openfoam` | mass flux, p table, no p, another alpha refused; device runs on static and moving meshes (device_permeable, device_permeable_moving) |
| `phaseHydrostaticPressure` | validated | `bc_row_interFoam_phaseHydrostaticPressure` |  |
| `plenumPressure` | validated | `bc_row_interFoam_plenumPressure` and 1 more |  |
| `porousBafflePressure` | validated | `bc_row_interFoam_porousBafflePressure`, `interfoam_write_tutorial_damBreakPorousBaffle`, and 1 more | its row holds it within the rows' 1e-8 bound, its `uniformJump` arm too; the damBreakLeakage tutorial's bound, 3e-06/4e-06, is weak |
| `pressureDirectedInletOutletVelocity` | validated | `bc_row_interFoam_pressureDirectedInletOutletVelocity` |  |
| `pressureDirectedInletVelocity` | validated | `bc_row_interFoam_pressureDirectedInletVelocity` |  |
| `pressureInletOutletParSlipVelocity` | validated | `bc_row_interFoam_pressureInletOutletParSlipVelocity` |  |
| `pressureInletOutletVelocity` | validated | `bc_row_interFoam_pressureInletOutletVelocity`, `interfoam_write_core_values`, `interfoam_write_core_ras`, `interfoam_dtchullmoving_vs_openfoam` | tangentialVelocity: bare entry refused (piov_tangential_bare), refused on a refining mesh; device runs it |
| `pressureInletUniformVelocity` | validated | `bc_row_interFoam_pressureInletUniformVelocity` |  |
| `pressureInletVelocity` | validated | `bc_row_interFoam_pressureInletVelocity` |  |
| `pressureNormalInletOutletVelocity` | validated | `bc_row_interFoam_pressureNormalInletOutletVelocity` |  |
| `pressurePIDControlInletVelocity` | validated | `bc_row_interFoam_pressurePIDControlInletVelocity` |  |
| `prghPermeableAlphaTotalPressure` | validated | `bc_row_interFoam_prghPermeableAlphaTotalPressure`, `interfoam_write_tutorial_damBreakPermeable`, `interfoam_permeable_vs_openfoam`, and 1 more | p table / other alpha refused |
| `prghPressure` | validated | `bc_row_interFoam_prghPressure` |  |
| `prghTotalPressure` | validated | `bc_row_interFoam_prghTotalPressure` |  |
| `rotatingPressureInletOutletVelocity` | validated | `bc_row_interFoam_rotatingPressureInletOutletVelocity` |  |
| `rotatingTotalPressure` | validated | `bc_row_interFoam_rotatingTotalPressure` and 1 more |  |
| `rotatingWallVelocity` | validated | `bc_row_interFoam_rotatingWallVelocity`, `interfoam_write_tutorial_mixerVesselAMI_device` |  |
| `scaledFixedValue` | validated | `bc_row_interFoam_scaledFixedValue` |  |
| `sixDoFRigidBodyDisplacement` | implemented, outside the approved scope | none | compared with OpenFOAM by `interfoam_sixdof_vs_openfoam` only with the case's own linear solvers and, on the device arm, a body-load switch that is not the default; no default-path comparison yet |
| `slip` | validated | `bc_row_interFoam_slip`, `interfoam_write_tutorial_angledDuct` |  |
| `solidBodyMotionDisplacement` | validated | `bc_row_interFoam_solidBodyMotionDisplacement` | a case-solver row (above the table); the `solidBodyMotionFunction` variant needs a model brae does not port: excluded, not counted |
| `surfaceDisplacement` | validated | `bc_row_interFoam_surfaceDisplacement` |  |
| `surfaceNormalFixedValue` | validated | `bc_row_interFoam_surfaceNormalFixedValue` |  |
| `surfaceSlipDisplacement` | validated | `bc_row_interFoam_surfaceSlipDisplacement` | a case-solver row (above the table) |
| `swirlFanVelocity` | validated | `bc_row_interFoam_swirlFanVelocity` and 3 more |  |
| `swirlFlowRateInletVelocity` | validated | `bc_row_interFoam_swirlFlowRateInletVelocity` |  |
| `swirlInletVelocity` | validated | `bc_row_interFoam_swirlInletVelocity` and 2 more |  |
| `symmetry` | validated | `bc_row_interFoam_symmetry` |  |
| `symmetryPlane` | validated | `bc_row_interFoam_symmetryPlane` |  |
| `syringePressure` | validated | `bc_row_interFoam_syringePressure` |  |
| `timeVaryingAlphaContactAngle` | validated | `bc_row_interFoam_timeVaryingAlphaContactAngle` |  |
| `timeVaryingMappedFixedValue` | validated | `bc_row_interFoam_timeVaryingMappedFixedValue` and 4 more |  |
| `timeVaryingUniformFixedValue` | validated | `bc_row_interFoam_timeVaryingUniformFixedValue` | a case-solver row (above the table) |
| `totalPressure` | validated | `bc_row_interFoam_totalPressure`, `interfoam_write_core_values`, `interfoam_write_core_ras` | expression p0/uniformValue forms refused at start-up (see uniformFixedValue) |
| `translatingWallVelocity` | validated | `bc_row_interFoam_translatingWallVelocity` |  |
| `turbulentDFSEMInlet` | validated | `bc_row_interFoam_turbulentDFSEMInlet` |  |
| `turbulentDigitalFilterInlet` | validated | `bc_row_interFoam_turbulentDigitalFilterInlet` |  |
| `turbulentInlet` | validated | `bc_row_interFoam_turbulentInlet` |  |
| `turbulentIntensityKineticEnergyInlet` | validated | `interfoam_refusals`, `interfoam_write_turb_inlet_dam_break`, `interfoam_write_turb_inlet_water_channel`, `interfoam_write_tutorial_angledDuct`, and 2 more | under kEpsilon; refused by name under kOmegaSST (6.3e-05 in k at a wall/inlet corner, not localised) and under LES kEqn |
| `turbulentMixingLengthDissipationRateInlet` | validated | `bc_row_interFoam_turbulentMixingLengthDissipationRateInlet`, `interfoam_write_tutorial_angledDuct`, `interfoam_angledduct_vs_openfoam`, `interfoam_write_turb_inlet_dam_break` |  |
| `turbulentMixingLengthFrequencyInlet` | validated | `bc_row_interFoam_turbulentMixingLengthFrequencyInlet` |  |
| `uncoupledSixDoFRigidBodyDisplacement` | implemented, outside the approved scope | none | compared with OpenFOAM by `interfoam_sixdof_vs_openfoam` only with the case's own linear solvers and, on the device arm, a body-load switch that is not the default; no default-path comparison yet |
| `uniformDensityHydrostaticPressure` | validated | `bc_row_interFoam_uniformDensityHydrostaticPressure` |  |
| `uniformFixedGradient` | validated | `bc_row_interFoam_uniformFixedGradient` |  |
| `uniformFixedValue` | validated | `bc_row_interFoam_uniformFixedValue`, `interfoam_write_tutorial_motorBike_device`, `interfoam_motorbike_vs_openfoam`, and 1 more | on U, a `table` of time updated at the momentum assembly (`bc_row_interFoam_uniformFixedValue_tableBounds`); another non-constant form, and an `expression` uniformValue, refused by name |
| `uniformInletOutlet` | validated | `bc_row_interFoam_uniformInletOutlet` |  |
| `uniformInterpolatedDisplacement` | validated | `bc_row_interFoam_uniformInterpolatedDisplacement` | a case-solver row (above the table) |
| `uniformJump` | validated | `bc_row_interFoam_uniformJump` and 1 more |  |
| `uniformJumpAMI` | validated | `bc_row_interFoam_uniformJumpAMI` |  |
| `uniformMixed` | validated | `bc_row_interFoam_uniformMixed` |  |
| `uniformNormalFixedValue` | validated | `bc_row_interFoam_uniformNormalFixedValue` |  |
| `uniformTotalPressure` | validated | `bc_row_interFoam_uniformTotalPressure_p0Sine` and 2 more |  |
| `variableHeightFlowRate` | validated | `bc_row_interFoam_variableHeightFlowRate`, `interfoam_write_tutorial_weirOverflow`, `interfoam_weiroverflow_vs_openfoam` | the clipping branches compared at lowerBound 0.3 and upperBound 0.7 (`bc_row_interFoam_variableHeightFlowRate`); every tutorial uses 0 and 1, which leave them idle |
| `variableHeightFlowRateInletVelocity` | validated | `bc_row_interFoam_variableHeightFlowRateInletVelocity`, `interfoam_write_tutorial_weirOverflow`, `interfoam_weiroverflow_vs_openfoam` |  |
| `waveAlpha` | validated | `bc_row_interFoam_waveAlpha`, `interfoam_write_tutorial_cnoidal`, `interfoam_waves_vs_openfoam` | waveDict other than constant/waveProperties, a missing waveProperties entry, no `value` refused; a case-solver row (above the table) |
| `waveDisplacement` | validated | `bc_row_interFoam_waveDisplacement` | a case-solver row (above the table) |
| `waveMaker` | validated | `bc_row_interFoam_waveMaker` | a case-solver row (above the table) |
| `waveVelocity` | validated | `bc_row_interFoam_waveVelocity`, `interfoam_write_tutorial_waveMakerFlap`, `interfoam_waves_vs_openfoam` | as waveAlpha; a case-solver row (above the table) |
| `wedge` | validated | `interfoam_les_les` |  |
| `zeroFixedValue` | validated | `bc_row_interFoam_zeroFixedValue` | a case-solver row (above the table) |
| `zeroGradient` | validated | `bc_row_interFoam_zeroGradient`, `interfoam_write_core_values`, `interfoam_write_core_ras` |  |

Excluded, 15:

- point motion, in the scope (5): `edgeSlipDisplacement`, `exprValue`, `pointAttraction`, `value`, which OpenFOAM stops
  on under an fv motion solver; `lumpedPointDisplacement`, which OpenFOAM runs with `libs (lumpedPointMotion)` and whose
  lumpedPointMovement model brae does not port
- unported model (2): `angularOscillatingVelocity`, `oscillatingVelocity`
- unported component (5): `adjointOutletFlux`, `adjointZeroInlet`, `externalCoupled`, `velocityFilmShell`,
  `vibrationShell`
- does not apply (1): `cellMotion`
- parallel-only (2): `processor`, `processorCyclic`

## rhoCentralFoam

171 rows: 133 validated and 6 partial, all in the scope, and 32 excluded.

Two of the tutorial gates are registered known-red: `rho_central_nozzle_vs_openfoam` and
`rho_central_moving_vs_openfoam` (tests/cmake/solver_rhocentralfoam.cmake). `rho_central_wedge_vs_openfoam`'s host
reference arm is a registered environment red (tests/data/rho_central_env_red.tsv), and every CUDA arm passes. These
gates run inletOutlet, movingWallVelocity, noSlip, pressureInletOutletVelocity, totalPressure, totalTemperature,
waveTransmissive, fixedValue and slip too, but the rows below cite the tests that pass; only `wedge` rests on the wedge
gate, through its CUDA arms.

| Condition | Status | Tests | Supported variants and notes |
|---|---|---|---|
| `acousticWaveTransmissive` | validated | `bc_row_rhoCentralFoam_acousticWaveTransmissive` |  |
| `activeBaffleVelocity` | validated | `bc_row_rhoCentralFoam_activeBaffleVelocity` |  |
| `activePressureForceBaffleVelocity` | validated | `bc_row_rhoCentralFoam_activePressureForceBaffleVelocity` |  |
| `advective` | validated | `bc_row_rhoCentralFoam_advective` |  |
| `angularOscillatingVelocity` | validated | `bc_row_rhoCentralFoam_angularOscillatingVelocity` |  |
| `atmBoundaryLayerInletK` | validated | `bc_row_rhoCentralFoam_atmBoundaryLayerInletK` and 1 more |  |
| `atmBoundaryLayerInletOmega` | validated | `bc_row_rhoCentralFoam_atmBoundaryLayerInletOmega` |  |
| `atmBoundaryLayerInletVelocity` | validated | `bc_row_rhoCentralFoam_atmBoundaryLayerInletVelocity` |  |
| `atmNutkWallFunction` | validated | `bc_row_rhoCentralFoam_atmNutkWallFunction` and 3 more |  |
| `atmNutUWallFunction` | validated | `bc_row_rhoCentralFoam_atmNutUWallFunction` and 3 more |  |
| `atmNutWallFunction` | validated | `bc_row_rhoCentralFoam_atmNutWallFunction` and 2 more |  |
| `atmOmegaWallFunction` | validated | `bc_row_rhoCentralFoam_atmOmegaWallFunction` and 2 more |  |
| `calculated` | validated | `bc_row_rhoCentralFoam_calculated` |  |
| `codedFixedValue` | validated | `bc_row_rhoCentralFoam_codedFixedValue` and 1 more |  |
| `codedMixed` | validated | `bc_row_rhoCentralFoam_codedMixed` and 1 more |  |
| `compressible::alphatJayatillekeWallFunction` | validated | `bc_row_rhoCentralFoam_compressible_alphatJayatillekeWallFunction` and 1 more |  |
| `compressible::alphatWallFunction` | validated | `bc_row_rhoCentralFoam_compressible_alphatWallFunction` and 1 more |  |
| `compressible::thermalBaffle1D<hConstSolidThermoPhysics>` | validated | `bc_row_rhoCentralFoam_compressible_thermalBaffle1D<hConstSolidThermoPhysics>` |  |
| `compressible::thermalBaffle1D<hPowerSolidThermoPhysics>` | validated | `bc_row_rhoCentralFoam_compressible_thermalBaffle1D<hPowerSolidThermoPhysics>` |  |
| `compressible::turbulentTemperatureCoupledBaffleMixed` | validated | `bc_row_rhoCentralFoam_compressible_turbulentTemperatureCoupledBaffleMixed` and 5 more |  |
| `compressible::turbulentTemperatureRadCoupledMixed` | validated | `bc_row_rhoCentralFoam_compressible_turbulentTemperatureRadCoupledMixed` and 5 more |  |
| `convectiveHeatTransfer` | validated | `bc_row_rhoCentralFoam_convectiveHeatTransfer` |  |
| `copiedFixedValue` | validated | `bc_row_rhoCentralFoam_copiedFixedValue` |  |
| `cyclic` | validated | `bc_row_rhoCentralFoam_cyclic` |  |
| `cyclicACMI` | validated | `bc_row_rhoCentralFoam_cyclicACMI` | a translational pair; a rotational one refused by name; an AMI key (`AMIMethod`, `requireMatch`, `lowWeightCorrection`, `rotationAngle`, ...) at a value other than its default refused by name at the mesh read |
| `cyclicAMI` | validated | `bc_row_rhoCentralFoam_cyclicAMI` and 1 more | a translational pair; a rotational one refused by name; an AMI key (`AMIMethod`, `requireMatch`, `lowWeightCorrection`, `rotationAngle`, ...) at a value other than its default refused by name at the mesh read (`bc_row_rhoCentralFoam_cyclicAMI_amiKeys`) |
| `cyclicPeriodicAMI` | validated | `bc_row_rhoCentralFoam_cyclicPeriodicAMI` | a translational period; a rotational one refused by name; an AMI key (`AMIMethod`, `requireMatch`, `lowWeightCorrection`, `rotationAngle`, ...) at a value other than its default refused by name at the mesh read |
| `cyclicSlip` | validated | `bc_row_rhoCentralFoam_cyclicSlip` |  |
| `cylindricalInletVelocity` | validated | `bc_row_rhoCentralFoam_cylindricalInletVelocity` |  |
| `directionMixed` | validated | `bc_row_rhoCentralFoam_directionMixed` |  |
| `empty` | validated | `bc_row_rhoCentralFoam_empty` |  |
| `exprFixedValue` | validated | `bc_row_rhoCentralFoam_exprFixedValue` |  |
| `exprMixed` | validated | `bc_row_rhoCentralFoam_exprMixed` and 1 more |  |
| `externalWallHeatFluxTemperature` | validated | `bc_row_rhoCentralFoam_externalWallHeatFluxTemperature` and 7 more |  |
| `extrapolatedCalculated` | validated | `bc_row_rhoCentralFoam_extrapolatedCalculated` |  |
| `fan` | partial | `bc_row_rhoCentralFoam_fan` and 1 more | carried on T across a cyclic (the energy jump, its modes compared) and on p across a cyclic, where `swirlFanVelocity` on U reads it (`bc_row_rhoCentralFoam_swirlFanVelocity`); on U refused by name |
| `fanPressure` | validated | `bc_row_rhoCentralFoam_fanPressure` and 5 more |  |
| `fixedGradient` | validated | `bc_row_rhoCentralFoam_fixedGradient` |  |
| `fixedInternalValue` | validated | `bc_row_rhoCentralFoam_fixedInternalValue` |  |
| `fixedJump` | partial | `bc_row_rhoCentralFoam_fixedJump` | carried on T across a cyclic (the energy jump) and compared there; on p or U refused by name: rhoCentralFoam builds p from rho and psi and interpolates rho, rhoU, rPsi and e, so a jump on p or U would not reach its fluxes |
| `fixedJumpAMI` | partial | `bc_row_rhoCentralFoam_fixedJumpAMI` | carried on T across a cyclicAMI (the energy jump) and compared there; on p or U refused by name: rhoCentralFoam builds p from rho and psi and interpolates rho, rhoU, rPsi and e, so a jump on p or U would not reach its fluxes |
| `fixedMean` | validated | `bc_row_rhoCentralFoam_fixedMean` |  |
| `fixedMeanOutletInlet` | validated | `bc_row_rhoCentralFoam_fixedMeanOutletInlet` |  |
| `fixedNormalInletOutletVelocity` | validated | `bc_row_rhoCentralFoam_fixedNormalInletOutletVelocity` |  |
| `fixedNormalSlip` | validated | `bc_row_rhoCentralFoam_fixedNormalSlip` |  |
| `fixedProfile` | validated | `bc_row_rhoCentralFoam_fixedProfile` and 1 more |  |
| `fixedShearStress` | validated | `bc_row_rhoCentralFoam_fixedShearStress` |  |
| `fixedValue` | validated | `bc_row_rhoCentralFoam_fixedValue`, `rho_central_forwardstep_vs_openfoam`, `rho_central_lts_vs_openfoam` |  |
| `flowRateInletVelocity` | validated | `bc_row_rhoCentralFoam_flowRateInletVelocity` and 3 more |  |
| `flowRateOutletVelocity` | validated | `bc_row_rhoCentralFoam_flowRateOutletVelocity` and 1 more |  |
| `fluxCorrectedVelocity` | validated | `bc_row_rhoCentralFoam_fluxCorrectedVelocity` |  |
| `freestream` | validated | `bc_row_rhoCentralFoam_freestream` and 2 more |  |
| `freestreamPressure` | validated | `bc_row_rhoCentralFoam_freestreamPressure` and 1 more |  |
| `freestreamVelocity` | validated | `bc_row_rhoCentralFoam_freestreamVelocity` and 1 more |  |
| `humidityTemperatureCoupledMixed` | validated | `bc_row_rhoCentralFoam_humidityTemperatureCoupledMixed` and 3 more | the `mode` variant needs a model brae does not port: excluded, not counted |
| `inletOutlet` | validated | `rho_central_forwardstep_vs_openfoam`, `rho_central_refusals` | no inletValue, or phi other than phi, refused |
| `inletOutletTotalTemperature` | validated | `bc_row_rhoCentralFoam_inletOutletTotalTemperature` |  |
| `kLowReWallFunction` | validated | `bc_row_rhoCentralFoam_kLowReWallFunction` and 2 more |  |
| `kqRWallFunction` | validated | `bc_row_rhoCentralFoam_kqRWallFunction` |  |
| `lumpedMassWallTemperature` | validated | `bc_row_rhoCentralFoam_lumpedMassWallTemperature` |  |
| `mapped` | validated | `bc_row_rhoCentralFoam_mapped` and 3 more |  |
| `mappedField` | validated | `bc_row_rhoCentralFoam_mappedField` and 1 more | the `sampleDatabase`, `sampleWorld` variants need a model brae does not port: excluded, not counted |
| `mappedFixedInternalValue` | validated | `bc_row_rhoCentralFoam_mappedFixedInternalValue` and 2 more |  |
| `mappedFixedPushedInternalValue` | validated | `bc_row_rhoCentralFoam_mappedFixedPushedInternalValue` and 2 more |  |
| `mappedFlowRate` | validated | `bc_row_rhoCentralFoam_mappedFlowRate` |  |
| `mappedMixed` | validated | `bc_row_rhoCentralFoam_mappedMixed` and 2 more |  |
| `mappedMixedField` | validated | `bc_row_rhoCentralFoam_mappedMixedField` and 1 more | the `sampleDatabase`, `sampleWorld` variants need a model brae does not port: excluded, not counted |
| `mappedVelocityFlux` | validated | `bc_row_rhoCentralFoam_mappedVelocityFlux` and 2 more |  |
| `matchedFlowRateOutletVelocity` | validated | `bc_row_rhoCentralFoam_matchedFlowRateOutletVelocity` and 1 more |  |
| `maxwellSlipU` | validated | `bc_row_rhoCentralFoam_maxwellSlipU`, `rho_central_lts_vs_openfoam`, and 1 more |  |
| `mixed` | validated | `bc_row_rhoCentralFoam_mixed` |  |
| `movingWallVelocity` | validated | `bc_row_rhoCentralFoam_movingWallVelocity` |  |
| `nonuniformTransformCyclic` | validated | `bc_row_rhoCentralFoam_nonuniformTransformCyclic` |  |
| `noSlip` | validated | `bc_row_rhoCentralFoam_noSlip` |  |
| `nutkRoughWallFunction` | validated | `bc_row_rhoCentralFoam_nutkRoughWallFunction` and 1 more |  |
| `nutkWallFunction` | validated | `bc_row_rhoCentralFoam_nutkWallFunction` and 2 more |  |
| `nutLowReWallFunction` | validated | `bc_row_rhoCentralFoam_nutLowReWallFunction` |  |
| `nutTabulatedWallFunction` | validated | `bc_row_rhoCentralFoam_nutTabulatedWallFunction` and 1 more |  |
| `nutUBlendedWallFunction` | validated | `bc_row_rhoCentralFoam_nutUBlendedWallFunction` and 1 more |  |
| `nutURoughWallFunction` | validated | `bc_row_rhoCentralFoam_nutURoughWallFunction` and 1 more |  |
| `nutUSpaldingWallFunction` | validated | `bc_row_rhoCentralFoam_nutUSpaldingWallFunction` and 2 more |  |
| `nutUWallFunction` | validated | `bc_row_rhoCentralFoam_nutUWallFunction` and 2 more |  |
| `omegaWallFunction` | validated | `bc_row_rhoCentralFoam_omegaWallFunction` and 3 more |  |
| `oscillatingVelocity` | validated | `bc_row_rhoCentralFoam_oscillatingVelocity` |  |
| `outletInlet` | validated | `bc_row_rhoCentralFoam_outletInlet_supersonic` |  |
| `outletMachNumberPressure` | validated | `bc_row_rhoCentralFoam_outletMachNumberPressure` |  |
| `outletMappedUniformInlet` | validated | `bc_row_rhoCentralFoam_outletMappedUniformInlet` and 1 more |  |
| `outletMappedUniformInletHeatAddition` | validated | `bc_row_rhoCentralFoam_outletMappedUniformInletHeatAddition` and 1 more |  |
| `partialSlip` | validated | `bc_row_rhoCentralFoam_partialSlip` |  |
| `permeableAlphaPressureInletOutletVelocity` | validated | `bc_row_rhoCentralFoam_permeableAlphaPressureInletOutletVelocity` |  |
| `plenumPressure` | validated | `bc_row_rhoCentralFoam_plenumPressure` and 1 more |  |
| `porousBafflePressure` | partial | `bc_row_rhoCentralFoam_porousBafflePressure` | carried on T across a cyclic (the energy jump) and compared there; on p or U refused by name: rhoCentralFoam builds p from rho and psi and interpolates rho, rhoU, rPsi and e, so a jump on p or U would not reach its fluxes |
| `pressureDirectedInletOutletVelocity` | validated | `bc_row_rhoCentralFoam_pressureDirectedInletOutletVelocity` |  |
| `pressureDirectedInletVelocity` | validated | `bc_row_rhoCentralFoam_pressureDirectedInletVelocity` |  |
| `pressureInletOutletParSlipVelocity` | validated | `bc_row_rhoCentralFoam_pressureInletOutletParSlipVelocity` |  |
| `pressureInletOutletVelocity` | validated | `bc_row_rhoCentralFoam_pressureInletOutletVelocity`, `rho_central_piov_vs_openfoam` |  |
| `pressureInletUniformVelocity` | validated | `bc_row_rhoCentralFoam_pressureInletUniformVelocity` |  |
| `pressureInletVelocity` | validated | `bc_row_rhoCentralFoam_pressureInletVelocity` |  |
| `pressureNormalInletOutletVelocity` | validated | `bc_row_rhoCentralFoam_pressureNormalInletOutletVelocity` |  |
| `pressurePIDControlInletVelocity` | validated | `bc_row_rhoCentralFoam_pressurePIDControlInletVelocity` |  |
| `rotatingPressureInletOutletVelocity` | validated | `bc_row_rhoCentralFoam_rotatingPressureInletOutletVelocity` |  |
| `rotatingTotalPressure` | validated | `bc_row_rhoCentralFoam_rotatingTotalPressure` and 3 more |  |
| `rotatingWallVelocity` | validated | `bc_row_rhoCentralFoam_rotatingWallVelocity` |  |
| `scaledFixedValue` | validated | `bc_row_rhoCentralFoam_scaledFixedValue` |  |
| `slip` | validated | `bc_row_rhoCentralFoam_slip`, `rho_central_forwardstep_vs_openfoam` |  |
| `smoluchowskiJumpT` | validated | `rho_central_lts_vs_openfoam`, `rho_central_refusals` |  |
| `supersonicFreestream` | validated | `bc_row_rhoCentralFoam_supersonicFreestream` |  |
| `surfaceNormalFixedValue` | validated | `bc_row_rhoCentralFoam_surfaceNormalFixedValue` |  |
| `swirlFanVelocity` | validated | `bc_row_rhoCentralFoam_swirlFanVelocity` and 1 more |  |
| `swirlFlowRateInletVelocity` | validated | `bc_row_rhoCentralFoam_swirlFlowRateInletVelocity` |  |
| `swirlInletVelocity` | validated | `bc_row_rhoCentralFoam_swirlInletVelocity` and 2 more |  |
| `symmetry` | validated | `bc_row_rhoCentralFoam_symmetry` |  |
| `symmetryPlane` | validated | `rho_central_forwardstep_vs_openfoam` |  |
| `syringePressure` | validated | `bc_row_rhoCentralFoam_syringePressure` |  |
| `timeVaryingMappedFixedValue` | validated | `bc_row_rhoCentralFoam_timeVaryingMappedFixedValue` and 4 more |  |
| `timeVaryingUniformFixedValue` | validated | `bc_row_rhoCentralFoam_timeVaryingUniformFixedValue` |  |
| `totalFlowRateAdvectiveDiffusive` | validated | `bc_row_rhoCentralFoam_totalFlowRateAdvectiveDiffusive` |  |
| `totalPressure` | validated | `bc_row_rhoCentralFoam_totalPressure_rhoU` and 2 more | incompressible form (rho none, psi none) refused by name; no p0 refused |
| `totalTemperature` | validated | `rho_central_refusals`, `total_bc_roundtrip_vs_openfoam` | no T0 refused |
| `translatingWallVelocity` | validated | `bc_row_rhoCentralFoam_translatingWallVelocity` |  |
| `turbulentDFSEMInlet` | validated | `bc_row_rhoCentralFoam_turbulentDFSEMInlet` |  |
| `turbulentDigitalFilterInlet` | validated | `bc_row_rhoCentralFoam_turbulentDigitalFilterInlet` |  |
| `turbulentInlet` | validated | `bc_row_rhoCentralFoam_turbulentInlet` |  |
| `turbulentIntensityKineticEnergyInlet` | validated | `bc_row_rhoCentralFoam_turbulentIntensityKineticEnergyInlet` |  |
| `turbulentMixingLengthFrequencyInlet` | validated | `bc_row_rhoCentralFoam_turbulentMixingLengthFrequencyInlet` |  |
| `uniformDensityHydrostaticPressure` | validated | `bc_row_rhoCentralFoam_uniformDensityHydrostaticPressure` |  |
| `uniformFixedGradient` | validated | `bc_row_rhoCentralFoam_uniformFixedGradient` |  |
| `uniformFixedValue` | validated | `bc_row_rhoCentralFoam_uniformFixedValue` and 2 more |  |
| `uniformInletOutlet` | validated | `bc_row_rhoCentralFoam_uniformInletOutlet` |  |
| `uniformJump` | partial | `bc_row_rhoCentralFoam_uniformJump` and 1 more | carried on T across a cyclic (the energy jump) and compared there; on p or U refused by name: rhoCentralFoam builds p from rho and psi and interpolates rho, rhoU, rPsi and e, so a jump on p or U would not reach its fluxes |
| `uniformJumpAMI` | partial | `bc_row_rhoCentralFoam_uniformJumpAMI` | carried on T across a cyclicAMI (the energy jump) and compared there; on p or U refused by name: rhoCentralFoam builds p from rho and psi and interpolates rho, rhoU, rPsi and e, so a jump on p or U would not reach its fluxes |
| `uniformMixed` | validated | `bc_row_rhoCentralFoam_uniformMixed` |  |
| `uniformNormalFixedValue` | validated | `bc_row_rhoCentralFoam_uniformNormalFixedValue` |  |
| `uniformTotalPressure` | validated | `bc_row_rhoCentralFoam_uniformTotalPressure_p0Sine` and 4 more |  |
| `wallHeatTransfer` | validated | `bc_row_rhoCentralFoam_wallHeatTransfer` and 1 more |  |
| `waveTransmissive` | validated | `bc_row_rhoCentralFoam_waveTransmissive` | on a field other than p, rho other than rho, lInf without fieldInf refused |
| `wedge` | validated | `rho_central_wedge_vs_openfoam` | every CUDA arm of `rho_central_wedge_vs_openfoam` passes; its host reference arm is a registered environment red (tests/data/rho_central_env_red.tsv) |
| `zeroFixedValue` | validated | `bc_row_rhoCentralFoam_zeroFixedValue` |  |
| `zeroGradient` | validated | `bc_row_rhoCentralFoam_zeroGradient`, `rho_central_shocktube_vs_openfoam` |  |

Excluded, 32:

- point motion, in the scope (2): `exprValue`, `value`, which OpenFOAM stops on under an fv motion solver
- unported model (17): `angularOscillatingDisplacement`, `atmBoundaryLayerInletEpsilon`, `atmEpsilonWallFunction`,
  `edgeSlipDisplacement`, `epsilonWallFunction`, `lumpedPointDisplacement`, `oscillatingDisplacement`,
  `pointAttraction`, `sixDoFRigidBodyDisplacement`, `solidBodyMotionDisplacement`, `surfaceDisplacement`,
  `surfaceSlipDisplacement`, `turbulentMixingLengthDissipationRateInlet`, `uncoupledSixDoFRigidBodyDisplacement`,
  `uniformInterpolatedDisplacement`, `waveDisplacement`, `waveMaker`
- unported component (6): `adjointOutletFlux`, `adjointZeroInlet`, `compressible::thermalShell`, `externalCoupled`,
  `externalCoupledTemperature`, `velocityFilmShell`
- does not apply (5): `cellMotion`, `fixedEnergy`, `fixedRho`, `gradientEnergy`, `mixedEnergy`
- parallel-only (2): `processor`, `processorCyclic`

## Tutorial conditions outside the scope

The stock tutorials use these conditions, which no row above validates:

| Solver | Condition | Fields | Tutorials | Why |
|---|---|---|---|---|
| pimpleFoam | `freeSurfacePressure` | p | laminar/contactAngleCavity, laminar/contaminatedDroplet2D, laminar/sloshing2D | unported component: finite-area interface tracking (interfaceTrackingFvMesh) |
| pimpleFoam | `freeSurfaceVelocity` | U | laminar/contactAngleCavity, laminar/contaminatedDroplet2D, laminar/sloshing2D | unported component: finite-area interface tracking (interfaceTrackingFvMesh) |
| pimpleFoam | `velocityFilmShell` | U | laminar/filmPanel0, laminar/inclinedPlaneFilm | unported component: the liquid film; stopped by the unsupported-type message, which names it |
| interFoam | `electrostaticDeposition` | electricPotential:V | RAS/electrostaticDeposition | not in the inventory: a condition on electricPotential:V, which only the electricPotential function object solves; that function object does not feed back into U and is skipped with a notice, so the flow runs and V is not read |
