# Boundary conditions

Boundary Compatibility V1 covers every boundary condition that the stock OpenFOAM v2412 tutorials use with the five public solvers. Each condition is compared against OpenFOAM on the solver's default path, by a registered test with a numeric bound and a control that fails when the condition is broken.

A condition is counted once per solver, whatever fields it is used on. A variant brae does not support stops at start-up and names itself; the **Supported variants** column says what runs.

| Solver | Conditions in the tutorials | Deferred | V1 scope | Validated |
|---|---|---|---|---|
| simpleFoam | 28 | 0 | 28 | 28 |
| pimpleFoam | 32 | 4 | 28 | 28 |
| rhoSimpleFoam | 19 | 0 | 19 | 19 |
| interFoam | 30 | 1 | 29 | 29 |
| rhoCentralFoam | 12 | 0 | 12 | 12 |
| **All five** | 121 | 5 | 116 | 116 |

## simpleFoam

| Condition | Fields | Gates | Supported variants |
|---|---|---|---|
| `atmBoundaryLayerInletEpsilon` | epsilon | `simple_atm_boundary_layer_vs_openfoam`, `turbinesiting_cuda_vs_openfoam`, `abl_vs_openfoam` | inletOutlet on the flux sign; non-constant Function1 entries refused |
| `atmBoundaryLayerInletK` | k | `simple_atm_boundary_layer_vs_openfoam`, `turbinesiting_cuda_vs_openfoam`, `abl_vs_openfoam` | inletOutlet on the flux sign; non-constant Function1 entries refused |
| `atmBoundaryLayerInletVelocity` | U | `simple_atm_boundary_layer_vs_openfoam`, `turbinesiting_cuda_vs_openfoam`, `abl_vs_openfoam` | inletOutlet on the flux sign, the log-law profile as refValue; non-constant Function1 entries refused |
| `atmNutkWallFunction` | nut | `simple_atm_boundary_layer_vs_openfoam`, `turbinesiting_cuda_vs_openfoam` | z0 per patch; one nut wall function per case |
| `calculated` | nut | `motorbike_tight_vs_openfoam`, `tutorial_squarebend`, `tutorial_vs_openfoam`, and 1 more |  |
| `codedFixedValue` | U | `coupledinterfacescheme_vs_openfoam` | coded p/k/epsilon would update at the momentum assembly, not at their own equation; no simpleFoam tutorial uses them |
| `epsilonWallFunction` | epsilon | `tutorial_turbulentflatplate_kepsilon`, `tutorial_vs_openfoam`, `tutorial_squarebend` |  |
| `fixedValue` | ReThetat, U, epsilon, f, gammaInt, k, nuTilda, omega, p, phit | `default_path_simplefoam_rotatingcylinders`, `tutorial_vs_openfoam`, `tutorial_rotatingcylinders`, and 1 more |  |
| `freestream` | nuTilda, nut | `sa_gradlimit_vs_openfoam`, `airfoil2d_sa_freestream_vs_openfoam` | freestream's freestreamBC sub-dictionary not carried; no tutorial uses it |
| `freestreamPressure` | p | `simple_freestream_stored_vs_openfoam`, `airfoil2d_sa_freestream_vs_openfoam` |  |
| `freestreamVelocity` | U | `simple_freestream_stored_vs_openfoam`, `airfoil2d_sa_freestream_vs_openfoam` |  |
| `inletOutlet` | U, epsilon, k, nuTilda, omega | `motorbike_tight_vs_openfoam`, `tutorial_squarebend`, `tutorial_vs_openfoam`, and 2 more | an inletOutlet without inletValue takes the patch value where OpenFOAM requires the key; no tutorial omits it |
| `kqRWallFunction` | k | `motorbike_tight_vs_openfoam`, `tutorial_squarebend`, `tutorial_vs_openfoam` |  |
| `noSlip` | U | `default_path_simplefoam_rotatingcylinders`, `tutorial_vs_openfoam`, `tutorial_rotatingcylinders`, and 1 more |  |
| `nutkWallFunction` | nut | `motorbike_tight_vs_openfoam`, `tutorial_turbulentflatplate_kepsilon`, `tutorial_vs_openfoam` |  |
| `nutLowReWallFunction` | nut | `tutorial_bump2d_spalartallmaras`, `tutorial_vs_openfoam`, `tutorial_bump2d_komegasst` |  |
| `nutUBlendedWallFunction` | nut | `tutorial_backwardfacingstep2d`, `tutorial_vs_openfoam` |  |
| `nutUSpaldingWallFunction` | nut | `tutorial_turbulentflatplate_komegasst`, `tutorial_vs_openfoam`, `sa_gradlimit_vs_openfoam`, and 2 more | one nut wall function per case; a second refused |
| `omegaWallFunction` | omega | `motorbike_tight_vs_openfoam`, `tutorial_turbulentflatplate_komegasst`, `tutorial_vs_openfoam`, and 1 more |  |
| `pressureInletOutletVelocity` | U | `simple_piov_vs_openfoam`, `simple_v2_restart_vs_openfoam`, `simple_update_points_vs_openfoam` | tangentialVelocity refused; a tilted piov not gated on simpleFoam (#91's tilted fix is gated on pimpleFoam) |
| `slip` | U, epsilon, k, nut, omega, p | `motorbike_tight_vs_openfoam`, `tutorial_turbulentflatplate_komegasst`, `tutorial_vs_openfoam`, and 1 more |  |
| `surfaceNormalFixedValue` | U | `simple_surface_normal_ramp_vs_openfoam` | refValue*nf*ramp(t) at the iteration's time; the ramp is written back for restarts |
| `timeVaryingMappedFixedValue` | U, epsilon, k | `tutorial_pitzdailyexptinlet`, `tutorial_vs_openfoam`, `tvm_planar_vs_openfoam` | more than one boundaryData time directory refused |
| `totalPressure` | p | `simple_v2_restart_vs_openfoam`, `simple_update_points_vs_openfoam` | non-constant p0 other than table refused; psi other than none refused |
| `turbulentIntensityKineticEnergyInlet` | k | `tutorial_squarebend`, `tutorial_vs_openfoam`, `coupledinterfacescheme_vs_openfoam`, and 2 more |  |
| `turbulentMixingLengthDissipationRateInlet` | epsilon | `tutorial_squarebend`, `tutorial_vs_openfoam`, `coupledinterfacescheme_vs_openfoam`, and 1 more |  |
| `uniformFixedValue` | U, p | `linearinterfacescheme_vs_openfoam`, `simplec_interface_vs_openfoam`, `coupledinterfacescheme_vs_openfoam` | non-constant Function1 refused; expression uniformValue on p refused, held at its file value; vector expression refused |
| `zeroGradient` | ReThetat, U, epsilon, f, gammaInt, k, nuTilda, omega, p, phit | `default_path_simplefoam_rotatingcylinders`, `tutorial_vs_openfoam`, `tutorial_rotatingcylinders`, and 1 more |  |

## pimpleFoam

| Condition | Fields | Gates | Supported variants |
|---|---|---|---|
| `advective` | U | `pimple_advective_vs_openfoam` | advective on p refused by name (arm A6); advective on a moving mesh refused |
| `calculated` | contactAngle:fa, nut | `pimple_tjunction_boundary_vs_openfoam`, `pimple_tjunction_nut_vs_openfoam`, `pimple_les_patch_nut_vs_openfoam`, and 1 more |  |
| `epsilonWallFunction` | epsilon | `pimple_wall_nut_vs_openfoam`, `pimple_tjunction_boundary_vs_openfoam`, `pimple_pressure_reference_developed_vs_openfoam` |  |
| `fan` | p | `pimple_fan_vs_openfoam` | the tutorial runs kEpsilon + limitedLinearV: the fan is compared laminar with Gauss linear only |
| `fanPressure` | p | `pimple_tjunction_boundary_vs_openfoam`, `total_bc_roundtrip_vs_openfoam` | kEpsilon + limitedLinearV (the tutorial) not compared |
| `fixedFluxPressure` | p | `pimple_fixed_flux_pressure_vs_openfoam`, `pimple_ami_coupling_vs_openfoam` |  |
| `fixedMean` | p | `pimple_fixed_mean_vs_openfoam` | constant meanValue (shift and scale branches); a table meanValue or a missing meanValue refused by name |
| `fixedValue` | T, U, Uf_film:fa, epsilon, hf_film:fa, k, kl, kt, nuTilda, nut, omega, p, s, sigma | `pimple_tjunction_boundary_vs_openfoam`, `pimple_pressure_reference_developed_vs_openfoam`, `simple_ahmed_limited_vs_openfoam` |  |
| `inletOutlet` | T, U, epsilon, hf_film:fa, k, kl, kt, nuTilda, nut, omega, s | `pimple_tjunction_boundary_vs_openfoam`, `simple_ahmed_limited_vs_openfoam` |  |
| `kqRWallFunction` | k | `pimple_tjunction_boundary_vs_openfoam`, `pimple_pressure_reference_developed_vs_openfoam`, `simple_ahmed_limited_vs_openfoam` |  |
| `movingWallVelocity` | U | `pimple_moving_cone_flow_vs_openfoam`, `pimple_ami_coupling_vs_openfoam`, `pimple_wall_function_wall_velocity_vs_openfoam` |  |
| `noSlip` | U | `pimple_tjunction_boundary_vs_openfoam`, `simple_ahmed_limited_vs_openfoam` |  |
| `nutkWallFunction` | nut | `pimple_tjunction_boundary_vs_openfoam`, `pimple_pressure_reference_developed_vs_openfoam`, `simple_ahmed_limited_vs_openfoam` |  |
| `nutLowReWallFunction` | nut | `pimple_tjunction_nut_vs_openfoam` |  |
| `nutUSpaldingWallFunction` | nut | `pimple_wall_nut_vs_openfoam`, `pimple_des_step_vs_openfoam`, `pimple_les_patch_nut_vs_openfoam`, and 2 more |  |
| `omegaWallFunction` | omega | `pimple_tjunction_sst_vs_openfoam`, `simple_ahmed_limited_vs_openfoam` |  |
| `outletInlet` | p | `pimple_tjunction_boundary_vs_openfoam`, `pimple_tjunction_nut_vs_openfoam` | p and nut, switched on the flux sign at OpenFOAM's update point |
| `pressureInletOutletVelocity` | U | `pimple_tjunction_boundary_vs_openfoam` | tangentialVelocity refused |
| `slip` | U, Uf_film:fa, k, nuTilda, nut, omega, p | `pimple_wall_nut_vs_openfoam` |  |
| `timeVaryingMappedFixedValue` | U, k, nuTilda, omega | `tvm_planar_vs_openfoam`, `mapped_start_value_vs_openfoam`, `pimple_surfacemountedcube_vs_openfoam` | more than one boundaryData time directory refused by name; both tutorials ship one |
| `totalPressure` | p | `pimple_moving_cone_flow_vs_openfoam` | psi != none and non-constant p0 other than table refused |
| `turbulentDFSEMInlet` | U | `pimple_dfsem_inlet_vs_openfoam`, `pimple_surfacemountedcube_vs_openfoam` |  |
| `turbulentDigitalFilterInlet` | U | `pimple_dfm_inlet_vs_openfoam` | DFM on a moving mesh refused |
| `turbulentIntensityKineticEnergyInlet` | k | `pimple_tjunction_boundary_vs_openfoam` |  |
| `turbulentMixingLengthDissipationRateInlet` | epsilon | `pimple_tjunction_boundary_vs_openfoam` |  |
| `turbulentMixingLengthFrequencyInlet` | omega | `pimple_tjunction_sst_vs_openfoam`, `pimple_ami_coupling_vs_openfoam` |  |
| `uniformTotalPressure` | p | `pimple_tjunction_boundary_vs_openfoam` |  |
| `zeroGradient` | B, T, U, Uf_film:fa, epsilon, hf_film:fa, k, nuTilda, nut, omega, p, s, sigma | `pimple_tjunction_boundary_vs_openfoam`, `pimple_pressure_reference_developed_vs_openfoam`, `simple_ahmed_limited_vs_openfoam` |  |

## rhoSimpleFoam

| Condition | Fields | Gates | Supported variants |
|---|---|---|---|
| `calculated` | alphat, nut | `transonic_vs_openfoam`, `naca_vs_openfoam` |  |
| `compressible::alphatWallFunction` | alphat | `rho_update_points_vs_openfoam`, `ti_vs_openfoam`, `ke_vs_openfoam`, and 1 more | validated through T; the default driver does not write alphat |
| `epsilonWallFunction` | epsilon | `transonic_vs_openfoam`, `ke_vs_openfoam` |  |
| `fixedValue` | T, U, p, tracer0 | `default_path_rhosimplefoam_rhobox`, `transonic_vs_openfoam` |  |
| `flowRateInletVelocity` | U | `fr_vs_openfoam`, `flowrate_vs_openfoam`, `transonic_vs_openfoam` | coded massFlowRate (squareBendLiq) refused on the default path: flowRateValue() throws; only the mirror evaluates it per iteration |
| `freestreamPressure` | p | `naca_vs_openfoam` |  |
| `freestreamVelocity` | U | `naca_vs_openfoam` |  |
| `inletOutlet` | T, U, epsilon, k, omega, tracer0 | `rho_update_points_vs_openfoam`, `io_vs_openfoam`, `transonic_vs_openfoam`, and 1 more |  |
| `kqRWallFunction` | k | `transonic_vs_openfoam`, `naca_vs_openfoam` |  |
| `noSlip` | U | `default_path_rhosimplefoam_rhobox`, `transonic_vs_openfoam` |  |
| `nutkWallFunction` | nut | `transonic_vs_openfoam`, `naca_vs_openfoam` |  |
| `nutUWallFunction` | nut | `rho_default_nutu_vs_openfoam`, `nut_wall_function_vs_openfoam`, `nut_wallfn_patchkey_vs_openfoam` | the stepwise blender (OpenFOAM's default); one nut wall function per case |
| `omegaWallFunction` | omega | `naca_vs_openfoam`, `sst_vs_openfoam` |  |
| `pressureInletOutletVelocity` | U | `rho_update_points_vs_openfoam`, `tp_vs_openfoam` |  |
| `slip` | U | `flowrate_vs_openfoam` |  |
| `turbulentIntensityKineticEnergyInlet` | k | `rho_update_points_vs_openfoam`, `ti_vs_openfoam`, `transonic_vs_openfoam` |  |
| `turbulentMixingLengthDissipationRateInlet` | epsilon | `rho_update_points_vs_openfoam`, `transonic_vs_openfoam`, `flowrate_vs_openfoam` |  |
| `uniformFixedValue` | T | `rho_default_t_expression_vs_openfoam`, `frozen_bc_guard`, `frozen_bc_refusals_vs_openfoam` | T: a constant uniformValue, or an `expression` reading T's cells and patch, U's cells, snGrad(T), time() and deltaT(), evaluated at the EEqn; any other name, a referenced functions<> entry, or an expression on another field refused by name |
| `zeroGradient` | T, epsilon, k, p, tracer0 | `default_path_rhosimplefoam_rhobox`, `transonic_vs_openfoam` |  |

## interFoam

| Condition | Fields | Gates | Supported variants |
|---|---|---|---|
| `calculated` | nut | `interfoam_write_core_ras`, `interfoam_write_tutorial_angledDuct` |  |
| `constantAlphaContactAngle` | alpha.water | `interfoam_write_tutorial_capillaryRise`, `interfoam_capillaryrise_vs_openfoam` | no `limit` entry refused |
| `epsilonWallFunction` | epsilon | `interfoam_write_core_ras`, `interfoam_write_tutorial_angledDuct` |  |
| `fixedFluxPressure` | p_rgh | `interfoam_write_core_values`, `interfoam_write_core_ras` | MRF + fixedFluxPressure refused |
| `fixedValue` | U, alpha.fuel, alpha.water, electricPotential:V, epsilon, k, nuTilda, nut, omega, p_rgh, s | `interfoam_write_core_waterchannel` | frozen per-step variants (fixedMean, fanPressure, coded) refused (interfoam_refusals) |
| `flowRateInletVelocity` | U | `interfoam_write_tutorial_angledDuct`, `interfoam_angledduct_vs_openfoam`, `interfoam_write_core_waterchannel`, and 1 more | only constant Function1 rates are used and gated |
| `inletOutlet` | U, alpha.fuel, alpha.water, epsilon, k, nuTilda, nut, omega, s | `interfoam_write_core_values`, `interfoam_write_core_ras` | a flux other than phi/rhoPhi named on the patch refused; device runs rhoPhi (device_flux_rhoPhi, device_Uflux_rhoPhi) |
| `kqRWallFunction` | k | `interfoam_write_core_ras`, `interfoam_write_core_waterchannel` |  |
| `movingWallVelocity` | U | `interfoam_write_tutorial_sloshingTank2D` |  |
| `noSlip` | U | `interfoam_write_core_values`, `interfoam_write_core_ras` |  |
| `nutkRoughWallFunction` | nut | `interfoam_write_tutorial_DTCHull_device` | under kEpsilon refused by name; SST entry checks sst_nutkRough*; device runs it under SST (arm device_sstNutkRough) |
| `nutkWallFunction` | nut | `interfoam_write_core_ras`, `interfoam_write_core_waterchannel` |  |
| `omegaWallFunction` | omega | `interfoam_write_core_waterchannel`, `interfoam_write_tutorial_motorBike_device` | blending stepwise refused; wall without omegaWallFunction refused (sst_wallWithoutOmegaWF) |
| `outletPhaseMeanVelocity` | U | `interfoam_write_tutorial_DTCHull_device` | no Umean/value, another alpha, a dry patch refused; device runs (arm device_opmv) |
| `permeableAlphaPressureInletOutletVelocity` | U | `interfoam_write_tutorial_damBreakPermeable`, `interfoam_permeable_vs_openfoam` | mass flux, p table, no p, another alpha refused; device runs on static and moving meshes (device_permeable, device_permeable_moving) |
| `porousBafflePressure` | p_rgh | `interfoam_write_tutorial_damBreakPorousBaffle` | damBreakLeakage's bound 3e-06/4e-06 is weak |
| `pressureInletOutletVelocity` | U | `interfoam_write_core_values`, `interfoam_write_core_ras`, `interfoam_dtchullmoving_vs_openfoam` | tangentialVelocity: bare entry refused (piov_tangential_bare), refused on a refining mesh; device runs it |
| `prghPermeableAlphaTotalPressure` | p_rgh | `interfoam_write_tutorial_damBreakPermeable`, `interfoam_permeable_vs_openfoam` | p table / other alpha refused |
| `rotatingWallVelocity` | U | `interfoam_write_tutorial_mixerVesselAMI_device` |  |
| `slip` | U, epsilon, k, nut, p_rgh | `interfoam_write_tutorial_angledDuct` |  |
| `totalPressure` | p_rgh | `interfoam_write_core_values`, `interfoam_write_core_ras` | expression p0/uniformValue forms refused at start-up (see uniformFixedValue) |
| `turbulentIntensityKineticEnergyInlet` | k | `interfoam_refusals`, `interfoam_write_tutorial_angledDuct`, `interfoam_angledduct_vs_openfoam`, and 1 more | under kEpsilon; refused by name under kOmegaSST (D3: 6.3e-05 in k at a wall/inlet corner, not localised) and under LES kEqn |
| `turbulentMixingLengthDissipationRateInlet` | epsilon | `interfoam_write_tutorial_angledDuct`, `interfoam_angledduct_vs_openfoam`, `interfoam_write_turb_inlet_dam_break` |  |
| `uniformFixedValue` | U | `interfoam_write_tutorial_motorBike_device`, `interfoam_motorbike_vs_openfoam` | expression uniformValue: scalar fields refused at start-up; vector fields refused by the factory; other non-constant Function1 refused by the factory |
| `variableHeightFlowRate` | alpha.water | `interfoam_write_tutorial_weirOverflow`, `interfoam_weiroverflow_vs_openfoam` | every tutorial uses lowerBound 0 / upperBound 1, so the clipping branches are not exercised by an OF run; held only by the unit test variable_height_flow_rate against OF's text; the cmake comment admits weirOverflow's run cannot tell it from zeroGradient |
| `variableHeightFlowRateInletVelocity` | U | `interfoam_write_tutorial_weirOverflow`, `interfoam_weiroverflow_vs_openfoam` |  |
| `waveAlpha` | alpha.water | `interfoam_write_tutorial_cnoidal`, `interfoam_waves_vs_openfoam` | waveDict other than constant/waveProperties, a missing waveProperties entry, no `value` refused |
| `waveVelocity` | U | `interfoam_write_tutorial_waveMakerFlap`, `interfoam_waves_vs_openfoam` | as waveAlpha |
| `zeroGradient` | MangrovesIndex, N2, O2, T, U, Ydefault, alpha.fuel, alpha.water, electricPotential:V, epsilon, k, nuTilda, nut, p, p_rgh, s | `interfoam_write_core_values`, `interfoam_write_core_ras` |  |

## rhoCentralFoam

| Condition | Fields | Gates | Supported variants |
|---|---|---|---|
| `fixedValue` | T, U, p | `rho_central_wedge_vs_openfoam`, `rho_central_forwardstep_vs_openfoam`, `rho_central_lts_vs_openfoam`, and 1 more |  |
| `inletOutlet` | T, U | `rho_central_forwardstep_vs_openfoam`, `rho_central_nozzle_vs_openfoam`, `rho_central_moving_vs_openfoam` | no inletValue, or phi other than phi, refused |
| `maxwellSlipU` | U | `rho_central_lts_vs_openfoam` |  |
| `movingWallVelocity` | U | `rho_central_moving_vs_openfoam` |  |
| `noSlip` | U | `rho_central_nozzle_vs_openfoam`, `rho_central_moving_vs_openfoam` |  |
| `pressureInletOutletVelocity` | U | `rho_central_moving_vs_openfoam`, `rho_central_piov_vs_openfoam` |  |
| `slip` | U | `rho_central_forwardstep_vs_openfoam`, `rho_central_wedge_vs_openfoam` | partialSlip refused |
| `smoluchowskiJumpT` | T | `rho_central_lts_vs_openfoam` |  |
| `totalPressure` | p | `rho_central_nozzle_vs_openfoam`, `rho_central_moving_vs_openfoam` | incompressible form (rho none, psi none) refused by name; no p0 refused |
| `totalTemperature` | T | `rho_central_nozzle_vs_openfoam` | no T0 refused |
| `waveTransmissive` | p | `rho_central_nozzle_vs_openfoam` | on a field other than p, rho other than rho, lInf without fieldInf refused |
| `zeroGradient` | T, U, p | `rho_central_shocktube_vs_openfoam` |  |

## Refused within V1

These run in OpenFOAM but differ in brae, so brae stops at start-up and names them instead of running them:

- **interFoam**: `turbulentIntensityKineticEnergyInlet` on k under kOmegaSST. On RAS/waterChannel's atmosphere both closures sat 6.3e-05 off OpenFOAM in k at one wall/inlet corner cell, and no stock tutorial uses the pairing. The inlet is supported under kEpsilon. Gate: `interfoam_refusals`.
- **pimpleFoam**: a `transportModel` other than `Newtonian` (the driver carries one constant nu). Gate: `pimple_guards`.
- **pimpleFoam**: `cyclicPeriodicAMI` (its weights would not be OpenFOAM's). Gate: `pimple_periodic_ami_refusal`.

## Deferred

Outside V1, by decision:

| Solver | Condition | Fields | Tutorials | Why |
|---|---|---|---|---|
| pimpleFoam | `fixedGradient` | C | laminar/contaminatedDroplet2D | used only on C in contaminatedDroplet2D, an interfaceTrackingFvMesh case |
| pimpleFoam | `freeSurfacePressure` | p | laminar/contactAngleCavity, laminar/contaminatedDroplet2D, laminar/sloshing2D | finite-area interface tracking (interfaceTrackingFvMesh), outside V1 |
| pimpleFoam | `freeSurfaceVelocity` | U | laminar/contactAngleCavity, laminar/contaminatedDroplet2D, laminar/sloshing2D | finite-area interface tracking (interfaceTrackingFvMesh), outside V1 |
| pimpleFoam | `velocityFilmShell` | U | laminar/filmPanel0, laminar/inclinedPlaneFilm | liquid film (filmPanel0, inclinedPlaneFilm), outside V1; stopped by the unknown-type error, not by name |
| interFoam | `electrostaticDeposition` | electricPotential:V | RAS/electrostaticDeposition | a condition on electricPotential:V, which only the electricPotential function object solves; that function object does not feed back into U and is skipped with a notice, so the flow runs and V is not read |
