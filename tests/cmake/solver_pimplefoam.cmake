# pimpleFoam. The transient incompressible solver (`brae_pimpleFoam`) and its PIMPLE loop contracts.
#
# Included by tests/CMakeLists.txt.

add_executable(test_courant_device ${PROJECT_SOURCE_DIR}/tests/test_courant_device.cu)
target_include_directories(test_courant_device PRIVATE ${BRAE_HEADER_DIRS} ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(test_courant_device PRIVATE brae_core)
add_test(NAME courant_device COMMAND test_courant_device)

add_executable(test_motion_contract ${PROJECT_SOURCE_DIR}/tests/test_motion_contract.cu)
target_include_directories(test_motion_contract PRIVATE ${BRAE_HEADER_DIRS} ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(test_motion_contract PRIVATE brae_core)
add_test(NAME motion_contract COMMAND test_motion_contract)

add_executable(test_ddt_corr_backward ${PROJECT_SOURCE_DIR}/tests/test_ddt_corr_backward.cu)
target_include_directories(test_ddt_corr_backward PRIVATE ${BRAE_HEADER_DIRS} ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(test_ddt_corr_backward PRIVATE brae_core)
add_test(NAME ddt_corr_backward COMMAND test_ddt_corr_backward)

add_executable(test_pimple_loop_contract ${PROJECT_SOURCE_DIR}/tests/test_pimple_loop_contract.cu)
target_include_directories(test_pimple_loop_contract PRIVATE ${BRAE_HEADER_DIRS} ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(test_pimple_loop_contract PRIVATE brae_core)
add_test(NAME pimple_loop_contract COMMAND test_pimple_loop_contract)

add_executable(test_correct_uf ${PROJECT_SOURCE_DIR}/tests/test_correct_uf.cu)
target_include_directories(test_correct_uf PRIVATE ${BRAE_HEADER_DIRS})
target_link_libraries(test_correct_uf PRIVATE brae_core)
add_test(NAME correct_uf COMMAND test_correct_uf)

add_executable(test_ddt_corr ${PROJECT_SOURCE_DIR}/tests/test_ddt_corr.cu)
target_include_directories(test_ddt_corr PRIVATE ${BRAE_HEADER_DIRS})
target_link_libraries(test_ddt_corr PRIVATE brae_core)
add_test(NAME ddt_corr COMMAND test_ddt_corr)

add_executable(test_mesh_flux_relative ${PROJECT_SOURCE_DIR}/tests/test_mesh_flux_relative.cu)
target_include_directories(test_mesh_flux_relative PRIVATE ${BRAE_HEADER_DIRS} ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(test_mesh_flux_relative PRIVATE brae_core)
add_test(NAME mesh_flux_relative COMMAND test_mesh_flux_relative)
set_tests_properties(mesh_flux_relative PROPERTIES ENVIRONMENT "BRAE_ALLOW_ACMI=1")

# PIMPLE foundation: transient pimpleStep() steady-limit consistency vs step() + transient stability (skips if the
# case fixture is absent, like ami_oracle -- validation/ is local-only on CI).
add_executable(test_gpu_pimple ${PROJECT_SOURCE_DIR}/tests/test_gpu_pimple.cu)
target_include_directories(test_gpu_pimple PRIVATE ${BRAE_HEADER_DIRS} ${PROJECT_SOURCE_DIR}/src/applications/solvers/simpleFoam)
target_link_libraries(test_gpu_pimple PRIVATE brae_core)
add_test(NAME gpu_pimple COMMAND test_gpu_pimple ${PROJECT_SOURCE_DIR}/validation/pitzDaily)
set_tests_properties(gpu_pimple PROPERTIES SKIP_RETURN_CODE 125)

# Driver-level ctest: run the brae_pimpleFoam EXECUTABLE end-to-end on a transient variant of the committed pitzDaily
# (kEpsilon URANS) -- exercises the controlDict/fvSchemes(ddt)/fvSolution(PIMPLE) parse + turbulence I/O + time loop +
# OF writer. Fixture is committed, so this runs on CI (skips only if it is somehow absent).
add_test(NAME pimple_run
         COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_run.sh
                 $<TARGET_FILE:brae_pimpleFoam>
                 ${PROJECT_SOURCE_DIR}/validation/pitzDaily
                 ${PROJECT_BINARY_DIR}/pimple_run_work)
set_tests_properties(pimple_run PROPERTIES SKIP_RETURN_CODE 125 TIMEOUT 300)

# THE PRESSURE REFERENCE on the transient driver, against real OpenFOAM pimpleFoam: pitzDaily staged
# all-Neumann (its outlet p and U zeroGradient), where OpenFOAM's p.needReference() is true. The driver
# never set DeviceSimpleControls::needRef, so the shared solver took the default and ran the singular
# system with neither adjustPhi nor setReference.
#
# The gate: the developed start. An OpenFOAM precursor runs to t0 = 0.002, every equation is then solved to 1e-12,
# and brae is bounded by 10x OpenFOAM's own np2/np4 spread, computed in the run. Controls: no reference
# (BRAE_NO_PREF=1, diverges at the first step), a wrong limiter gradient and a wrong limiter (BRAE_CONTROL_LIMITER),
# each red by > 100x. In the smoke tier although it takes about 22 s (tests/cmake/tiers.cmake says why).
add_test(NAME pimple_pressure_reference_developed
         COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_pressure_reference_developed_vs_openfoam.sh
                 $<TARGET_FILE:brae_pimpleFoam>
                 ${PROJECT_SOURCE_DIR}/validation/pitzDaily
                 ${PROJECT_BINARY_DIR}/pimple_pressure_reference_developed_work)
set_tests_properties(pimple_pressure_reference_developed PROPERTIES SKIP_RETURN_CODE 125 TIMEOUT 1800)

# PIMPLE residualControl against real OpenFOAM pimpleFoam: pitzDaily from simpleFoam's iteration 50, 20 steps of PIMPLE 5 x 1
# with every solve converged, under three residualControl blocks (p with tolerance and relTol; a pattern naming U and p; and with
# momentumPredictor off, a U entry no residual passes beside the first one's p entry: U is never solved, so never tested). Every
# step's outer-corrector count must be OpenFOAM's serial run's, and the fields within 10x OpenFOAM's own np2/np4 spread (the
# developed-start gate's bound). Premises: OpenFOAM's count varies, is the one pimpleControl's rule gives on its own residuals,
# every decision at least 1 % from its tolerance, and np2 and np4 end each step alike. Control (BRAE_CONTROL_PIMPLE_RESIDUAL_FINAL,
# the final residual tested and no test at the second corrector) red through the count; with the predictor off also
# BRAE_CONTROL_PIMPLE_RESIDUAL_UNSOLVED_U (U recorded although unsolved). The unread-entry audit names no residualControl entry as
# never read, and names the one key of an entry that neither code reads.
add_test(NAME pimple_residual_control
         COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_residual_control_vs_openfoam.sh
                 $<TARGET_FILE:brae_pimpleFoam>
                 ${PROJECT_SOURCE_DIR}/validation/pitzDaily
                 ${PROJECT_BINARY_DIR}/pimple_residual_control_work)
set_tests_properties(pimple_residual_control PROPERTIES SKIP_RETURN_CODE 125 TIMEOUT 1200)

# DIAGNOSTIC, not a gate: the same reference from the UNIFORM start. There k[N] - k[P] = 0 on every face, so
# limitedLinear is decided by the rounding sign of grad(k); OpenFOAM's own serial and 2-rank runs choose differently on
# 49% of the faces, and the bounds (U 1e-3, p 5e-3, one GB10 measurement) follow the compiler and the GPU target.
# Kept, with its bounds as they were, because it still shows where two builds round differently. Labelled
# `diagnostic`: out of the smoke and full selections, run by gpu-full.yml in a step that never fails the job, and by
# hand with `ctest --preset diagnostic`. Its control (BRAE_NO_PREF=1) diverges at step two.
add_test(NAME pimple_pressure_reference
         COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_pressure_reference_vs_openfoam.sh
                 $<TARGET_FILE:brae_pimpleFoam>
                 ${PROJECT_SOURCE_DIR}/validation/pitzDaily
                 ${PROJECT_BINARY_DIR}/pimple_pressure_reference_work)
set_tests_properties(pimple_pressure_reference PROPERTIES SKIP_RETURN_CODE 125 TIMEOUT 900 LABELS diagnostic)

# BRAE_RENUMBER (src/renumber/renumberMesh/case_renumbering.cuh): the renumbered mesh and the maps every read and write goes
# through, without a solver, with OpenFOAM's writeCellCentres as the oracle of the files' order (renumber_mapping); and the
# transient driver's renumbered run against its run of OpenFOAM's renumberMesh, its files, and restarts from either order's
# files (renumber_restart). Each carries a control that skips the map and must fail.
add_executable(test_renumber_mapping ${PROJECT_SOURCE_DIR}/tests/test_renumber_mapping.cu)
target_include_directories(test_renumber_mapping PRIVATE ${BRAE_HEADER_DIRS})
target_link_libraries(test_renumber_mapping PRIVATE brae_core)
add_test(NAME renumber_mapping
         COMMAND bash ${PROJECT_SOURCE_DIR}/tests/renumber_mapping.sh
                 $<TARGET_FILE:test_renumber_mapping>
                 ${PROJECT_SOURCE_DIR}/validation/pitzDaily
                 ${PROJECT_BINARY_DIR}/renumber_mapping_work)
set_tests_properties(renumber_mapping PROPERTIES SKIP_RETURN_CODE 125 TIMEOUT 600)
add_test(NAME renumber_restart
         COMMAND bash ${PROJECT_SOURCE_DIR}/tests/renumber_restart.sh
                 $<TARGET_FILE:brae_pimpleFoam>
                 ${PROJECT_SOURCE_DIR}/validation/pitzDaily
                 ${PROJECT_BINARY_DIR}/renumber_restart_work)
set_tests_properties(renumber_restart PROPERTIES SKIP_RETURN_CODE 125 TIMEOUT 1800)

# PIMPLE/momentumPredictor: the same case with the switch on and off must give DIFFERENT fields (and the
# default must equal `on`). See the header of the script for why the log line is not enough.
add_test(NAME momentum_predictor
         COMMAND bash ${PROJECT_SOURCE_DIR}/tests/momentum_predictor.sh
                 $<TARGET_FILE:brae_pimpleFoam>
                 ${PROJECT_SOURCE_DIR}/validation/pitzDaily
                 ${PROJECT_BINARY_DIR}/momentum_predictor_work)
set_tests_properties(momentum_predictor PROPERTIES SKIP_RETURN_CODE 125 TIMEOUT 300)

# The same transient case run through `brae` itself: the case says `application pimpleFoam`, so the solver
# registry (solvers/common/solver_dispatch.cuh) must hand it to brae_pimpleFoam and produce the identical
# end-to-end result. Guards the single-command CLI: `brae` on a transient case must not fall through to SIMPLE.
add_test(NAME pimple_dispatch
         COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_run.sh
                 $<TARGET_FILE:brae>
                 ${PROJECT_SOURCE_DIR}/validation/pitzDaily
                 ${PROJECT_BINARY_DIR}/pimple_dispatch_work)
set_tests_properties(pimple_dispatch PROPERTIES SKIP_RETURN_CODE 125 TIMEOUT 300)

# The transient solver's refusals: MRF / fvOptions / adjustTimeStep are applied by the STEADY driver and not yet
# by this one, so a case using them must stop rather than be marched with the physics quietly missing. Includes
# the negative controls (an INACTIVE MRF zone, and a clean case) so the guards cannot creep. Dict-only, no GPU.
add_test(NAME pimple_guards
         COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_guards.sh
                 $<TARGET_FILE:brae_pimpleFoam>
                 ${PROJECT_BINARY_DIR}/pimple_guards_work)
set_tests_properties(pimple_guards PROPERTIES TIMEOUT 120)

# adjustTimeStep on OpenFOAM's clock (issue #53): pitzDaily step by step against OpenFOAM's own log -- every deltaT
# replayed through OpenFOAM's rules to the bit, the write times, the fields at each write, four restarts, two controls.
add_test(NAME pimple_adjusttimestep_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_adjusttimestep_vs_openfoam.sh)
set_tests_properties(pimple_adjusttimestep_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# The flux-dependent boundary updates at OpenFOAM's points within a step: total pressure at every pressure assembly,
# pressureInletOutletVelocity after every corrector, the k and epsilon inlets and switches in the turbulence correction.
# RAS/TJunction with tight solves, every entry of every field at steps 1-3 against OpenFOAM, four controls.
add_test(NAME pimple_tjunction_boundary_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_tjunction_boundary_vs_openfoam.sh)
set_tests_properties(pimple_tjunction_boundary_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# The outer loop's p relaxation toward the iteration's prevIter, and fvc::grad(U) at the momentum assembly on an
# inletOutlet's stored value, on LES/vortexShed run laminar: every entry of p and U at steps 1-3 against OpenFOAM, two controls.
add_test(NAME pimple_vortexshed_laminar_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_vortexshed_laminar_vs_openfoam.sh)
set_tests_properties(pimple_vortexshed_laminar_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# Pure LES (Smagorinsky, WALE) on LES/vortexShed: each patch's nut by its type, a calculated one the model's expression at
# LESdelta's SMALL boundary, and vanDriest under Smagorinsky. Every entry of p, U and nut at steps 1-3 against OpenFOAM, two
# controls.
add_test(NAME pimple_les_patch_nut_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_les_patch_nut_vs_openfoam.sh)
set_tests_properties(pimple_les_patch_nut_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# The pressure reference of a closed domain with a cyclic or AMI pair: periodicPlaneChannel (Euler) and mixerVesselAMI2D's first
# step, every entry of p (its level included), U and nut against OpenFOAM, a control.
add_test(NAME pimple_coupled_reference_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_coupled_reference_vs_openfoam.sh)
set_tests_properties(pimple_coupled_reference_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# leastSquares gradients on the device driver: pitzDaily kEpsilon (default leastSquares; cellLimited leastSquares with
# limitedLinear turbulence) and SpalartAllmaras, every entry of every field at three steps against OpenFOAM, a control per arm;
# a limited grad(p) and a cyclic mesh refused by name
add_test(NAME pimple_leastsquares_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_leastsquares_vs_openfoam.sh)
set_tests_properties(pimple_leastsquares_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_CLI_BIN=$<TARGET_FILE:brae>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# timeVaryingMappedFixedValue's start-up value (the dictionary's `value` until the field's first update), on pimpleFoam and
# simpleFoam: pitzDaily with the experimental inlet, with and without the entries, and pitzDailyExptInlet; a control
add_test(NAME mapped_start_value_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/mapped_start_value_vs_openfoam.sh)
set_tests_properties(mapped_start_value_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_SIMPLE_BIN=$<TARGET_FILE:brae>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# fixedFluxPressure on pimpleFoam's device driver: constrainPressure's gradient on pitzDaily's outlet (a zeroGradient U) and
# walls, every entry of p, U and the turbulence fields at steps 1-3, the written gradient included, against OpenFOAM, a control.
# laplacian(nuEff, U)'s explicit half on the wedge planes, OpenFOAM's own gradient coefficients: movingCone's wedge on a static
# mesh, three steps, every entry; the mixed form as the control.
add_test(NAME pimple_wedge_laplacian_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_wedge_laplacian_vs_openfoam.sh)
set_tests_properties(pimple_wedge_laplacian_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800)
# turbulentInlet on U (pisoFoam/LES/pitzDaily's inlet, run by pimpleFoam): five steps, alpha 0.3, a restart each way; two controls.
add_test(NAME pimple_turbulent_inlet_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_turbulent_inlet_vs_openfoam.sh)
set_tests_properties(pimple_turbulent_inlet_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800)
# movingCone's velocityComponentLaplacian motion, step by step: the moved points, meshPhi and the wall distance against
# OpenFOAM's; the driver's own motion copy and the start's patches as the controls.
add_test(NAME pimple_moving_mesh_motion_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_moving_mesh_motion_vs_openfoam.sh)
set_tests_properties(pimple_moving_mesh_motion_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800)
# the sixDoF body coupled end to end in pimpleFoam (the stock wingMotion2D_pimpleFoam, its first twenty steps: the motion
# solver and both point conditions): the fields, the moved points and the body's state against real OpenFOAM, both codes'
# restarts, the frozen-body, no-moment and stale-load-geometry controls, and an unported motion solver refused by name
add_test(NAME pimple_sixdof_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_sixdof_vs_openfoam.sh)
set_tests_properties(pimple_sixdof_vs_openfoam PROPERTIES
                     SKIP_RETURN_CODE 77
                     LABELS slow
                     TIMEOUT 3600
                     ENVIRONMENT "BUILD=${PROJECT_BINARY_DIR};BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")
# mapped (nearestCell) on U (pisoFoam/LES/pitzDailyMapped's inlet, run by pimpleFoam): five steps, setAverage on and off, a
# restart each way; two controls.
add_test(NAME pimple_mapped_inlet_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_mapped_inlet_vs_openfoam.sh)
set_tests_properties(pimple_mapped_inlet_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800)
# a misspelled PIMPLE keyword (nCOrrectors) ignored with a warning, as OpenFOAM ignores it; read as an alias as the control.
add_test(NAME pimple_ncorrectors_typo_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_ncorrectors_typo_vs_openfoam.sh)
set_tests_properties(pimple_ncorrectors_typo_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800)
# the moving-mesh restarts still refused by name (no points at the start, backward or CrankNicolson from a write without its old
# levels, a solid body's included), backward's from its first and second writes, CrankNicolson's from its first, a solid body's
# and a static one's allowed; the old behaviour as the control.
add_test(NAME pimple_moving_restart_refusal COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_moving_restart_refusal.sh)
set_tests_properties(pimple_moving_restart_refusal PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1200)
# backward and CrankNicolson run under a solid body's motion and on a laplacian-moved mesh.
add_test(NAME pimple_moving_ddt_refusal COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_moving_ddt_refusal.sh)
set_tests_properties(pimple_moving_ddt_refusal PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800 RESOURCE_LOCK brae_gpu
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>")
# backward and CrankNicolson 0.9 and 1 under a solid body's motion (movingCone moved whole, fixed and adjustable deltaT;
# mixerVesselAMI2D's rotor inside its cyclicAMI), against OpenFOAM within 8e-9 (backward) and 4e-8 (CrankNicolson), the rotor
# within 3e-4, one to three controls each (Arrhenius 6210643, 6226855: worst 7.2e-10, 3.3e-9, rotor 2.5e-5).
foreach(sbd_ddt IN ITEMS "backward" "CrankNicolson 0.9" "CrankNicolson 1")
    if(sbd_ddt STREQUAL "backward")
        set(sbd_name pimple_solid_body_backward_vs_openfoam)
    elseif(sbd_ddt STREQUAL "CrankNicolson 0.9")
        set(sbd_name pimple_solid_body_cranknicolson_vs_openfoam)
    else()
        set(sbd_name pimple_solid_body_cranknicolson1_vs_openfoam)
    endif()
    add_test(NAME ${sbd_name} COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_solid_body_ddt_vs_openfoam.sh)
    set_tests_properties(${sbd_name} PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1200
                         ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS};BRAE_SBD_DDT=${sbd_ddt}")
endforeach()
# a solid body's restart under Euler, backward and CrankNicolson 0.9 (movingCone moved whole; mixerVesselAMI2D's rotor under
# Euler and backward) from its own write, from OpenFOAM's and OpenFOAM from brae's, against OpenFOAM's own restart within 4e-9,
# 2e-9 and 2e-8, the rotor within 3e-4, two controls (Arrhenius 6224066: worst 3.9e-10, 1.6e-10, 1.3e-9, rotor 2.3e-5).
foreach(sbr_ddt IN ITEMS "Euler" "backward" "CrankNicolson 0.9")
    if(sbr_ddt STREQUAL "Euler")
        set(sbr_name pimple_solid_body_restart_euler_vs_openfoam)
    elseif(sbr_ddt STREQUAL "backward")
        set(sbr_name pimple_solid_body_restart_backward_vs_openfoam)
    else()
        set(sbr_name pimple_solid_body_restart_cranknicolson_vs_openfoam)
    endif()
    add_test(NAME ${sbr_name} COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_solid_body_restart_vs_openfoam.sh)
    set_tests_properties(${sbr_name} PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1200
                         ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS};BRAE_SBR_DDT=${sbr_ddt}")
endforeach()
# a moving mesh's dynamicMeshDict updateControl other than always/timeStep refused by name (it never moved the mesh).
add_test(NAME pimple_mesh_update_control_refusal COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_mesh_update_control_refusal.sh)
set_tests_properties(pimple_mesh_update_control_refusal PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1200)
# a translational cyclicPeriodicAMI against OpenFOAM on oscillatingInletPeriodicAMI2D, static, one step; controls: the weights
# untiled, and the pair retyped cyclicAMI. The name is the refusal it held before the tiling was ported.
add_test(NAME pimple_periodic_ami_refusal COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_periodic_ami_refusal.sh)
set_tests_properties(pimple_periodic_ami_refusal PROPERTIES SKIP_RETURN_CODE 77 LABELS fast TIMEOUT 900)
# interface tracking (interfaceTrackingFvMesh) and its free-surface conditions refused by name.
add_test(NAME pimple_free_surface_refusals COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_free_surface_refusals.sh)
set_tests_properties(pimple_free_surface_refusals PROPERTIES SKIP_RETURN_CODE 77 LABELS fast TIMEOUT 600)
# A field's boundaryField read as OpenFOAM reads it: the three passes that give each patch its entry (an empty patch takes
# no pattern, a literal group beats a pattern, a pattern never matches a group name), a patch nothing covers refused, T0
# on a vector field skipped, fixedMean looked for on the turbulence fields the model reads (the user's decision of
# 2026-12-18)
add_test(NAME boundary_field_reading_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/boundary_field_reading_vs_openfoam.sh)
set_tests_properties(boundary_field_reading_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS fast TIMEOUT 900)
add_test(NAME pimple_fixed_flux_pressure_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_fixed_flux_pressure_vs_openfoam.sh)
set_tests_properties(pimple_fixed_flux_pressure_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")
# fixedMean p updated at every pressure assembly and non-orthogonal pass, and relaxed with p, as OpenFOAM's
add_test(NAME pimple_fixed_mean_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_fixed_mean_vs_openfoam.sh)
set_tests_properties(pimple_fixed_mean_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800)

# The vanDriest delta on LES/vortexShed, SpalartAllmarasDES and the tutorial's DDES: every entry of p, U, nut and nuTilda at
# steps 1-3 against OpenFOAM, a control.
add_test(NAME pimple_vandriest_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_vandriest_vs_openfoam.sh)
set_tests_properties(pimple_vandriest_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# The LES filter width: cubeRootVol's deltaCoeff and its 2-D form on LES/vortexShed under SpalartAllmarasDDES, every entry of
# p, U, nut and nuTilda at steps 1-3 against OpenFOAM, a control; maxDeltaxyz under Smagorinsky refused by name.
add_test(NAME pimple_les_delta_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_les_delta_vs_openfoam.sh)
set_tests_properties(pimple_les_delta_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# The fan on p (a jump cyclic) on RAS/TJunctionFan: the jump from the previous corrector's flux at every pressure assembly, in
# each mode, read across the pair by every p crossing; a restart starts from zero; brae's write read back by OpenFOAM; and
# fvc::ddtCorr across a plain cyclic. Every entry of p and U at steps 1-3 against OpenFOAM, five controls.
add_test(NAME pimple_fan_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_fan_vs_openfoam.sh)
set_tests_properties(pimple_fan_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# The same for the kOmegaSST family: k and omega switched at the turbulence correction with stored values in their gradients,
# the frequency inlet's and the wall function's own Cmu, DDES coefficients from kOmegaSSTDDESCoeffs. RAS/TJunction under
# kOmegaSST and kOmegaSSTDDES, fixed and adaptive deltaT and a restart, every entry at steps 1-3; seven controls.
add_test(NAME pimple_tjunction_sst_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_tjunction_sst_vs_openfoam.sh)
set_tests_properties(pimple_tjunction_sst_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# The same for the SpalartAllmaras family: nuTilda switched at the turbulence correction with its stored patch values in the
# gradients, DnuTildaEff and the limiter. RAS/TJunction under SpalartAllmaras, SpalartAllmarasDDES and SpalartAllmarasIDDES,
# fixed and adaptive deltaT and a restart against OpenFOAM's restart, every entry at steps 1-3; three controls, four checks.
add_test(NAME pimple_tjunction_sa_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_tjunction_sa_vs_openfoam.sh)
set_tests_properties(pimple_tjunction_sa_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# nut on the patches that are not walls, as correctNut's nut_.correctBoundaryConditions() evaluates them: calculated,
# fixedValue, zeroGradient and inletOutlet/freestream under kEpsilon, kOmegaSST and SpalartAllmaras, the k-based and the
# velocity-based wall functions; every entry at steps 1-3 against OpenFOAM, a control per arm.
add_test(NAME pimple_tjunction_nut_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_tjunction_nut_vs_openfoam.sh)
set_tests_properties(pimple_tjunction_nut_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# Relaxation of an equation the case names no factor for: OpenFOAM does not relax it, and relax(1) is not the identity
# (fvMatrix.C:1250-1263, 1150-1245). TJunction with k/epsilon, k/omega or nuTilda unnamed and zeroGradient outlets that take
# backflow, the named premise, and `default`; every entry at steps 1-3 against OpenFOAM, a control per arm.
add_test(NAME pimple_unnamed_relaxation_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_unnamed_relaxation_vs_openfoam.sh)
set_tests_properties(pimple_unnamed_relaxation_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# The DES family's length scales on a 3-D backward-facing step whose shear layer leaves OpenFOAM's DDES unshielded:
# kOmegaSSTDES and kOmegaSSTDDES (dTilda, CDESkom/CDESkeps, the delay function, after the omega solve), SpalartAllmarasDES
# and DDES, the wall nut held across outer correctors, and backward's first-step fvc::ddtCorr from a start whose phi is not
# flux(U) (SRP); every entry at steps 1-5 against OpenFOAM, six controls.
add_test(NAME pimple_des_step_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_des_step_vs_openfoam.sh)
set_tests_properties(pimple_des_step_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>")

# A fixed-deltaT restart's time state against OpenFOAM on RAS/TJunction: restarted = continuous at timePrecision 18, the
# runTime writes from the resolved start, timeStep writes and functionObject steps on uniform/time's index (0 without one),
# the final write under the time reached; three controls.
add_test(NAME pimple_fixed_restart_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_fixed_restart_vs_openfoam.sh)
set_tests_properties(pimple_fixed_restart_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# A restart under backward on RAS/pitzDaily: U_0, phi_0, k_0 and epsilon_0 written and read as OpenFOAM does, the levels copies
# without them, and deltaT0 Time's deltaTSave_; brae from its own write, from OpenFOAM's and OpenFOAM from brae's against
# OpenFOAM's continuous run, an uncarried _0 refused by name, three controls.
add_test(NAME pimple_backward_restart_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_backward_restart_vs_openfoam.sh)
set_tests_properties(pimple_backward_restart_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# backward on a wedge mesh (movingCone, static): fvc::ddtCorr's two old levels with their own stored patch values, continuous at
# a fixed and an adjustable deltaT, and restarts both ways against OpenFOAM's continuous run, three controls.
add_test(NAME pimple_backward_wedge_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_backward_wedge_vs_openfoam.sh)
set_tests_properties(pimple_backward_wedge_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# backward on a MOVING mesh (movingCone as shipped): the old-old volumes, backward's mesh flux, the restart levels (meshPhi, V0,
# Uf_0) and later outer correctors' moves, continuous, at intervals, under an adjustable deltaT and restarted both ways against
# OpenFOAM within 2e-8 (from the first write and from step 2), nine controls.
# The same gate under CrankNicolson 0.9 and 1, its restarts against OpenFOAM's restart from the same write (OpenFOAM's
# CrankNicolson writes no phi_0 at step 2), five controls, within backward's bounds (Arrhenius 6203747: C 7.6e-10 and 1.1e-9,
# O 6.1e-10 and 7.2e-10, A 4.7e-9 and 1.26e-8).
add_test(NAME pimple_cranknicolson_wedge_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_backward_wedge_vs_openfoam.sh)
set_tests_properties(pimple_cranknicolson_wedge_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS};BRAE_BW_DDT=CrankNicolson 0.9")
add_test(NAME pimple_cranknicolson1_wedge_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_backward_wedge_vs_openfoam.sh)
set_tests_properties(pimple_cranknicolson1_wedge_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS};BRAE_BW_DDT=CrankNicolson 1")

# CrankNicolson's fvc::ddtCorr on a static mesh with a cyclic or a cyclicAMI pair (built channels, continuous, adjustable
# deltaT, restarts both ways), eight controls, every arm within 3e-9 (Arrhenius 6210051: worst 2.2e-10; omitted on every
# face as before 15.9).
add_test(NAME pimple_cn_coupled_ddtcorr_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_cn_coupled_ddtcorr_vs_openfoam.sh)
set_tests_properties(pimple_cn_coupled_ddtcorr_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1200
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>")

add_test(NAME pimple_backward_moving_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_backward_moving_vs_openfoam.sh)
set_tests_properties(pimple_backward_moving_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# The mesh motion on PIMPLE's last outer corrector solves cellMotionUx on its Final entry (movingCone, Euler): nOuterCorrectors 1
# without one refused by name as OpenFOAM stops, every move and the second corrector's under moveMeshOuterCorrectors on a
# two-iteration Final entry against OpenFOAM within 3e-8, one control.
# The same gate under CrankNicolson 0.9 (its ddt0 weighted by V0 and V00, meshPhiCN_0, fvcDdtUfCorr and their restart levels),
# ten controls, every arm within 2e-8 (Arrhenius 6203747: C 1.3e-9, R 7.3e-10, O 6.8e-10, A 6.2e-9).
add_test(NAME pimple_cranknicolson_moving_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_backward_moving_vs_openfoam.sh)
set_tests_properties(pimple_cranknicolson_moving_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS};BRAE_BM_DDT=CrankNicolson 0.9")
# Under CrankNicolson 1, every arm within 2e-8 but the adjustable deltaT's, 2.9e-8: p alone, growing over the 24 writes, as
# OpenFOAM's own p moves 1.7e-8 there with PCG/DIC in place of GAMG (Arrhenius 6204511). Its bound ten times what it measured.
add_test(NAME pimple_cranknicolson1_moving_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_backward_moving_vs_openfoam.sh)
set_tests_properties(pimple_cranknicolson1_moving_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS};BRAE_BM_DDT=CrankNicolson 1;BRAE_BM_BOUND_A=3e-7")

add_test(NAME pimple_motion_final_entry_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_motion_final_entry_vs_openfoam.sh)
set_tests_properties(pimple_motion_final_entry_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1200
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# CorrectPhi's last non-orthogonal pass on pcorrFinal, those before it on pcorr, and a missing entry refused by name where
# OpenFOAM stops (movingCone, correctPhi yes).
add_test(NAME pimple_pcorr_final_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_pcorr_final_vs_openfoam.sh)
set_tests_properties(pimple_pcorr_final_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1200
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# p and U on their Final entries: a key the entry omits takes lduMatrix's default, and an entry the case lacks is refused
# by name at the solve that needs it, where OpenFOAM stops (movingCone, nOuterCorrectors 1).
add_test(NAME pimple_final_entry_defaults_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_final_entry_defaults_vs_openfoam.sh)
set_tests_properties(pimple_final_entry_defaults_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1200
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# Euler on a moving mesh, restarted from a write that holds V0 (movingCone, updateInterval 2): OpenFOAM writes V0 at every
# write once V00 exists, Euler included, and a step without a move reads it. brae wrote V0 under backward and CrankNicolson
# only, so a restart from its Euler write took V0 as the current volumes: 8.4e-3 from OpenFOAM's restart, now 2.3e-10. Every
# arm (continuous from the seed, restarts both ways, the mesh moving every step, an adjustable deltaT) within 6e-9, two
# controls and two premises red (Arrhenius 6208789).
add_test(NAME pimple_euler_v0_restart_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_euler_v0_restart_vs_openfoam.sh)
set_tests_properties(pimple_euler_v0_restart_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1200
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# phi_0 on a moving mesh (movingCone; Euler, backward, CrankNicolson 0.9, backward at updateInterval 2): OpenFOAM writes it
# only when the start held one, then at every write as the flux the previous step left. brae wrote it under backward from
# Sf & Uf_0 (3.8e-1 off) and under Euler not at all; now within 3.4e-10 of OpenFOAM's, U p phi Uf within 6.8e-10 (bound
# 7e-9), three controls red (Arrhenius 6209101).
add_test(NAME pimple_moving_phi0_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_moving_phi0_vs_openfoam.sh)
set_tests_properties(pimple_moving_phi0_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1200
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# controlDict's deltaT and end of run on RAS/pitzDaily: deltaT required, endTime by OpenFOAM's stopAt rule, a run with nothing to
# do ends cleanly and writes nothing (a restart from past the end included), an unported stopAt refused; each arm against
# OpenFOAM's own behaviour, one control.
add_test(NAME pimple_controldict_defaults_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_controldict_defaults_vs_openfoam.sh)
set_tests_properties(pimple_controldict_defaults_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# CrankNicolson's fvc::ddtCorr on RAS/pitzDaily from rest, six steps, at off-centring 0.9 and 1, every entry against OpenFOAM;
# a premise that the term moves OpenFOAM, one control.
add_test(NAME pimple_cranknicolson_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_cranknicolson_vs_openfoam.sh)
set_tests_properties(pimple_cranknicolson_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# nut on a WALL patch that carries no nut wall function, RAS/pitzDaily: a slip ground with nut calculated or zeroGradient
# (kEpsilon) and a low-Re wall with nut fixedValue 0 (SpalartAllmaras), every entry against OpenFOAM; a premise, one control.
add_test(NAME pimple_wall_nut_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_wall_nut_vs_openfoam.sh)
set_tests_properties(pimple_wall_nut_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# Velocity wall functions where a wall moves: a cavity's lid under nutUSpaldingWallFunction, nutUBlendedWallFunction and
# nutUWallFunction, and movingCone's piston under nutUSpaldingWallFunction (the wall's velocity, the moved wall distance,
# the blended law's tangential velocity, the first wall nut before the first move); every entry of U, p, phi and nut over
# six steps against OpenFOAM, a control on each.
add_test(NAME pimple_wall_function_wall_velocity_vs_openfoam
         COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_wall_function_wall_velocity_vs_openfoam.sh)
set_tests_properties(pimple_wall_function_wall_velocity_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# scalarTransport on the default device path, pimpleFoam laminar and simpleFoam on pitzDaily: its write after its
# execute, patch values, nCorr, relaxation, linear solver and grad(s) as OpenFOAM's; every entry against OpenFOAM, three
# premises, nine controls; CrankNicolson's refusal and its witness.
add_test(NAME tracer_default_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/tracer_default_vs_openfoam.sh)
set_tests_properties(tracer_default_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 3600
                     ENVIRONMENT "BRAE_PIMPLE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_SIMPLE_BIN=$<TARGET_FILE:brae>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# A plain cyclicAMI coupled as OpenFOAM couples it: an untransformed pair colocated, no ddtCorr across it. mixerVesselAMI2D and
# rotatingFanInRoom (meshed serially) as shipped, three steps, every entry of p, U and the turbulence fields against OpenFOAM,
# controls for both.
add_test(NAME pimple_ami_coupling_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_ami_coupling_vs_openfoam.sh)
set_tests_properties(pimple_ami_coupling_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# NOT REGISTERED WHILE RED: tests/pimple_ami_fan_shipped_vs_openfoam.sh, rotatingFanInRoom as shipped (U, k and omega by
# the case's smoothSolver symGaussSeidel across the AMI, nine steps, the first five judged). k, omega and nut pass
# (3.78e-05, within 3.86e-04); p and U are 2.39e-04 against 2.08e-04, each bound twice OpenFOAM's own largest spread
# (Arrhenius 6896514, 6896794), the worst p on the desk patch at the second write, where brae's p is Jacobi-BiCGStab
# across the non-conforming AMI1. Localised to the p solves' stopping point: solved tight in both codes, 6.1e-10
# (Arrhenius 6897463). Register it here once it is within its bound.

# The LES width and vanDriest's wall distance recomputed on a moving mesh: movingCone under Smagorinsky with vanDriest and
# with cubeRootVol deltaCoeff 2, every entry of U, p, phi and nut over six steps against OpenFOAM, a control on each.
add_test(NAME pimple_les_moving_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_les_moving_vs_openfoam.sh)
set_tests_properties(pimple_les_moving_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# The wall distance across a cyclic and a cyclicAMI pair, and recomputed after a move, cell by cell against OpenFOAM's
# (checkMesh -writeFields '(wallDistance)'): rotatingFanInRoom at the start and after one step, a periodic channel with an
# obstacle; controls for both.
add_test(NAME pimple_walldist_coupled_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_walldist_coupled_vs_openfoam.sh)
set_tests_properties(pimple_walldist_coupled_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# A PIMPLE correctPhi entry on a static mesh, read and left unused as OpenFOAM leaves it: TJunction with `correctPhi yes;`, every
# entry of p, U, k, epsilon and nut against OpenFOAM over three steps; the control refuses it by name.
add_test(NAME pimple_correctphi_static_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_correctphi_static_vs_openfoam.sh)
set_tests_properties(pimple_correctphi_static_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# fvc::ddtCorr under backward across a cyclic pair: periodicPlaneChannel as shipped, four steps (Euler's form, then backward's),
# every entry of p, U and nut against OpenFOAM within 1e-8 (Arrhenius 6903580: 1.5e-09), a control.
add_test(NAME pimple_cyclic_backward_ddtcorr_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_cyclic_backward_ddtcorr_vs_openfoam.sh)
set_tests_properties(pimple_cyclic_backward_ddtcorr_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")
# A backward restart across a cyclic pair with meanVelocityForce's gradient: periodicPlaneChannel restarted from OpenFOAM's 0.4
# with and without U_0 and phi_0, and from brae's own 0.4, every entry of p, U and nut against OpenFOAM within 1e-8 (Arrhenius
# 6902320, 6903580: worst 5.4e-10; controls 7.8e-4, 0.39 and 1.6e-5, the refusal by name).
add_test(NAME pimple_cyclic_backward_restart_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_cyclic_backward_restart_vs_openfoam.sh)
set_tests_properties(pimple_cyclic_backward_restart_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")
# LES/periodicHill/transient at 50 x 40 x 20 restarted from simpleFoam as the tutorial restarts it (SpalartAllmarasIDDES, cyclic
# both ways, meanVelocityForce, backward): every entry of p, U, nuTilda and nut against OpenFOAM over 10 steps within 1e-7
# (Arrhenius 6902320, 6903580: worst 2.6e-09; controls 1.0e-2, 7.6e-2 and 1.2e-6, the refusal by name).
add_test(NAME pimple_periodic_hill_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_periodic_hill_vs_openfoam.sh)
set_tests_properties(pimple_periodic_hill_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")
# SpalartAllmaras's grad(nuTilda) with a cyclicAMI pair's faces (gaussGrad.C:89-101): a 2-D channel through a non-matching
# noOrdering AMI, six steps, every entry of U, p, phi, nuTilda and nut against OpenFOAM; control BRAE_CONTROL_SA_GRAD_AMI_OMITTED.
add_test(NAME pimple_sa_ami_grad_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_sa_ami_grad_vs_openfoam.sh)
set_tests_properties(pimple_sa_ami_grad_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>")
# fvc::ddtCorr across a rotational cyclic under Euler, backward and CrankNicolson 0.9 and 1 (0.9 restarted both ways): a 30-degree
# annular sector with a swirl, six steps, every entry of U, p and phi against OpenFOAM within 8e-12 (CrankNicolson 9e-12), premises
# and controls (Arrhenius 6210922, 6224989: 7.0e-13, CrankNicolson 8.6e-13; develop 56.1, CrankNicolson refused by name).
add_test(NAME pimple_rotational_cyclic_ddtcorr_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_rotational_cyclic_ddtcorr_vs_openfoam.sh)
set_tests_properties(pimple_rotational_cyclic_ddtcorr_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1200
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>")
# A moving mesh with a cyclic pair under Euler, backward and CrankNicolson: a channel (translational pair) moved along its
# axis, a sector (rotational pair) rotated about its axis and moved across it; every entry of U, p, phi, Uf and meshPhi over
# six steps against OpenFOAM within 7e-10 (Arrhenius 6262143: 6.4e-11), CrankNicolson's with ddtCorrDdt0(Uf) and meshPhiCN_0
# within 3e-9 (6265932: 2.5e-10), restarts both ways, a restart without the pair's values refused, premises and controls.
add_test(NAME pimple_moving_cyclic_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_moving_cyclic_vs_openfoam.sh)
set_tests_properties(pimple_moving_cyclic_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1200
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>")
# A scalar's gradient across a rotational pair: a 30-degree sector graded around its axis, its sides a rotational cyclic and
# a rotational cyclicAMI, a swirl and a scalarTransport tracer, six steps; every entry of U, p, phi and T against OpenFOAM
# within 1e-11 (Arrhenius 6263335: 9.4e-13), T written at OpenFOAM's digits, premises and six controls.
add_test(NAME pimple_rotational_pair_gradient_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_rotational_pair_gradient_vs_openfoam.sh)
set_tests_properties(pimple_rotational_pair_gradient_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1200
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>")

# A translational cyclicAMI, its separationVector read: a channel graded differently at its inlet and outlet, every entry of p
# and U (the AMI patches' own included) against OpenFOAM over three steps; the control (the centroid difference) is refused.
# A cyclicAMI pair whose conformity changes during the run (a rotor annulus turning inside a stator, faceted alike): the
# pressure's path assessed at every AMI rebuild, p by Jacobi-BiCGStab once a side stops conforming, pcorr's Jacobi-PCG left
# short there redone by it; the run's record, every true residual below tolerance, U p phi at every write, the flux through
# the pair and a restart against OpenFOAM (PBiCGStab), and the start's assessment kept as the control.
add_test(NAME pimple_ami_conformity_changes_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_ami_conformity_changes_vs_openfoam.sh)
set_tests_properties(pimple_ami_conformity_changes_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>")
add_test(NAME pimple_ami_translational_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_ami_translational_vs_openfoam.sh)
set_tests_properties(pimple_ami_translational_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# The advective outflow condition on U: planeChannel's common setup coarsened, under backward, Euler, lInf, a restart from
# OpenFOAM's own write and a ddt entry named for U, every entry of p, U and nut against OpenFOAM; eight controls; advective
# on p refused by name.
add_test(NAME pimple_advective_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_advective_vs_openfoam.sh)
set_tests_properties(pimple_advective_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# OpenFOAM's Random (of_random.cuh), bit for bit against libOpenFOAM's own sample01 and GaussNormal; a control.
add_executable(test_of_random ${PROJECT_SOURCE_DIR}/tests/test_of_random.cu)
target_include_directories(test_of_random PRIVATE ${BRAE_HEADER_DIRS})
add_test(NAME random_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/random_vs_openfoam.sh)
set_tests_properties(random_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600
                     ENVIRONMENT "BRAE_TEST_OF_RANDOM=$<TARGET_FILE:test_of_random>")

# The digital-filter inlet's statistics over 20000 steps (mean, stresses, time and lateral correlations), DFM and FSM; three
# controls. Host only.
add_executable(test_dfm_statistics ${PROJECT_SOURCE_DIR}/tests/test_dfm_statistics.cu)
target_include_directories(test_dfm_statistics PRIVATE ${BRAE_HEADER_DIRS})
target_link_libraries(test_dfm_statistics PRIVATE brae_core)
add_test(NAME dfm_statistics COMMAND bash ${PROJECT_SOURCE_DIR}/tests/dfm_statistics.sh)
set_tests_properties(dfm_statistics PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_TEST_DFM_STATISTICS=$<TARGET_FILE:test_dfm_statistics>")

# The digital-filter inlet (DFM, FSM) against OpenFOAM, instantaneously, time() pinned in both: planeChannel's setups on the
# coarsened fixture, a restart; five controls.
add_test(NAME pimple_dfm_inlet_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_dfm_inlet_vs_openfoam.sh)
set_tests_properties(pimple_dfm_inlet_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# The DFSEM inlet against OpenFOAM, instantaneously (its Random has a fixed seed): planeChannel's DFSEM setup on the coarsened
# fixture, a restart; four controls.
add_test(NAME pimple_dfsem_inlet_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_dfsem_inlet_vs_openfoam.sh)
set_tests_properties(pimple_dfsem_inlet_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# pimpleFoam/LES/surfaceMountedCube against OpenFOAM: its DFSEM inlet fed by OpenFOAM's own boundaryFoam precursor, SA-IDDES,
# DEShybrid, leastSquares gradients, on the full case coarsened four times; three steps, every entry, and the same staging on
# Gauss gradients; IDDESDelta cell by cell against OpenFOAM's dump where tools/dumpSAIDDES is built; a control per defect.
add_test(NAME pimple_surfacemountedcube_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_surfacemountedcube_vs_openfoam.sh)
set_tests_properties(pimple_surfacemountedcube_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 3600
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# DEShybrid's blend as OpenFOAM assembles it, the linear share in the matrix: movingCone held still, a cyclic channel and a
# cyclicAMI one, the sensor and the factor held, six steps against OpenFOAM; the deferred form and the interfaces' old form
# as the controls.
add_test(NAME pimple_deshybrid_blend_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_deshybrid_blend_vs_openfoam.sh)
set_tests_properties(pimple_deshybrid_blend_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# movingCone's flow on the moving mesh, U, p and phi at three steps against OpenFOAM; the boundaries' start geometry as the control.
add_test(NAME pimple_moving_cone_flow_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_moving_cone_flow_vs_openfoam.sh)
set_tests_properties(pimple_moving_cone_flow_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1200)

# movingCone's dynamicMeshDict with staticFvMesh selected beside its motion solver's entries: the mesh stays put, as in OpenFOAM;
# U, p and phi at three steps against OpenFOAM, the motion solver read as before as the control.
add_test(NAME pimple_static_mesh_motion_entries_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_static_mesh_motion_entries_vs_openfoam.sh)
set_tests_properties(pimple_static_mesh_motion_entries_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1200)

# a moving mesh's restart in every direction against OpenFOAM (movingCone, velocityComponentLaplacian, Euler): brae from its own
# write and from OpenFOAM's, OpenFOAM from brae's, and brae's written moving state; the unread points, the unread Uf and the
# unwritten state as the controls.
add_test(NAME pimple_moving_restart_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_moving_restart_vs_openfoam.sh)
set_tests_properties(pimple_moving_restart_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800)

# a moving mesh updated every second step (updateInterval 2), continuous and restarted at indices 2 and 3, against OpenFOAM;
# the last move's mesh flux and wall velocity kept, and this run's own step count, as the controls.
add_test(NAME pimple_mesh_update_interval_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_mesh_update_interval_vs_openfoam.sh)
set_tests_properties(pimple_mesh_update_interval_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800)
# the moving mesh's update controls (runTime, adjustableRunTime, writeTime, none, onEnd) against OpenFOAM, continuous and
# restarted, with the step sequence that moves the mesh read from each code's points.
add_test(NAME pimple_mesh_update_controls_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_mesh_update_controls_vs_openfoam.sh)
set_tests_properties(pimple_mesh_update_controls_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 3600
                     RESOURCE_LOCK brae_gpu ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>")

# A case's own 0/cellMotionUx: OpenFOAM builds the cell motion field's patches from it (GeometricField.C:245-258), brae
# runs the types the point patches give it (fvMotionSolverTemplates.C:37-60) and refuses a file naming another, by
# name, on pimpleFoam's and rhoCentralFoam's movingCone; the premise is OpenFOAM's own run with and without the file
add_test(NAME cell_motion_file_types COMMAND ${PROJECT_SOURCE_DIR}/tests/cell_motion_file_types.sh)
set_tests_properties(cell_motion_file_types PROPERTIES SKIP_RETURN_CODE 77)

# The Maxwell model's sigma against OpenFOAM: planarPoiseuille's symmetryPlane takes the tensor's mirror average, planar
# Contraction's vanAlbada limiter is built from tr(sigma), and sigma stops on its own solver entry; two steps each, every
# solve tight, 1e-8; three controls.
add_test(NAME pimple_maxwell_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_maxwell_vs_openfoam.sh)
set_tests_properties(pimple_maxwell_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# IDDESDelta's y and wall normal from the case's wallDist method: exactDistance on a box over a sloped wall, y, hmax and
# delta per cell against OpenFOAM's own SpalartAllmarasIDDES (tools/dumpSAIDDES) at 1e-8; control meshWave.
add_test(NAME pimple_iddes_exact_distance_vs_openfoam COMMAND bash ${PROJECT_SOURCE_DIR}/tests/pimple_iddes_exact_distance_vs_openfoam.sh)
set_tests_properties(pimple_iddes_exact_distance_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 LABELS slow TIMEOUT 1800
                     ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae_pimpleFoam>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")
