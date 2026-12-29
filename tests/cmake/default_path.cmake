# DEFAULT-PATH TESTS, the user's decision D6 (2026-11-20): coverage of what `brae -case` runs for a customer, beside
# the suite's case-solver arrangement, which stays as it is. Every test here
#   - carries the `default-path` label, which unsets the three case-solver variables tests/CMakeLists.txt appends to
#     every test (its ENVIRONMENT_MODIFICATION block);
#   - runs through tests/default_path_run.sh, which fails if any of the three is still set and removes every other
#     BRAE_* variable brae reads, so `brae` runs as a customer's does;
#   - runs `brae`, the front door, which hands the case to the solver its controlDict names;
#   - holds the default path to a bound an EXISTING gate established, named beside it: none sets a tolerance of its
#     own. Where that gate measured the case-solver path, its bound is reused as it stands and the line says so.
# Their tier is tests/cmake/tiers.cmake's rule, measured on the GB10 (2026-11-21, ctest -j1): seven took at most 5 s
# and are in its smoke list; rotatingCylinders (8 s), shockTube (29 s) and pitzDaily (27 s: the developed-start gate
# runs an OpenFOAM precursor and OpenFOAM decomposed in two and four) are labelled slow.
#
# Included by tests/CMakeLists.txt.

set(BRAE_DEFAULT_PATH_RUN ${PROJECT_SOURCE_DIR}/tests/default_path_run.sh)

# simpleFoam: rotatingCylinders AS SHIPPED (laminar, MRF, U on a GaussSeidel smoothSolver: the colour rule's default
# order), converged, against OpenFOAM at tutorial_rotatingcylinders's bounds (solver_simplefoam.cmake), which that gate
# holds the case-solver path to. tests/tutorial_vs_openfoam.sh runs the front door as `brae .`, the same case
# directory as `-case .` (gpuSimpleFoam.cu: a bare word is the case).
add_test(NAME default_path_simplefoam_rotatingcylinders
         COMMAND ${BRAE_DEFAULT_PATH_RUN} ${PROJECT_SOURCE_DIR}/tests/tutorial_vs_openfoam.sh
                 rotatingCylinders U=2e-03,p=3e-03)
set_tests_properties(default_path_simplefoam_rotatingcylinders PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800
                     LABELS "default-path;slow" ENVIRONMENT "BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# pimpleFoam: the committed pitzDaily made transient and all-Neumann, from an OpenFOAM precursor at t0 = 0.002, ten
# steps against OpenFOAM pimpleFoam at pimple_pressure_reference_developed's bound (10x OpenFOAM's own np2/np4
# spread, computed in the run; tests/pimple_pressure_reference_developed_vs_openfoam.sh), its three controls included.
# That gate runs brae_pimpleFoam itself; none of the three variables reaches pimpleFoam, so its bound is the default
# path's already: here the front door hands the case over.
add_test(NAME default_path_pimplefoam_pitzdaily
         COMMAND ${BRAE_DEFAULT_PATH_RUN} bash ${PROJECT_SOURCE_DIR}/tests/pimple_pressure_reference_developed_vs_openfoam.sh
                 $<TARGET_FILE:brae> ${PROJECT_SOURCE_DIR}/validation/pitzDaily
                 ${PROJECT_BINARY_DIR}/default_path_pimplefoam_work)
set_tests_properties(default_path_pimplefoam_pitzdaily PROPERTIES SKIP_RETURN_CODE 125 TIMEOUT 1800
                     LABELS "default-path;slow")

# rhoSimpleFoam: validation/rhoBox (heated duct) to steady state, its default (pre-mirror) driver against OpenFOAM at
# rho_vs_openfoam's bound (L2 1e-5 on T and p, validation/rho_vs_openfoam.sh:20).
add_test(NAME default_path_rhosimplefoam_rhobox
         COMMAND ${BRAE_DEFAULT_PATH_RUN} ${PROJECT_SOURCE_DIR}/tests/default_path_rhosimplefoam_vs_openfoam.sh
                 $<TARGET_FILE:brae>)
set_tests_properties(default_path_rhosimplefoam_rhobox PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900
                     LABELS default-path)

# interFoam: capillaryRise (W row: meshed by its Allrun, two pinned steps) on the device with the AMG-PCG on p_rgh and
# pcorr, against OpenFOAM at the pressure rule's own bound, 3.8e-12 (tests/interfoam_write/amg_pcg/capillary_rise.sh).
add_test(NAME default_path_interfoam_capillaryrise
         COMMAND ${BRAE_DEFAULT_PATH_RUN} ${PROJECT_SOURCE_DIR}/tests/default_path_interfoam_vs_openfoam.sh
                 $<TARGET_FILE:brae>)
set_tests_properties(default_path_interfoam_capillaryrise PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800
                     LABELS default-path
                     ENVIRONMENT "BUILD=${PROJECT_BINARY_DIR};BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# rhoCentralFoam: shockTube AS SHIPPED, through tests/rho_central_shocktube_vs_openfoam.sh unchanged, with the front
# door as its binary (BRAE_RCF_BIN, which no brae source reads): every arm of that gate at its own bounds. Its arm S is
# the customer's run; none of the three variables reaches rhoCentralFoam.
add_test(NAME default_path_rhocentralfoam_shocktube
         COMMAND ${BRAE_DEFAULT_PATH_RUN} BRAE_RCF_BIN=$<TARGET_FILE:brae>
                 ${PROJECT_SOURCE_DIR}/tests/rho_central_shocktube_vs_openfoam.sh)
set_tests_properties(default_path_rhocentralfoam_shocktube PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900
                     LABELS "default-path;slow;rhocentral" ENVIRONMENT "BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# THE DEFAULT simpleFoam DRIVER'S ARMS of two gates that run only the opt-in rebuilt driver (BRAE_SIMPLEFOAM_V2=1):
# write_cadence_vs_openfoam and timeloop_vs_openfoam. The arms red today for a known defect are left out, named in
# each script's header: the final directory written whatever the cadence (audit E-G13), and endTime read as an integer.
add_test(NAME default_path_write_cadence_vs_openfoam
         COMMAND ${BRAE_DEFAULT_PATH_RUN} ${PROJECT_SOURCE_DIR}/tests/default_path_write_cadence_vs_openfoam.sh
                 $<TARGET_FILE:brae>)
set_tests_properties(default_path_write_cadence_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600
                     LABELS default-path)
add_test(NAME default_path_timeloop_vs_openfoam
         COMMAND ${BRAE_DEFAULT_PATH_RUN} ${PROJECT_SOURCE_DIR}/tests/default_path_timeloop_vs_openfoam.sh
                 $<TARGET_FILE:brae>)
set_tests_properties(default_path_timeloop_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900
                     LABELS default-path)

# RUN-TO-RUN IDENTITY on the default paths that are bit-reproducible (audit E-G22): the same case twice through
# `brae -case`, every file written byte-identical, with a one-byte control (tests/default_path_determinism.sh):
# rhoSimpleFoam's default driver (rhoBox), interFoam's device loop (damBreak) and rhoCentralFoam's CUDA arm
# (shockTube). simpleFoam's is tests/determinism_gate.sh (determinism_kepsilon, determinism_komega); pimpleFoam's
# spread is measured, not asserted.
foreach(_case rhoBox damBreak shockTube)
    string(TOLOWER ${_case} _name)
    add_test(NAME default_path_determinism_${_name}
             COMMAND ${BRAE_DEFAULT_PATH_RUN} ${PROJECT_SOURCE_DIR}/tests/default_path_determinism.sh
                     $<TARGET_FILE:brae> ${_case})
    set_tests_properties(default_path_determinism_${_name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900
                         LABELS default-path ENVIRONMENT "BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")
endforeach()

# THE SINGLE-GPU MEMORY SAVINGS, each the only path: one refined case per solver, every written file of the default run
# byte for byte that of a run under the slab stress (BRAE_MEMX_ALLOC_SPLIT_STRESS=1, which the gate sets on its own arm:
# every block given back filled with 0xff, extents moved), with each saving's controls, which also show its code runs on the
# case. Each gate has a reference arm too, which runs only where BRAE_REFERENCE_BRAE names a brae built from an earlier tree
# (tests/default_path_run.sh keeps that variable, which no brae source reads). ctest runs without it, so the reference arm
# says NOT RUN.
#
# The device pool's slabs; CONTROL: extents cut short.
foreach(_case pitzDaily pitzDailyT rhoBox damBreak corner)
    string(TOLOWER ${_case} _name)
    add_test(NAME memory_alloc_split_${_name}
             COMMAND ${BRAE_DEFAULT_PATH_RUN} ${PROJECT_SOURCE_DIR}/tests/memory_alloc_split_identity.sh
                     $<TARGET_FILE:brae> ${_case})
    set_tests_properties(memory_alloc_split_${_name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800
                         LABELS "default-path;slow" ENVIRONMENT "BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")
endforeach()

# DeviceSimpleSolver's persistent buffers, and the cases a saving does not cover, which run the code it replaced there;
# CONTROLS: boundary arrays shared by length alone, the plain deltaCoeffs released on an orthogonal laplacian.
foreach(_case pitzDaily pitzDailyT rhoBox refusals)
    string(TOLOWER ${_case} _name)
    add_test(NAME memory_persist_${_name}
             COMMAND ${BRAE_DEFAULT_PATH_RUN} ${PROJECT_SOURCE_DIR}/tests/memory_persist_identity.sh
                     $<TARGET_FILE:brae> ${_case})
    set_tests_properties(memory_persist_${_name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800
                         LABELS "default-path;slow" ENVIRONMENT "BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")
endforeach()

# The turbulence closures and the scalar transport hand their temporaries back at the last read; CONTROLS: one buffer released
# before its last read, in the transport and in the closure.
foreach(_case pitzDaily pitzDailySST pitzDailyT rhoBox)
    string(TOLOWER ${_case} _name)
    add_test(NAME memory_turb_${_name}
             COMMAND ${BRAE_DEFAULT_PATH_RUN} ${PROJECT_SOURCE_DIR}/tests/memory_turb_identity.sh
                     $<TARGET_FILE:brae> ${_case})
    set_tests_properties(memory_turb_${_name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800
                         LABELS "default-path;slow" ENVIRONMENT "BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")
endforeach()

# The momentum assembly's temporaries, grad(p), the momentum matrix and an unread grad(U) go back at their last read; a
# cyclicAMI pair keeps grad(p) where it was. CONTROLS: each releases a buffer too early.
foreach(_case pitzDaily pitzDailyLim pitzDailyT rhoBox pipeCyclic)
    string(TOLOWER ${_case} _name)
    add_test(NAME memory_life_${_name}
             COMMAND ${BRAE_DEFAULT_PATH_RUN} ${PROJECT_SOURCE_DIR}/tests/memory_lifetimes_identity.sh
                     $<TARGET_FILE:brae> ${_case})
    set_tests_properties(memory_life_${_name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800
                         LABELS "default-path;slow" ENVIRONMENT "BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")
endforeach()

# grad(U) made once a momentum assembly and held for its other sites of the same form, and under the check every taking
# site's own gradient is the held one bit for bit. CONTROLS: the first assembly's tensor held across every later U; every
# gradient family released before the loop that reads the held blocks.
foreach(_case pitzDaily pitzDailyLim pitzDailyLV pitzDailyLap pitzDailyT chanDES pipeCyclic rhoBox)
    string(TOLOWER ${_case} _name)
    add_test(NAME memory_gradu_${_name}
             COMMAND ${BRAE_DEFAULT_PATH_RUN} ${PROJECT_SOURCE_DIR}/tests/memory_gradu_identity.sh
                     $<TARGET_FILE:brae> ${_case})
    set_tests_properties(memory_gradu_${_name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800
                         LABELS "default-path;slow" ENVIRONMENT "BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")
endforeach()

# The pressure AMG-PCG's lean buffers, and the same AMG cache; CONTROL: the finest rows never filled again.
foreach(_case pitzDaily pitzDailyT rhoBox damBreak)
    string(TOLOWER ${_case} _name)
    add_test(NAME memory_pressure_${_name}
             COMMAND ${BRAE_DEFAULT_PATH_RUN} ${PROJECT_SOURCE_DIR}/tests/memory_pressure_identity.sh
                     $<TARGET_FILE:brae> ${_case})
    set_tests_properties(memory_pressure_${_name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800
                         LABELS "default-path;slow" ENVIRONMENT "BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")
endforeach()

# The old levels aged by a swap and released after their last reader, the all-zero boundary state arrays on one zero block
# and the host heap trim, and a restart continues as the continuous run. CONTROLS: the second levels taken as absent,
# released early, a nonzero write through a zero view, a corrupted zero block.
foreach(_case backward euler crankNicolson simple rhoBox)
    string(TOLOWER ${_case} _name)
    add_test(NAME memory_oldlevels_${_name}
             COMMAND ${BRAE_DEFAULT_PATH_RUN} ${PROJECT_SOURCE_DIR}/tests/memory_oldlevels_identity.sh
                     $<TARGET_FILE:brae> ${_case})
    set_tests_properties(memory_oldlevels_${_name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800
                         LABELS "default-path;slow" ENVIRONMENT "BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")
endforeach()

# THE MESH CACHE ON A MAPPED MESH (tests/bc_rows/defx_mesh_cache.py): a row's case through `brae -case` twice, the mesh
# cache cold (BRAE_MESH_CACHE=1 writes it) and then warm (the cache read in place of the ASCII mesh), every file written
# byte-identical and each run within the row's own bound of OpenFOAM: a mappedPatch's offset (simpleFoam/mapped), a
# cyclicAMI's separationVector (simpleFoam/cyclicAMI), a mappedWall pair's samplePatch from createBaffles
# (rhoSimpleFoam's coupled baffle). The cache held none of them. Its control is BRAE_CONTROL_MESH_CACHE_DROP_MAPPED=1.
# pimpleFoam is not among them: its runs are not bit-reproducible (the determinism block above).
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME default_path_mesh_cache_mapped_rows
         COMMAND ${BRAE_DEFAULT_PATH_RUN} BRAE_BIN=$<TARGET_FILE:brae>
                 ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/bc_rows/defx_mesh_cache.py
                 simpleFoam/mapped simpleFoam/cyclicAMI rhoSimpleFoam/compressible-turbulentTemperatureCoupledBaffleMixed)
set_tests_properties(default_path_mesh_cache_mapped_rows PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800
                     LABELS default-path)

# totalPressure's p0 IS A FIELD (tests/total_pressure_p0_field_vs_openfoam.sh): a table, `constant` or bare p0 on
# totalPressure is refused by name at start-up on simpleFoam, pimpleFoam, rhoSimpleFoam and interFoam, where OpenFOAM
# stops on the same three (Field.C:221-265); `uniform` and `$internalField` run on both.
add_test(NAME total_pressure_p0_field_vs_openfoam
         COMMAND ${BRAE_DEFAULT_PATH_RUN} BRAE_BIN=$<TARGET_FILE:brae>
                 bash ${PROJECT_SOURCE_DIR}/tests/total_pressure_p0_field_vs_openfoam.sh)
set_tests_properties(total_pressure_p0_field_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800
                     LABELS "default-path;slow" ENVIRONMENT "BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")

# `useImplicit true` where OpenFOAM stops on it (tests/use_implicit_vs_openfoam.py): a solved field's patch on a patch or
# wall polyPatch ("Not implemented", polyPatch.H:349-354) and a solved U ("Implicit option is not allowed for type:
# vector", fvMatrixSolve.C:116-120), on all five solvers (interFoam: k, p_rgh, alpha.water): brae stops before any
# step with OpenFOAM's message; one control per solver (BRAE_CONTROL_USE_IMPLICIT_IGNORED=1) runs (interFoam: to its
# first write, where its writer refuses an entry it does not write back). Where OpenFOAM reads the flag past, the rows
# of tests/bc_rows/rows_uimp.py gate the run.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME use_implicit_vs_openfoam
         COMMAND ${BRAE_DEFAULT_PATH_RUN} BRAE_BIN=$<TARGET_FILE:brae>
                 ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/use_implicit_vs_openfoam.py)
set_tests_properties(use_implicit_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800
                     LABELS default-path)

# pimpleFoam's correctPhi runs Jacobi-PCG on pcorr and pcorrFinal whatever the entry names, and says so
# (tests/pcorr_solver_notice.py): GAMG's notice, and brae within OpenFOAM's PCG with diagonal by the bc_rows bound that
# pimpleFoam/solverNorm-pcorr-iterating holds this channel to; no notice on that entry. CONTROL BRAE_CONTROL_PCORR_SOLVER_UNANNOUNCED=1.
add_test(NAME pcorr_solver_notice
         COMMAND ${BRAE_DEFAULT_PATH_RUN} BRAE_BIN=$<TARGET_FILE:brae>
                 ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/pcorr_solver_notice.py)
set_tests_properties(pcorr_solver_notice PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800
                     LABELS default-path)
