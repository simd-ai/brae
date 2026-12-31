# THE BOUNDARY-CONDITION ROW GATES (tests/bc_rows/): one test per (solver, boundary-condition type) row, each the
# condition on a small 2-D channel against serial OpenFOAM v2412, with OpenFOAM's own run of the nearest plausible wrong
# form of the condition as its control (tests/bc_rows/row_gate.py says what every arm asserts). The rows are
# tests/bc_rows/rows.py's table; this file registers what `rows.py --list-registered` prints, so a row added there is a
# test here at the next configure once it is in tests/bc_rows/green.txt, the job that proved it beside it. A row whose
# gate is red is not registered: tests/bc_rows/red.txt names it and says why (what brae refuses, or the measured
# difference, and the job that measured it). A row in neither ledger has not run yet.
#
# Every row runs the default path: `brae -case`, the front door a customer runs, through tests/default_path_run.sh
# under the `default-path` label (tests/cmake/default_path.cmake), so the AMG-PCG and the colour orders the suite's
# case-solver variables would switch off are what the row measures. Their tier is the full one: each runs OpenFOAM two
# or three times and brae once or twice, about 20 to 90 s (tests/cmake/tiers.cmake's 5 s smoke rule leaves them out).
#
# Included by tests/CMakeLists.txt.

find_package(Python3 COMPONENTS Interpreter REQUIRED)
execute_process(COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/bc_rows/rows.py --list-registered
                OUTPUT_VARIABLE _bc_rows
                OUTPUT_STRIP_TRAILING_WHITESPACE
                RESULT_VARIABLE _bc_rows_rc)
if(NOT _bc_rows_rc EQUAL 0)
    message(FATAL_ERROR "tests/bc_rows/rows.py --list-registered failed (${_bc_rows_rc}): the row gates cannot be registered")
endif()
# a unit's own rows file (rows_<unit>.py, which rows.py reads) is a configure input too, the new ones included
file(GLOB _bc_unit_rows CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/tests/bc_rows/rows_*.py)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_bc_unit_rows})
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             ${PROJECT_SOURCE_DIR}/tests/bc_rows/rows.py
             ${PROJECT_SOURCE_DIR}/tests/bc_rows/fixtures.py
             ${PROJECT_SOURCE_DIR}/tests/bc_rows/red.txt
             ${PROJECT_SOURCE_DIR}/tests/bc_rows/green.txt)
string(REPLACE "\n" ";" _bc_rows "${_bc_rows}")
foreach(_row ${_bc_rows})
    string(REPLACE "/" "_" _name "${_row}")
    string(REPLACE "-" "_" _name "${_name}")
    add_test(NAME bc_row_${_name}
             COMMAND ${BRAE_DEFAULT_PATH_RUN} BRAE_BIN=$<TARGET_FILE:brae>
                     ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/bc_rows/row_gate.py ${_row})
    set_tests_properties(bc_row_${_name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900
                         LABELS "default-path;bc-row")
endforeach()

# A row replayed from recorded OpenFOAM runs still fails when brae's result is wrong (tests/of_refs_broken_brae.sh).
add_test(NAME of_refs_broken_brae
         COMMAND bash ${PROJECT_SOURCE_DIR}/tests/of_refs_broken_brae.sh ${PROJECT_SOURCE_DIR} $<TARGET_FILE:brae>)
set_tests_properties(of_refs_broken_brae PROPERTIES TIMEOUT 900 LABELS "default-path;bc-row"
                     ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")

# A row whose gate runs brae under one of the suite's case-solver variables (rows.py CASE_SOLVER: the user's decision D4,
# 2026-12-14, approved them for validation where they alter neither a condition's semantics nor the update order). It is
# not a default-path test: row_gate.py sets the row's own variable for brae and removes the other two, and prints the
# reason, which carries the default path's measured figure beside the case solver's.
execute_process(COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/bc_rows/rows.py --list-registered-case-solver
                OUTPUT_VARIABLE _bc_rows_cs
                OUTPUT_STRIP_TRAILING_WHITESPACE
                RESULT_VARIABLE _bc_rows_cs_rc)
if(NOT _bc_rows_cs_rc EQUAL 0)
    message(FATAL_ERROR "tests/bc_rows/rows.py --list-registered-case-solver failed (${_bc_rows_cs_rc})")
endif()
string(REPLACE "\n" ";" _bc_rows_cs "${_bc_rows_cs}")
foreach(_row ${_bc_rows_cs})
    string(REPLACE "/" "_" _name "${_row}")
    string(REPLACE "-" "_" _name "${_name}")
    add_test(NAME bc_row_${_name}
             COMMAND ${CMAKE_COMMAND} -E env BRAE_BIN=$<TARGET_FILE:brae>
                     ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/bc_rows/row_gate.py ${_row})
    set_tests_properties(bc_row_${_name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900
                         LABELS "case-solver;bc-row")
endforeach()

# The rows the GB10 runs in over 600 s take the GPU alone: beside a brae_gpu test atmNutkWallFunction went from 334 s to
# past 900 s. Each limit is at least twice its slowest GB10 pass, or 1.5 x a GH200-scaled estimate if it never passed.
foreach(_slow rhoCentralFoam_atmNutkWallFunction:900 rhoCentralFoam_atmNutkWallFunction_boundNut_sheared:900
              rhoCentralFoam_maxwellSlipU_variants:1800 pimpleFoam_uncoupledSixDoFRigidBodyDisplacement:1800
              rhoCentralFoam_nutURoughWallFunction_coeffs:1500 rhoCentralFoam_nutLowReWallFunction:2400
              rhoCentralFoam_nutUSpaldingWallFunction_newton:3600 rhoSimpleFoam_cyclicAMI_amiKeys:1800
              rhoSimpleFoam_cyclicAMI_switchWords:1500)
    string(REPLACE ":" ";" _slow "${_slow}")
    list(GET _slow 0 _name)
    list(GET _slow 1 _limit)
    if(NOT TEST bc_row_${_name})
        message(FATAL_ERROR "bc_rows.cmake: no row test bc_row_${_name} to give the GPU alone")
    endif()
    set_tests_properties(bc_row_${_name} PROPERTIES TIMEOUT ${_limit} RESOURCE_LOCK brae_gpu)
endforeach()

# atmNutkWallFunction's entries on the row's own cases (tests/bc_rows/atm_nutk_entries.py): a missing z0 refused by name as
# OpenFOAM refuses it at the read, and boundNut written as OpenFOAM writes it, in the four drivers that carry the row
add_test(NAME bc_row_atmNutkWallFunction_entries
         COMMAND ${BRAE_DEFAULT_PATH_RUN} BRAE_BIN=$<TARGET_FILE:brae>
                 ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/bc_rows/atm_nutk_entries.py)
set_tests_properties(bc_row_atmNutkWallFunction_entries PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900
                     LABELS "default-path;bc-row")

# atmBoundaryLayerInlet*'s six profile entries (tests/bc_rows/abl_inlet_entries.py): each one missing refused by name, as
# OpenFOAM refuses it at the read (atmBoundaryLayer.C:75-80, no default), in the four drivers that carry the row
add_test(NAME bc_row_atmBoundaryLayerInlet_entries
         COMMAND ${BRAE_DEFAULT_PATH_RUN} BRAE_BIN=$<TARGET_FILE:brae>
                 ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/bc_rows/abl_inlet_entries.py)
set_tests_properties(bc_row_atmBoundaryLayerInlet_entries PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900
                     LABELS "default-path;bc-row")

# writeControl timeStep on runTime.timeIndex() at a restart (tests/bc_rows/write_index_restart.py): the start's
# uniform/time index (Time.C:302-307) plus the iterations run, which `!(timeIndex_ % writeInterval_)` tests
# (Time.C:1111-1112), on simpleFoam's and rhoSimpleFoam's default paths
add_test(NAME bc_row_write_index_restart
         COMMAND ${BRAE_DEFAULT_PATH_RUN} BRAE_BIN=$<TARGET_FILE:brae>
                 ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/bc_rows/write_index_restart.py)
set_tests_properties(bc_row_write_index_restart PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900
                     LABELS "default-path;bc-row")

# A green row also run under an opt-in driver (rows.py UNDER): its gate again through tests/default_path_run.sh with
# that variable at 1, as bc_row_<row>_<suffix>, so the driver's arms run wherever the row does
execute_process(COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/bc_rows/rows.py --list-registered-under
                OUTPUT_VARIABLE _bc_rows_under
                OUTPUT_STRIP_TRAILING_WHITESPACE
                RESULT_VARIABLE _bc_rows_under_rc)
if(NOT _bc_rows_under_rc EQUAL 0)
    message(FATAL_ERROR "tests/bc_rows/rows.py --list-registered-under failed (${_bc_rows_under_rc})")
endif()
string(REPLACE "\n" ";" _bc_rows_under "${_bc_rows_under}")
foreach(_entry ${_bc_rows_under})
    string(REPLACE " " ";" _entry "${_entry}")
    list(GET _entry 0 _row)
    list(GET _entry 1 _var)
    list(GET _entry 2 _sfx)
    string(REPLACE "/" "_" _name "${_row}")
    string(REPLACE "-" "_" _name "${_name}")
    add_test(NAME bc_row_${_name}_${_sfx}
             COMMAND ${BRAE_DEFAULT_PATH_RUN} BRAE_BIN=$<TARGET_FILE:brae> ${_var}=1
                     ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/bc_rows/row_gate.py ${_row})
    set_tests_properties(bc_row_${_name}_${_sfx} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900
                         LABELS "default-path;bc-row")
endforeach()
