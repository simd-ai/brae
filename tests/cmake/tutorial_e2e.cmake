# STOCK TUTORIALS END TO END (the user's decision of 2026-12-18). OPT-IN, -DBRAE_TUTORIAL_E2E=ON, and in no tier: each
# test stages one setup of tests/e2e/cases.txt as shipped, runs serial OpenFOAM three times (the base run and the two
# variants that make its envelope) and brae's default path, all to the case's endTime, and passes only for class 1 of
# tests/e2e/compare.py's rule. A test is minutes on the small laminar cases and hours of serial OpenFOAM on the large
# ones. Label tutorial_e2e; `default-path`, so the case-solver variables are unset (tests/CMakeLists.txt) and brae runs
# as `brae -case` does (tests/default_path_run.sh, called by run_case.sh).
#
# Included by tests/CMakeLists.txt.

option(BRAE_TUTORIAL_E2E "register the stock-tutorial end-to-end tests (label tutorial_e2e)" OFF)
if(BRAE_TUTORIAL_E2E)
    file(STRINGS ${PROJECT_SOURCE_DIR}/tests/e2e/cases.txt _e2e_lines REGEX "^[A-Za-z]")
    foreach(_e2e_line ${_e2e_lines})
        string(REPLACE " " ";" _e2e_fields "${_e2e_line}")
        list(GET _e2e_fields 0 _e2e_solver)
        list(GET _e2e_fields 1 _e2e_setup)
        string(REGEX REPLACE "^(multiphase|incompressible)/" "" _e2e_id "${_e2e_setup}")
        string(REPLACE "/setups.orig/" "_" _e2e_id "${_e2e_id}")
        string(REGEX REPLACE "[/#]" "_" _e2e_id "${_e2e_id}")
        add_test(NAME tutorial_e2e_${_e2e_id}
                 COMMAND bash ${PROJECT_SOURCE_DIR}/tests/e2e/run_case.sh all ${_e2e_solver} ${_e2e_setup}
                         ${PROJECT_BINARY_DIR}/tutorial_e2e/${_e2e_id})
        set_tests_properties(tutorial_e2e_${_e2e_id} PROPERTIES
                             LABELS "tutorial_e2e;default-path"
                             TIMEOUT 172800
                             SKIP_RETURN_CODE 77
                             ENVIRONMENT "BRAE_BIN=$<TARGET_FILE:brae>;BRAE_OF_TUTORIALS=${BRAE_OF_TUTORIALS}")
    endforeach()
endif()
