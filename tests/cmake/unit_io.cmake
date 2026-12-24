# Dictionaries, fields and Function1. Reading and writing what OpenFOAM writes: dictionary expansion (#include, #eval,
# scoped macros), binary and gzip fields, Function1 and coded/expression entries, function-object and fvOptions
# dictionaries.
#
# Included by tests/CMakeLists.txt.

add_executable(test_gpu_coded_bc ${PROJECT_SOURCE_DIR}/tests/test_gpu_coded_bc.cu)
target_include_directories(test_gpu_coded_bc PRIVATE ${BRAE_HEADER_DIRS})
target_link_libraries(test_gpu_coded_bc PRIVATE brae_core)
add_test(NAME gpu_coded_bc COMMAND test_gpu_coded_bc)

# OpenFOAM's `type coded;` Function1, host side: the snippet compiles and loads, x reaches it, a
# function-local static lives for the process, and the keys brae cannot reproduce are refused by name.
# No OpenFOAM oracle here -- that is rho_coded_function1_vs_openfoam, which this covers underneath and
# which exits 77 where OpenFOAM is not installed.
add_executable(test_coded_function1 ${PROJECT_SOURCE_DIR}/tests/test_coded_function1.cu)
target_include_directories(test_coded_function1 PRIVATE ${BRAE_HEADER_DIRS})
target_link_libraries(test_coded_function1 PRIVATE brae_core)
add_test(NAME coded_function1 COMMAND test_coded_function1)

# OpenFOAM's `type expression;` PatchFunction1 evaluator, host side, without OpenFOAM: the grammar's
# precedence and associativity, the field lookups in OpenFOAM's order, Foam::max's NaN side, mag() of a
# vector, and every token outside the carried subset refused by name. The OpenFOAM oracle is
# rho_patch_expression_vs_openfoam, which exits 77 where OpenFOAM is not installed.
add_executable(test_patch_expr ${PROJECT_SOURCE_DIR}/tests/test_patch_expr.cu)
target_include_directories(test_patch_expr PRIVATE ${BRAE_HEADER_DIRS})
target_link_libraries(test_patch_expr PRIVATE brae_core)
add_test(NAME patch_expr COMMAND test_patch_expr)

add_executable(test_fields_bc ${PROJECT_SOURCE_DIR}/tests/test_fields_bc.cu)
target_include_directories(test_fields_bc PRIVATE ${BRAE_HEADER_DIRS})
target_link_libraries(test_fields_bc PRIVATE brae_core)
add_test(NAME fields_bc
         COMMAND test_fields_bc ${PROJECT_SOURCE_DIR}/validation/pitzDaily282)

add_executable(test_tvm_mapping ${PROJECT_SOURCE_DIR}/tests/test_tvm_mapping.cu)
target_include_directories(test_tvm_mapping PRIVATE ${BRAE_HEADER_DIRS})
target_link_libraries(test_tvm_mapping PRIVATE brae_core)
add_test(NAME tvm_mapping COMMAND test_tvm_mapping)

add_executable(test_foam_constants ${PROJECT_SOURCE_DIR}/tests/test_foam_constants.cu)
target_include_directories(test_foam_constants PRIVATE ${BRAE_HEADER_DIRS})
target_link_libraries(test_foam_constants PRIVATE brae_core)
add_test(NAME foam_constants COMMAND test_foam_constants)

# Group C: fvSchemes entries must resolve within their own sub-dictionary (C1-C4).
add_executable(test_scheme_blocks ${PROJECT_SOURCE_DIR}/tests/test_scheme_blocks.cu)
target_include_directories(test_scheme_blocks PRIVATE ${BRAE_HEADER_DIRS})
target_link_libraries(test_scheme_blocks PRIVATE brae_core)
add_test(NAME scheme_blocks COMMAND test_scheme_blocks)

add_executable(test_overset_refused ${PROJECT_SOURCE_DIR}/tests/test_overset_refused.cu)
target_include_directories(test_overset_refused PRIVATE ${BRAE_HEADER_DIRS})
target_link_libraries(test_overset_refused PRIVATE brae_core)
add_executable(test_uniform_function1 ${PROJECT_SOURCE_DIR}/tests/test_uniform_function1.cu)
target_include_directories(test_uniform_function1 PRIVATE ${BRAE_HEADER_DIRS})
target_link_libraries(test_uniform_function1 PRIVATE brae_core)
add_test(NAME uniform_function1 COMMAND test_uniform_function1)

# The shared Function1 evaluator (function1_new.cuh) against OpenFOAM's own Function1<Type>::New, value() and integrate()
# on every form makeFunction1s.C registers, scalar and vector (tools/evalFunction1/evalFunction1.H in a coded function
# object as the oracle); the control changes one key of every form. The script carries the bound and what it claims.
add_executable(test_function1_forms ${PROJECT_SOURCE_DIR}/tests/test_function1_forms.cu)
target_include_directories(test_function1_forms PRIVATE ${BRAE_HEADER_DIRS})
target_link_libraries(test_function1_forms PRIVATE brae_core)
add_test(NAME function1_forms_vs_openfoam COMMAND ${PROJECT_SOURCE_DIR}/tests/function1_forms_vs_openfoam.sh)
set_tests_properties(function1_forms_vs_openfoam PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

add_test(NAME overset_refused
         COMMAND test_overset_refused ${PROJECT_SOURCE_DIR}/validation/pitzDaily)

add_executable(test_boundary_subdict_skip ${PROJECT_SOURCE_DIR}/tests/test_boundary_subdict_skip.cu)
target_include_directories(test_boundary_subdict_skip PRIVATE ${BRAE_HEADER_DIRS} ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(test_boundary_subdict_skip PRIVATE brae_core)
add_test(NAME boundary_subdict_skip COMMAND test_boundary_subdict_skip)

# OpenFOAM's uniform list `N{v}` (UListIO.C:119-123; ListIO.C:196-289 reads it as N copies) through the tokenizer, the
# dictionary reader (its list getters, $variables, a malformed one refused by name) and the field reader, with the entries
# after it intact, and OpenFOAM v2412's own write of the form (tests/data/dict_uniform_list/U). Its control re-runs the
# binary with BRAE_CONTROL_UNIFORM_LIST_SPLIT=1 and requires every check red.
add_executable(test_dict_uniform_list ${PROJECT_SOURCE_DIR}/tests/test_dict_uniform_list.cu)
target_include_directories(test_dict_uniform_list PRIVATE ${BRAE_HEADER_DIRS})
target_link_libraries(test_dict_uniform_list PRIVATE brae_core)
target_compile_definitions(test_dict_uniform_list PRIVATE DICT_UNIFORM_LIST_DATA="${PROJECT_SOURCE_DIR}/tests/data/dict_uniform_list")
add_test(NAME dict_uniform_list COMMAND test_dict_uniform_list)

# Repeated keywords, #inputMode and #include in fvSchemes and fvSolution against OpenFOAM's foamDictionary -expand, through
# the resolver and every reader of the two files; its control re-runs it under BRAE_CONTROL_DICT_ENTRIES_AS_WRITTEN=1.
add_executable(test_dict_entries ${PROJECT_SOURCE_DIR}/tests/test_dict_entries.cu)
target_include_directories(test_dict_entries PRIVATE ${BRAE_HEADER_DIRS})
target_link_libraries(test_dict_entries PRIVATE brae_core)
add_test(NAME dict_entries COMMAND test_dict_entries)

add_executable(test_dict_scoped_macro ${PROJECT_SOURCE_DIR}/tests/test_dict_scoped_macro.cu)
target_include_directories(test_dict_scoped_macro PRIVATE ${BRAE_HEADER_DIRS} ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(test_dict_scoped_macro PRIVATE brae_core)
add_test(NAME dict_scoped_macro COMMAND test_dict_scoped_macro)

add_executable(test_eval_scoped ${PROJECT_SOURCE_DIR}/tests/test_eval_scoped.cu)
target_include_directories(test_eval_scoped PRIVATE ${BRAE_HEADER_DIRS})
target_link_libraries(test_eval_scoped PRIVATE brae_core)
add_test(NAME eval_scoped COMMAND test_eval_scoped)

add_executable(test_hbya_inletoutlet ${PROJECT_SOURCE_DIR}/tests/test_hbya_inletoutlet.cu)
target_include_directories(test_hbya_inletoutlet PRIVATE ${BRAE_HEADER_DIRS} ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(test_hbya_inletoutlet PRIVATE brae_core)
add_test(NAME hbya_inletoutlet COMMAND test_hbya_inletoutlet)

add_executable(test_gz_field_write ${PROJECT_SOURCE_DIR}/tests/test_gz_field_write.cu)
target_include_directories(test_gz_field_write PRIVATE ${BRAE_HEADER_DIRS} ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(test_gz_field_write PRIVATE brae_core)
add_test(NAME gz_field_write COMMAND test_gz_field_write)

add_executable(test_fan_pressure ${PROJECT_SOURCE_DIR}/tests/test_fan_pressure.cu)
target_include_directories(test_fan_pressure PRIVATE ${BRAE_HEADER_DIRS} ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(test_fan_pressure PRIVATE brae_core)
add_test(NAME fan_pressure COMMAND test_fan_pressure)

add_executable(test_binary_field_read ${PROJECT_SOURCE_DIR}/tests/test_binary_field_read.cu)
target_include_directories(test_binary_field_read PRIVATE ${BRAE_HEADER_DIRS} ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(test_binary_field_read PRIVATE brae_core)
add_test(NAME binary_field_read COMMAND test_binary_field_read)
# nutUSpaldingWallFunction's own tolerance and maxIter, and calcNut's keep branch (brief 2026-11-11 #18)
add_executable(test_nut_spalding_controls ${PROJECT_SOURCE_DIR}/tests/test_nut_spalding_controls.cu)
target_include_directories(test_nut_spalding_controls PRIVATE ${BRAE_HEADER_DIRS} ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(test_nut_spalding_controls PRIVATE brae_core)
add_test(NAME nut_spalding_controls COMMAND test_nut_spalding_controls)

add_executable(test_fixed_mean ${PROJECT_SOURCE_DIR}/tests/test_fixed_mean.cu)
target_include_directories(test_fixed_mean PRIVATE ${BRAE_HEADER_DIRS} ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(test_fixed_mean PRIVATE brae_core)
add_test(NAME fixed_mean COMMAND test_fixed_mean)

# A scalar within 1e-300 of zero reads as 0 on the dictionary's and the field reader's paths, as OpenFOAM's readScalar
# reads it (Scalar.C:104-109); foamDictionary is the oracle the test's expectations were taken from
add_executable(test_scalar_underflow ${PROJECT_SOURCE_DIR}/tests/test_scalar_underflow.cu)
target_include_directories(test_scalar_underflow PRIVATE ${BRAE_HEADER_DIRS})
target_link_libraries(test_scalar_underflow PRIVATE brae_core)
add_test(NAME scalar_underflow COMMAND test_scalar_underflow)
