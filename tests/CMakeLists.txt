# End-to-end tests: generate tiny .onnx models (requires Python + onnx pkg),
# convert them with onnx2c99, compile the generated C99 with the strict flags
# from docs/CODEGEN.md, and compare outputs against reference values produced
# at model-creation time.

if(NOT CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  message(STATUS "tests: skipped (strict-flag checks need GCC or Clang)")
  return()
endif()

find_program(ONNX2C99_PYTHON NAMES python python3)
if(NOT ONNX2C99_PYTHON)
  message(STATUS "tests: skipped (no python found for make_test_model.py)")
  return()
endif()

set(GEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(STRICT_FLAGS -std=c99 -Wall -Wextra -Wpedantic -Werror)

# 1. Test models + reference IO values (both models come from one script run).
add_custom_command(
  OUTPUT
    ${CMAKE_CURRENT_SOURCE_DIR}/mlp.onnx
    ${CMAKE_CURRENT_SOURCE_DIR}/mlp_io.txt
    ${CMAKE_CURRENT_SOURCE_DIR}/conv.onnx
    ${CMAKE_CURRENT_SOURCE_DIR}/conv_io.txt
  COMMAND ${ONNX2C99_PYTHON} ${CMAKE_SOURCE_DIR}/scripts/make_test_model.py
  DEPENDS ${CMAKE_SOURCE_DIR}/scripts/make_test_model.py
  COMMENT "Generating test ONNX models (scripts/make_test_model.py)"
  VERBATIM)

# 2./3. Per model: convert with onnx2c99, then build runner + generated code
# with the strict flags (this is what enforces docs/CODEGEN.md rule 1), and
# 4. register the numeric comparison as a ctest.
function(onnx2c99_add_model_test MODEL UPPER)
  add_custom_command(
    OUTPUT ${GEN_DIR}/${MODEL}.h ${GEN_DIR}/${MODEL}.c
    COMMAND onnx2c99 ${CMAKE_CURRENT_SOURCE_DIR}/${MODEL}.onnx
            -o ${GEN_DIR}/${MODEL} -n ${MODEL}
    DEPENDS onnx2c99 ${CMAKE_CURRENT_SOURCE_DIR}/${MODEL}.onnx
    COMMENT "onnx2c99: generating ${MODEL}.h/.c"
    VERBATIM)

  add_executable(test_${MODEL}
    ${CMAKE_CURRENT_SOURCE_DIR}/test_runner.c
    ${GEN_DIR}/${MODEL}.c)
  target_include_directories(test_${MODEL} PRIVATE ${GEN_DIR})
  target_compile_options(test_${MODEL} PRIVATE ${STRICT_FLAGS})
  target_compile_definitions(test_${MODEL} PRIVATE
    TEST_MODEL_HEADER="${MODEL}.h"
    TEST_RUN=${MODEL}_run
    TEST_IN_SIZE=${UPPER}_INPUT_0_SIZE
    TEST_OUT_SIZE=${UPPER}_OUTPUT_0_SIZE)

  add_test(NAME ${MODEL}_numeric
    COMMAND test_${MODEL} ${CMAKE_CURRENT_SOURCE_DIR}/${MODEL}_io.txt)
endfunction()

onnx2c99_add_model_test(mlp MLP)
onnx2c99_add_model_test(conv CONV)
