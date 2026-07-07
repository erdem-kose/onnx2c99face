# End-to-end tests, all in C (no Python): make_models builds tiny .onnx
# fixtures + reference IO values via protobuf-c serialization, onnx2c99
# converts them, the generated C99 is compiled with the strict flags from
# docs/CODEGEN.md, and the outputs are compared against the references.

if(NOT CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  message(STATUS "tests: skipped (strict-flag checks need GCC or Clang)")
  return()
endif()

set(GEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(MODEL_DIR ${CMAKE_CURRENT_BINARY_DIR}/models)
set(STRICT_FLAGS -std=c99 -Wall -Wextra -Wpedantic -Werror)

# 1. Test-model generator (also a pack/unpack round-trip check: it
# serializes with the same onnx.pb-c code the converter parses with).
add_executable(make_models make_models.c)
target_link_libraries(make_models PRIVATE onnx_pb)

add_custom_command(
  OUTPUT
    ${MODEL_DIR}/mlp.onnx ${MODEL_DIR}/mlp_io.txt
    ${MODEL_DIR}/conv.onnx ${MODEL_DIR}/conv_io.txt
  COMMAND ${CMAKE_COMMAND} -E make_directory ${MODEL_DIR}
  COMMAND make_models ${MODEL_DIR}
  DEPENDS make_models
  COMMENT "Generating test ONNX models (make_models)"
  VERBATIM)

# 2./3. Per model: convert with onnx2c99, then build runner + generated code
# with the strict flags (this is what enforces docs/CODEGEN.md rule 1), and
# 4. register the numeric comparison as a ctest.
function(onnx2c99_add_model_test MODEL UPPER)
  add_custom_command(
    OUTPUT ${GEN_DIR}/${MODEL}.h ${GEN_DIR}/${MODEL}.c
    COMMAND onnx2c99 ${MODEL_DIR}/${MODEL}.onnx
            -o ${GEN_DIR}/${MODEL} -n ${MODEL}
    DEPENDS onnx2c99 ${MODEL_DIR}/${MODEL}.onnx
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
    COMMAND test_${MODEL} ${MODEL_DIR}/${MODEL}_io.txt)
endfunction()

onnx2c99_add_model_test(mlp MLP)
onnx2c99_add_model_test(conv CONV)
