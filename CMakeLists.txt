cmake_minimum_required(VERSION 3.16)
project(onnx2c99 VERSION 0.1.0 LANGUAGES C)

# The converter builds as C11: the protoc-generated ONNX code represents
# proto3 oneofs as anonymous unions, which C99 lacks. The *generated* model
# code is still strict C99 (enforced by the tests; see docs/CODEGEN.md).
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Vendored protobuf-c runtime + protoc-generated ONNX message code.
# Regenerate src/onnx.pb-c.{c,h} with scripts/gen-onnx-pb.ps1 (see README,
# "Updating the ONNX protobuf schema").
add_library(onnx_pb STATIC
  src/onnx.pb-c.c
  third_party/protobuf-c/protobuf-c.c
)
target_include_directories(onnx_pb PUBLIC third_party src)

add_executable(onnx2c99
  src/main.c
  src/onnx_parser.c
  src/codegen.c
)

target_include_directories(onnx2c99 PRIVATE src)
target_link_libraries(onnx2c99 PRIVATE onnx_pb)

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(onnx2c99 PRIVATE -Wall -Wextra -Wpedantic)
elseif(MSVC)
  target_compile_options(onnx2c99 PRIVATE /W4)
endif()

# Older MinGW runtimes route printf to msvcrt, which chokes on C99 %lld;
# this switches to MinGW's own C99-conformant stdio implementation.
if(MINGW)
  target_compile_definitions(onnx2c99 PRIVATE __USE_MINGW_ANSI_STDIO=1)
endif()

enable_testing()
add_subdirectory(tests)
