cmake_minimum_required(VERSION 3.16)
project(onnx2c99 VERSION 0.1.0 LANGUAGES C)

# Portability: Linux, macOS/BSD (any POSIX system) and Windows (MinGW-w64 or
# MSVC). No CPU-specific flags or intrinsics anywhere: no -march, no SIMD,
# no endianness assumptions.

# The converter builds as C11: the protoc-generated ONNX code represents
# proto3 oneofs as anonymous unions, which C99 lacks. The *generated* model
# code and src/ops are still strict C99 (enforced by the tests; see
# docs/CODEGEN.md).
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Library type of the operator library (src/ops):
#   OFF (default) static:  libonnx2c99_ops.a  (Linux, macOS, MinGW)
#                          onnx2c99_ops.lib   (MSVC)
#   ON            shared:  libonnx2c99_ops.so / .dylib, or onnx2c99_ops.dll
#                          plus its onnx2c99_ops.lib import library (MSVC)
option(ONNX2C99_OPS_SHARED
  "Build the operator library as a shared library instead of a static one" OFF)

include(GNUInstallDirs)

# Put every executable and DLL in the top of the build tree, so a shared
# onnx2c99_ops.dll sits next to the test programs that load it on Windows.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

if(MSVC)
  # MSVC deprecates fopen/snprintf/... in favor of its non-portable *_s
  # variants; silence that rather than diverge from ISO C.
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

# On POSIX systems the C math functions live in libm, which must be linked
# explicitly; on Windows (MinGW CRT / UCRT) they are part of the C runtime.
set(ONNX2C99_LIBM "")
if(UNIX)
  set(ONNX2C99_LIBM m)
endif()

# Warning flags for code that only has to be portable (converter, tests).
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  set(ONNX2C99_WARN -Wall -Wextra -Wpedantic)
elseif(MSVC)
  set(ONNX2C99_WARN /W4)
else()
  set(ONNX2C99_WARN "")
endif()

# Vendored protobuf-c runtime + protoc-generated ONNX message code.
# Regenerate src/onnx.pb-c.{c,h} with scripts/linux/gen-onnx-pb.sh or
# scripts/windows/gen-onnx-pb.ps1 (see README, "Updating the ONNX protobuf
# schema").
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
target_compile_options(onnx2c99 PRIVATE ${ONNX2C99_WARN})

# Older MinGW runtimes route printf to msvcrt, which chokes on C99 %lld;
# this switches to MinGW's own C99-conformant stdio implementation.
if(MINGW)
  target_compile_definitions(onnx2c99 PRIVATE __USE_MINGW_ANSI_STDIO=1)
endif()

# Operator kernel library (fp32 + int8), FACE-style strict C99: only
# <stddef.h>, <stdint.h>, <math.h>; no allocation, no recursion, no I/O.
# Built as C99 with -Werror on GCC/Clang so a violation breaks the build.
if(ONNX2C99_OPS_SHARED)
  set(ONNX2C99_OPS_KIND SHARED)
else()
  set(ONNX2C99_OPS_KIND STATIC)
endif()
set(ONNX2C99_OPS_HEADERS
  src/ops/ops.h
  src/ops/ops_common.h
  src/ops/ops_elementwise.h
  src/ops/ops_activation.h
  src/ops/ops_matmul.h
  src/ops/ops_conv.h
  src/ops/ops_pool.h
  src/ops/ops_layout.h
  src/ops/ops_quant.h
)
add_library(onnx2c99_ops ${ONNX2C99_OPS_KIND}
  src/ops/ops_common.c
  src/ops/ops_elementwise.c
  src/ops/ops_activation.c
  src/ops/ops_matmul.c
  src/ops/ops_conv.c
  src/ops/ops_pool.c
  src/ops/ops_layout.c
  src/ops/ops_quant.c
)
target_include_directories(onnx2c99_ops PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/ops>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/onnx2c99_ops>)
target_link_libraries(onnx2c99_ops PUBLIC ${ONNX2C99_LIBM})
set_target_properties(onnx2c99_ops PROPERTIES
  C_STANDARD 99
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR}
  PUBLIC_HEADER "${ONNX2C99_OPS_HEADERS}"
  # Shared builds on Windows: export every function without sprinkling
  # __declspec(dllexport) (a non-ISO extension) through the headers.
  WINDOWS_EXPORT_ALL_SYMBOLS ON)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(onnx2c99_ops PRIVATE
    -Wall -Wextra -Wpedantic -Werror -Wconversion -Wshadow
    -Wstrict-prototypes -Wmissing-prototypes -Wcast-qual -Wfloat-equal -Wundef)
elseif(MSVC)
  target_compile_options(onnx2c99_ops PRIVATE /W4)
endif()

# `cmake --install build --prefix <dir>` installs the converter, the
# operator library and its headers (<dir>/include/onnx2c99_ops/ops.h).
install(TARGETS onnx2c99 onnx2c99_ops
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/onnx2c99_ops)

enable_testing()
add_subdirectory(tests)
