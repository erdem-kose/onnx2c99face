cmake_minimum_required(VERSION 3.16)
project(onnx2c99 VERSION 0.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(onnx2c99
  src/main.c
  src/pb_reader.c
  src/onnx_parser.c
  src/codegen.c
)

target_include_directories(onnx2c99 PRIVATE src)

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
