#!/bin/sh
# build.sh - configure, build and test onnx2c99 with CMake. Linux
# counterpart of scripts/windows/build.ps1. POSIX sh, so it also runs on
# macOS and the BSDs.
#
# Uses the repo-local CMake from scripts/linux/get-cmake.sh when present,
# else the cmake on PATH. Compiler: $CC if set, else CMake's default.
#
# Usage: scripts/linux/build.sh [--clean] [--shared] [--no-test]
#   --clean    remove the build directory first
#   --shared   build the operator library as libonnx2c99_ops.so instead of
#              the default static libonnx2c99_ops.a
#   --no-test  skip ctest
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH= cd -- "$script_dir/../.." && pwd)
build_dir=$repo_root/build

clean=0
shared=OFF
run_tests=1
for arg in "$@"; do
    case $arg in
        --clean) clean=1 ;;
        --shared) shared=ON ;;
        --no-test) run_tests=0 ;;
        -h | --help)
            echo "usage: $0 [--clean] [--shared] [--no-test]"
            exit 0
            ;;
        *)
            echo "build.sh: unknown option '$arg'" >&2
            exit 2
            ;;
    esac
done

if [ -x "$repo_root/.toolchain/cmake/bin/cmake" ]; then
    echo "Using repo-local CMake: $repo_root/.toolchain/cmake/bin"
    PATH=$repo_root/.toolchain/cmake/bin:$PATH
    export PATH
elif ! command -v cmake >/dev/null 2>&1; then
    echo "build.sh: no cmake found. Run scripts/linux/get-cmake.sh first," \
         "or install CMake." >&2
    exit 1
fi

if [ "$clean" -eq 1 ]; then
    rm -rf "$build_dir"
fi

# Parallel job count: nproc (GNU), else sysconf via getconf (POSIX), else 2.
jobs=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)

cmake -S "$repo_root" -B "$build_dir" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DONNX2C99_OPS_SHARED="$shared"
cmake --build "$build_dir" --parallel "$jobs"

if [ "$run_tests" -eq 1 ]; then
    (cd "$build_dir" && ctest --output-on-failure)
fi

echo
echo "Build OK: $build_dir/onnx2c99"
