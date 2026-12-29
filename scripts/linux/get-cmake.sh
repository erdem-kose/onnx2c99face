#!/bin/sh
# get-cmake.sh - download a portable CMake into <repo>/.toolchain/cmake for
# temporary, repo-local use (nothing installed system-wide). Linux
# counterpart of scripts/windows/get-cmake.ps1. POSIX sh; needs curl or wget
# and tar.
#
# Source: official Kitware releases (github.com/Kitware/CMake). The pinned
# version below is used unless CMAKE_VERSION is set in the environment.
#
# Only needed when the system has no (or too old a) CMake: on most
# distributions `apt install cmake` / `dnf install cmake` is simpler.
set -eu

CMAKE_VERSION=${CMAKE_VERSION:-4.5.2}

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH= cd -- "$script_dir/../.." && pwd)
toolchain_dir=$repo_root/.toolchain
cmake_dir=$toolchain_dir/cmake
cmake_exe=$cmake_dir/bin/cmake

if [ -x "$cmake_exe" ]; then
    echo "CMake already present: $cmake_exe"
    "$cmake_exe" --version | head -n 1
    exit 0
fi

case $(uname -s) in
    Linux) ;;
    *)
        echo "get-cmake.sh: only Linux binaries are fetched; install CMake with" \
             "your system package manager on $(uname -s)." >&2
        exit 1
        ;;
esac

case $(uname -m) in
    x86_64 | amd64) arch=x86_64 ;;
    aarch64 | arm64) arch=aarch64 ;;
    *)
        echo "get-cmake.sh: no prebuilt CMake for $(uname -m); install it with" \
             "your system package manager." >&2
        exit 1
        ;;
esac

name=cmake-$CMAKE_VERSION-linux-$arch
url=https://github.com/Kitware/CMake/releases/download/v$CMAKE_VERSION/$name.tar.gz
archive=$toolchain_dir/$name.tar.gz

mkdir -p "$toolchain_dir"
echo "Downloading: $url"
if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 -o "$archive" "$url"
elif command -v wget >/dev/null 2>&1; then
    wget -O "$archive" "$url"
else
    echo "get-cmake.sh: need curl or wget" >&2
    exit 1
fi

echo "Extracting to $toolchain_dir ..."
rm -rf "${toolchain_dir:?}/$name"
gzip -dc "$archive" | tar -xf - -C "$toolchain_dir"
rm -f "$archive"
rm -rf "$cmake_dir"
mv "$toolchain_dir/$name" "$cmake_dir"

if [ ! -x "$cmake_exe" ]; then
    echo "get-cmake.sh: $cmake_exe not found after extraction" >&2
    exit 1
fi

echo
echo "CMake ready at: $cmake_dir"
"$cmake_exe" --version | head -n 1
