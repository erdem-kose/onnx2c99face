#!/bin/sh
# gen-onnx-pb.sh - regenerate src/onnx.pb-c.{c,h} from the official ONNX
# protobuf schema. Linux counterpart of scripts/windows/gen-onnx-pb.ps1.
# POSIX sh.
#
# The generated files are committed, so normal builds never need this
# script or any protobuf tooling. Run it to move to a newer ONNX schema
# (ONNX_TAG) or a newer protoc / protoc-gen-c.
#
# Needs protoc and protoc-gen-c on PATH, e.g.
#   Debian/Ubuntu: apt install protobuf-compiler protobuf-c-compiler
#   Fedora:        dnf install protobuf-compiler protobuf-c-compiler
# The vendored runtime in third_party/protobuf-c must be the same or a newer
# protobuf-c version than protoc-gen-c (see the notes in the .ps1 script).
#
# Usage: ONNX_TAG=v1.22.0 scripts/linux/gen-onnx-pb.sh
set -eu

ONNX_TAG=${ONNX_TAG:-v1.22.0}

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH= cd -- "$script_dir/../.." && pwd)
work_dir=$repo_root/.toolchain/protoc-c

for tool in protoc protoc-gen-c; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "gen-onnx-pb.sh: '$tool' not found on PATH (see the header of" \
             "this script for install hints)" >&2
        exit 1
    fi
done
protoc --version
protoc-gen-c --version 2>/dev/null | head -n 1 || true

mkdir -p "$work_dir"

# onnx.proto3 is the proto3-syntax copy of the ONNX schema; saved as
# onnx.proto so the generated files are named onnx.pb-c.*.
url=https://raw.githubusercontent.com/onnx/onnx/$ONNX_TAG/onnx/onnx.proto3
echo "Fetching $url"
if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 -o "$work_dir/onnx.proto" "$url"
else
    wget -O "$work_dir/onnx.proto" "$url"
fi

protoc "--plugin=protoc-gen-c=$(command -v protoc-gen-c)" "-I$work_dir" \
    "--c_out=$repo_root/src" "$work_dir/onnx.proto"

echo
echo "Regenerated src/onnx.pb-c.c / src/onnx.pb-c.h from ONNX $ONNX_TAG"
echo "Rebuild and run ctest before committing the result."
