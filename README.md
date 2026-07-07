# onnx2c99face

Convert ONNX models into standalone, FACE-style **C99** source code.

`onnx2c99face` is a small, self-contained command-line tool that reads an ONNX
model file and emits a pair of C99 files (`<model>.h` / `<model>.c`)
containing:

- All weights/initializers as `static const float` arrays (fp32 only for now)
- One inference function per model with explicit, correctly-shaped
  input/output parameters
- No dynamic memory allocation, no recursion, no I/O, no globals with
  external linkage other than the public API

The generated code targets the coding conventions expected in
[FACE™ (Future Airborne Capability Environment)](https://www.opengroup.org/face)
/ safety-critical environments — see [docs/CODEGEN.md](docs/CODEGEN.md).

The `.onnx` file is parsed with real protobuf machinery: the official ONNX
schema (`onnx.proto`) compiled to C by `protoc-gen-c`, running on the
vendored [protobuf-c](https://github.com/protobuf-c/protobuf-c) runtime in
`third_party/`. Both the generated `src/onnx.pb-c.{c,h}` and the runtime are
committed, so building needs no protobuf installation, no Python — just a C
compiler and CMake.

## Status

**Working MVP.** Supported op set (fp32): `Gemm`, `MatMul`, `Add`
(broadcasting), `Relu`, `Flatten`, `Softmax`, `Conv` (2-D, groups=1),
`MaxPool` (2-D). Unsupported ops fail with a clear error naming the op.
End-to-end tests (`ctest`) build small MLP and conv models in C via
protobuf-c serialization, convert them, compile the generated code with
`-std=c99 -Wall -Wextra -Wpedantic -Werror`, and check outputs against
independent reference computations.

## Quick start (Windows)

No toolchain installed? The bootstrap script downloads a portable MinGW-w64
into `.toolchain/` (local to this repo, nothing is installed system-wide):

```powershell
# 1. Fetch a temporary MinGW-w64 toolchain into .toolchain\
powershell -ExecutionPolicy Bypass -File scripts\get-mingw.ps1
# ...and a portable CMake too, if you don't have one installed:
powershell -ExecutionPolicy Bypass -File scripts\get-cmake.ps1

# 2. Configure + build with CMake (uses the local toolchain automatically)
powershell -ExecutionPolicy Bypass -File scripts\build.ps1

# 3. Convert a model
build\onnx2c99.exe model.onnx -o generated\model
#   -> generated\model.h, generated\model.c
```

On Linux/macOS just use your system compiler:

```sh
cmake -B build -G "Unix Makefiles" && cmake --build build
./build/onnx2c99 model.onnx -o generated/model
```

## Generated API shape

For a model with one input `[1,1,28,28]` and one output `[1,10]` the emitted
header looks like:

```c
#include "model.h"

float in[MODEL_INPUT_0_SIZE];   /* 784 */
float out[MODEL_OUTPUT_0_SIZE]; /* 10  */

model_run(in, out);
```

All buffers are caller-provided; the generated code performs no allocation.

## Repository layout

```
src/            Converter sources
  main.c        CLI entry point
  onnx.pb-c.*   protoc-generated ONNX messages (committed; see below)
  onnx_model.h  In-memory model representation
  onnx_parser.* unpacked protobuf -> onnx_model structures (fp32 checks)
  codegen.*     onnx_model -> C99 emission
third_party/    Vendored protobuf-c runtime (BSD-2-Clause)
scripts/        Toolchain bootstrap + build + schema regen (PowerShell)
docs/           Generated-code conventions (FACE-style rules)
tests/          C test-model generator + end-to-end numeric checks
```

## Updating the ONNX protobuf schema

`src/onnx.pb-c.c/.h` are generated from the official `onnx.proto3` and
committed, so this is only needed when moving to a newer ONNX schema or
protobuf toolchain:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\gen-onnx-pb.ps1 -OnnxTag v1.22.0
```

The script fetches `protoc` + `protoc-gen-c` as prebuilt archives into the
repo-local `.toolchain\` (nothing installed system-wide) and regenerates the
files. When updating, keep three things in sync — the pinned toolchain
package versions in the script, the vendored `third_party/protobuf-c`
runtime (must be the same or newer protobuf-c version than `protoc-gen-c`),
and the `-OnnxTag`; details are in the script header. Rebuild and run
`ctest` afterwards, then commit the regenerated files.

## License

MIT — see [LICENSE](LICENSE). The vendored protobuf-c runtime in
`third_party/protobuf-c/` is BSD-2-Clause (its license file is included
there).
