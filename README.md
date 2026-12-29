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
/ safety-critical environments — see [docs/CODEGEN.md](docs/CODEGEN.md) and
[docs/FACE.md](docs/FACE.md).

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
independent reference computations. A separate operator library
(`src/ops`, see below) provides fp32 + int8 kernels; the converter does not
use it yet.

## Platforms

Linux, macOS/BSD (any POSIX system), and Windows (MinGW-w64 or MSVC). The
code is plain ISO C: no compiler extensions, no CPU-specific code
(intrinsics, `-march`, endianness assumptions), and no OS calls apart from
one directory-creation call in the CLI (`mkdir` on POSIX, `_mkdir` on
Windows). Build helper scripts are in `scripts/linux/` (POSIX `sh`) and
`scripts/windows/` (PowerShell).

## Quick start (Linux / POSIX)

Needs a C compiler (gcc or clang) and CMake >= 3.16:

```sh
# Optional: no CMake installed? Fetch a portable one into .toolchain/
sh scripts/linux/get-cmake.sh

# Configure + build + run the tests
sh scripts/linux/build.sh            # add --shared for libonnx2c99_ops.so

# Convert a model
./build/onnx2c99 model.onnx -o generated/model
#   -> generated/model.h, generated/model.c
```

Or with plain CMake: `cmake -B build && cmake --build build && ctest --test-dir build`.

## Quick start (Windows)

No toolchain installed? The bootstrap scripts download a portable MinGW-w64
and CMake into `.toolchain\`. Everything stays local to this repo; nothing
is installed system-wide:

```powershell
# 1. Fetch a temporary MinGW-w64 toolchain (and CMake, if you have none)
powershell -ExecutionPolicy Bypass -File scripts\windows\get-mingw.ps1
powershell -ExecutionPolicy Bypass -File scripts\windows\get-cmake.ps1

# 2. Configure + build + test (uses the local toolchain automatically)
powershell -ExecutionPolicy Bypass -File scripts\windows\build.ps1   # -Shared for a DLL

# 3. Convert a model
build\onnx2c99.exe model.onnx -o generated\model
```

With Visual Studio: `cmake -B build`, `cmake --build build --config Release`,
then `ctest --test-dir build -C Release`. Under MSVC the numeric tests run,
but the strict `-std=c99 -Werror` checks of the generated code need GCC or
Clang.

## Operator library (`src/ops`)

`libonnx2c99_ops` holds portable C99 kernels for the simplest ONNX operators,
in **fp32 and int8**:

- element-wise ops with broadcasting
- activations, Softmax
- MatMul, Gemm, Conv2D
- pooling, Transpose, Concat
- QuantizeLinear / DequantizeLinear, MatMulInteger, QLinearMatMul,
  QLinearConv, QLinearAdd / QLinearMul

It follows the same FACE-style rules as the generated code. CMake builds it
as a **static library** by default (`libonnx2c99_ops.a`, or
`onnx2c99_ops.lib` with MSVC); pass `-DONNX2C99_OPS_SHARED=ON` for
`.so`/`.dylib`/`.dll`. `cmake --install` installs it along with its
headers. See [docs/OPS.md](docs/OPS.md) for the operator table and
conventions.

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
src/              Converter sources
  main.c          CLI entry point
  onnx.pb-c.*     protoc-generated ONNX messages (committed; see below)
  onnx_model.h    In-memory model representation
  onnx_parser.*   unpacked protobuf -> onnx_model structures (fp32 checks)
  codegen.*       onnx_model -> C99 emission
  ops/            Operator library (fp32 + int8 kernels, strict C99)
third_party/      Vendored protobuf-c runtime (BSD-2-Clause)
scripts/linux/    POSIX sh: get-cmake, build, schema regen
scripts/windows/  PowerShell: get-mingw, get-cmake, build, schema regen
docs/             CODEGEN.md (generated-code rules), OPS.md (operator
                  library), FACE.md + the FACE Technical Standard PDF
tests/            Op unit tests, C test-model generator, end-to-end checks
.github/          CI: Linux, macOS, Windows (MSVC + MinGW), static + shared
```

## Updating the ONNX protobuf schema

`src/onnx.pb-c.c/.h` are generated from the official `onnx.proto3` and
committed, so this is only needed when moving to a newer ONNX schema or
protobuf toolchain:

```sh
ONNX_TAG=v1.22.0 sh scripts/linux/gen-onnx-pb.sh   # needs protoc + protoc-gen-c on PATH
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts\windows\gen-onnx-pb.ps1 -OnnxTag v1.22.0
```

The Windows script fetches `protoc` + `protoc-gen-c` as prebuilt archives
into the repo-local `.toolchain\` (nothing installed system-wide); on Linux
install them from your package manager (`protobuf-compiler
protobuf-c-compiler` on Debian/Ubuntu). When updating, keep three things in sync — the pinned toolchain
package versions in the script, the vendored `third_party/protobuf-c`
runtime (must be the same or newer protobuf-c version than `protoc-gen-c`),
and the `-OnnxTag`; details are in the script header. Rebuild and run
`ctest` afterwards, then commit the regenerated files.

## License

MIT — see [LICENSE](LICENSE). The vendored protobuf-c runtime in
`third_party/protobuf-c/` is BSD-2-Clause (its license file is included
there).
