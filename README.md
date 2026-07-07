# onnx2c99

Convert ONNX models into standalone, FACE-style **C99** source code.

`onnx2c99` is a small, dependency-free command-line tool that reads an ONNX
model file (protobuf wire format, parsed natively — no libprotobuf needed) and
emits a pair of C99 files (`<model>.h` / `<model>.c`) containing:

- All weights/initializers as `static const float` arrays (fp32 only for now)
- One inference function per model with explicit, correctly-shaped
  input/output parameters
- No dynamic memory allocation, no recursion, no I/O, no globals with
  external linkage other than the public API

The generated code targets the coding conventions expected in
[FACE™ (Future Airborne Capability Environment)](https://www.opengroup.org/face)
/ safety-critical environments — see [docs/CODEGEN.md](docs/CODEGEN.md).

## Status

**Working MVP.** Supported op set (fp32): `Gemm`, `MatMul`, `Add`
(broadcasting), `Relu`, `Flatten`, `Softmax`, `Conv` (2-D, groups=1),
`MaxPool` (2-D). Unsupported ops fail with a clear error naming the op.
End-to-end tests convert small MLP and conv models, compile the generated
code with `-std=c99 -Wall -Wextra -Wpedantic -Werror`, and check outputs
against numpy references (`ctest`).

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
src/            Converter sources (C99, no external dependencies)
  main.c        CLI entry point
  pb_reader.*   Minimal protobuf wire-format reader
  onnx_model.h  In-memory model representation
  onnx_parser.* ONNX (.onnx) -> onnx_model structures
  codegen.*     onnx_model -> C99 emission
scripts/        Toolchain bootstrap + build helpers (PowerShell / Python)
docs/           Generated-code conventions (FACE-style rules)
tests/          Test models and end-to-end checks
```

## License

MIT — see [LICENSE](LICENSE).
