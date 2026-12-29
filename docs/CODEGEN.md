# Generated-code conventions (FACE-style C99)

`onnx2c99face` emits code intended to be acceptable in FACE™ / safety-critical
codebases. Every rule below is a hard requirement on the **generated**
`<model>.h` / `<model>.c` pair (the converter itself is ordinary desktop code).
The operator library in `src/ops` follows the language, memory and
portability rules too (see [OPS.md](OPS.md)); it additionally supports int8.
The standard these rules are modeled on is described in [FACE.md](FACE.md).

## Language and portability

1. Strict C99 (`-std=c99 -Wall -Wextra -Wpedantic` clean), no compiler
   extensions, no implementation-defined behavior relied upon. No
   CPU-specific code: no intrinsics, inline assembly, endianness or
   alignment assumptions.
2. Only `<stddef.h>`, `<stdint.h>`, and `<math.h>` may be included.
   `<stdio.h>`, `<stdlib.h>`, and any OS/POSIX headers are forbidden.
3. fp32 only: all tensors are `float`; math calls use the `f`-suffixed
   functions (`expf`, `fmaxf`, `sqrtf`, ...).

## Memory and control flow

4. No dynamic allocation (`malloc`/`calloc`/`realloc`/`free`), ever.
5. No recursion. Loop bounds are compile-time constants derived from tensor
   shapes.
6. Intermediate activations live in `static` file-scope scratch buffers with
   internal linkage, sized at generation time. The public entry point is
   therefore **not reentrant** — document this in the header comment.
7. No `goto`, `setjmp`, signals, threads, or I/O of any kind.

## Naming and API contract

8. All public identifiers are prefixed with the sanitized model name
   (lowercase, `[a-z0-9_]`), e.g. `mnist_run`. Macros use the uppercase
   prefix, e.g. `MNIST_INPUT_0_SIZE`.
9. The header exposes, per graph input/output *i* (in graph order):
   - `#define <MODEL>_INPUT_<i>_SIZE  (<flat element count>)`
   - `#define <MODEL>_OUTPUT_<i>_SIZE (<flat element count>)`
   - shape macros: `#define <MODEL>_INPUT_<i>_DIM_<j> (<dim>)`
10. Exactly one inference entry point:

    ```c
    void <model>_run(const float *input_0, /* ..., */ float *output_0 /* , ... */);
    ```

    Inputs are `const float *`, outputs are `float *`, all caller-allocated,
    flat row-major (NCHW for 4-D tensors). Where the toolchain allows it,
    parameters carry `restrict`.
11. Weights are emitted as `static const float` arrays with internal linkage
    in the `.c` file, one array per initializer, with a comment giving the
    original tensor name and shape.

## Style

12. Include guards of the form `<MODEL>_H` (no `#pragma once`).
13. A generated banner comment at the top of both files: tool name/version,
    source model file name, opset, and generation date.
14. Fixed indentation (4 spaces), no tabs; lines <= 100 columns.
15. Every function has a brief block comment stating its purpose and the
    shapes involved.
