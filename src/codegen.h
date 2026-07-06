/*
 * codegen.h - emit FACE-style C99 from an onnx_model.
 *
 * The rules the emitted code must follow are in docs/CODEGEN.md; treat that
 * file as the specification.
 */
#ifndef ONNX2C99_CODEGEN_H
#define ONNX2C99_CODEGEN_H

#include "onnx_model.h"

typedef struct {
    /* Sanitized model name: lowercase [a-z0-9_], first char alphabetic.
     * Used as prefix for all public identifiers and macros. */
    const char *model_name;
    /* Output paths, e.g. "generated/model.h" / "generated/model.c". */
    const char *header_path;
    const char *source_path;
    /* Original .onnx file name, for the generated banner comment. */
    const char *source_model_file;
} codegen_options;

/*
 * Generates <model>.h and <model>.c.
 *
 * Returns 0 on success, nonzero on failure (unsupported op, non-static
 * shape, I/O error, ...); message in errbuf.
 *
 * MVP op set (fp32): Gemm, MatMul, Add, Relu, Flatten, Softmax,
 * Conv (2D), MaxPool. Unknown ops must fail loudly, naming the op.
 */
int codegen_emit(const onnx_model *model, const codegen_options *opts,
                 char *errbuf, size_t errbuf_size);

#endif /* ONNX2C99_CODEGEN_H */
