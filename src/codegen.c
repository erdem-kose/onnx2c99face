/* codegen.c - onnx_model -> C99 emission. TODO: implement. */
#include <stdio.h>
#include <string.h>

#include "codegen.h"

int codegen_emit(const onnx_model *model, const codegen_options *opts,
                 char *errbuf, size_t errbuf_size)
{
    /* TODO:
     *  1. Shape inference: walk nodes in order, compute every intermediate
     *     tensor's static shape from input shapes + attributes. Fail on
     *     dynamic dims (except a leading batch dim of 1).
     *  2. Emit header: banner, include guard, SIZE/DIM macros for each
     *     graph input/output, prototype of <model>_run().
     *  3. Emit source: banner, static const float weight arrays, static
     *     scratch buffers for intermediates, one static function per op
     *     (or inline loops), and the public <model>_run() driving them.
     *  4. Everything per docs/CODEGEN.md: C99 only, <stddef.h>/<stdint.h>/
     *     <math.h> only, no malloc, no recursion, 4-space indent.
     */
    (void)model; (void)opts;
    snprintf(errbuf, errbuf_size, "codegen_emit: not implemented yet");
    return 1;
}
