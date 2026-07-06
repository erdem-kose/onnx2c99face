/*
 * main.c - onnx2c99 CLI entry point.
 *
 * Usage:
 *   onnx2c99 <model.onnx> [-o <out_prefix>] [-n <model_name>]
 *
 *   -o <out_prefix>   Output path prefix; emits <out_prefix>.h and
 *                     <out_prefix>.c (default: model file name sans .onnx).
 *   -n <model_name>   Identifier prefix for the generated API (default:
 *                     sanitized base name of the model file).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "onnx_parser.h"
#include "codegen.h"

#define ONNX2C99_VERSION "0.1.0"

static void usage(void)
{
    fprintf(stderr,
            "onnx2c99 %s - ONNX -> FACE-style C99 converter (fp32)\n"
            "usage: onnx2c99 <model.onnx> [-o <out_prefix>] [-n <model_name>]\n",
            ONNX2C99_VERSION);
}

/* Reads a whole file into a malloc'd buffer; returns NULL on failure. */
static uint8_t *read_file(const char *path, size_t *out_len)
{
    /* TODO: fopen("rb"), fseek/ftell, fread */
    (void)path; (void)out_len;
    return NULL;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        usage();
        return 2;
    }

    /* TODO:
     *  1. Parse arguments (-o, -n) and derive defaults from the model path.
     *  2. read_file() the .onnx bytes.
     *  3. onnx_parse() into an onnx_model (it is large: allocate it, do not
     *     put it on the stack).
     *  4. codegen_emit() the .h/.c pair; create the output directory if the
     *     prefix contains one.
     *  5. Print a short summary: model name, op count, inputs/outputs with
     *     shapes, output file paths.
     */
    fprintf(stderr, "onnx2c99: not implemented yet\n");
    return 1;
}
