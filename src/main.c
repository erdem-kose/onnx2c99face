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
 *
 * Portability: ISO C plus one directory-creation call, which is _mkdir on
 * Windows and POSIX mkdir everywhere else (Linux, macOS, BSDs, ...).
 */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L /* mkdir() under -std=c11 */
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#ifdef _WIN32
#include <direct.h>
#define ONNX2C99_MKDIR(p) _mkdir(p)
#else
#include <sys/stat.h>
#include <sys/types.h>
#define ONNX2C99_MKDIR(p) mkdir((p), 0755)
#endif

#include "onnx_parser.h"
#include "codegen.h"

#define ONNX2C99_VERSION "0.1.0"
#define PATH_BUF 1024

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
    FILE *f = fopen(path, "rb");
    long size;
    uint8_t *buf;

    *out_len = 0;
    if (f == NULL) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    size = ftell(f);
    if (size < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    buf = (uint8_t *)malloc(size > 0 ? (size_t)size : 1);
    if (buf == NULL) {
        fclose(f);
        return NULL;
    }
    if (size > 0 && fread(buf, 1, (size_t)size, f) != (size_t)size) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_len = (size_t)size;
    return buf;
}

/* Last path component (after any '/' or '\\'). */
static const char *path_basename(const char *path)
{
    const char *b = path;
    const char *p;
    for (p = path; *p != '\0'; p++) {
        if (*p == '/' || *p == '\\') {
            b = p + 1;
        }
    }
    return b;
}

/* Base name of the model file without a trailing ".onnx" (case-insensitive). */
static void model_basename(const char *path, char *out, size_t out_size)
{
    const char *base = path_basename(path);
    size_t len = strlen(base);

    if (len >= 5) {
        const char *ext = base + len - 5;
        if (ext[0] == '.' &&
            tolower((unsigned char)ext[1]) == 'o' &&
            tolower((unsigned char)ext[2]) == 'n' &&
            tolower((unsigned char)ext[3]) == 'n' &&
            tolower((unsigned char)ext[4]) == 'x') {
            len -= 5;
        }
    }
    if (len >= out_size) {
        len = out_size - 1;
    }
    memcpy(out, base, len);
    out[len] = '\0';
}

/* Sanitizes a string into a C identifier: lowercase [a-z0-9_], first char
 * alphabetic (prefixed with 'm' otherwise), never empty. */
static void sanitize_name(const char *in, char *out, size_t out_size)
{
    size_t w = 0;
    size_t i;

    for (i = 0; in[i] != '\0' && w + 1 < out_size; i++) {
        unsigned char c = (unsigned char)in[i];
        if (isalnum(c)) {
            out[w++] = (char)tolower(c);
        } else {
            out[w++] = '_';
        }
    }
    out[w] = '\0';

    if (out[0] == '\0') {
        snprintf(out, out_size, "model");
    } else if (!isalpha((unsigned char)out[0])) {
        char tmp[PATH_BUF];
        snprintf(tmp, sizeof(tmp), "m%s", out);
        snprintf(out, out_size, "%s", tmp);
    }
}

/* Creates every directory on the dirname part of the prefix (mkdir -p style).
 * Already-existing directories are fine. */
static void make_output_dirs(const char *prefix)
{
    char buf[PATH_BUF];
    size_t i;

    snprintf(buf, sizeof(buf), "%s", prefix);
    for (i = 0; buf[i] != '\0'; i++) {
        if ((buf[i] == '/' || buf[i] == '\\') && i > 0) {
            char saved = buf[i];
            /* Skip drive roots like "C:\" and duplicate separators. */
            if (buf[i - 1] == ':' || buf[i - 1] == '/' || buf[i - 1] == '\\') {
                continue;
            }
            buf[i] = '\0';
            (void)ONNX2C99_MKDIR(buf);
            buf[i] = saved;
        }
    }
}

static void print_shape(const onnx_tensor *t)
{
    int j;
    printf("[");
    for (j = 0; j < t->ndim; j++) {
        printf("%s%lld", j ? "x" : "", (long long)t->dims[j]);
    }
    printf("]");
}

int main(int argc, char **argv)
{
    const char *model_path = NULL;
    const char *out_prefix_arg = NULL;
    const char *model_name_arg = NULL;
    char base[PATH_BUF];
    char name[PATH_BUF];
    char prefix[PATH_BUF];
    char header_path[PATH_BUF + 8]; /* room for prefix + ".h"/".c" */
    char source_path[PATH_BUF + 8];
    char errbuf[512];
    uint8_t *data;
    size_t len;
    onnx_model *model;
    codegen_options opts;
    int i;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0) {
            if (i + 1 >= argc) {
                usage();
                return 2;
            }
            out_prefix_arg = argv[++i];
        } else if (strcmp(argv[i], "-n") == 0) {
            if (i + 1 >= argc) {
                usage();
                return 2;
            }
            model_name_arg = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage();
            return 0;
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "onnx2c99: unknown option '%s'\n", argv[i]);
            usage();
            return 2;
        } else if (model_path == NULL) {
            model_path = argv[i];
        } else {
            fprintf(stderr, "onnx2c99: unexpected argument '%s'\n", argv[i]);
            usage();
            return 2;
        }
    }
    if (model_path == NULL) {
        usage();
        return 2;
    }

    model_basename(model_path, base, sizeof(base));
    if (model_name_arg != NULL) {
        sanitize_name(model_name_arg, name, sizeof(name));
    } else {
        sanitize_name(base, name, sizeof(name));
    }
    if (out_prefix_arg != NULL) {
        snprintf(prefix, sizeof(prefix), "%s", out_prefix_arg);
    } else {
        snprintf(prefix, sizeof(prefix), "%s", base[0] != '\0' ? base : name);
    }
    snprintf(header_path, sizeof(header_path), "%s.h", prefix);
    snprintf(source_path, sizeof(source_path), "%s.c", prefix);

    data = read_file(model_path, &len);
    if (data == NULL) {
        fprintf(stderr, "onnx2c99: cannot read '%s'\n", model_path);
        return 1;
    }

    /* onnx_model is large (fixed-capacity tables); keep it off the stack. */
    model = (onnx_model *)malloc(sizeof(*model));
    if (model == NULL) {
        fprintf(stderr, "onnx2c99: out of memory\n");
        free(data);
        return 1;
    }

    if (onnx_parse(data, len, model, errbuf, sizeof(errbuf)) != 0) {
        fprintf(stderr, "onnx2c99: %s: %s\n", model_path, errbuf);
        free(model);
        free(data);
        return 1;
    }
    free(data);

    make_output_dirs(prefix);

    opts.model_name = name;
    opts.header_path = header_path;
    opts.source_path = source_path;
    opts.source_model_file = path_basename(model_path);

    if (codegen_emit(model, &opts, errbuf, sizeof(errbuf)) != 0) {
        fprintf(stderr, "onnx2c99: %s: %s\n", model_path, errbuf);
        free(model);
        return 1;
    }

    printf("model   : %s (opset %lld)\n", name, (long long)model->opset);
    printf("nodes   : %d\n", model->n_nodes);
    printf("weights : %d initializer(s)\n", model->n_initializers);
    for (i = 0; i < model->n_inputs; i++) {
        printf("input  %d: %s ", i, model->inputs[i].name);
        print_shape(&model->inputs[i]);
        printf("\n");
    }
    for (i = 0; i < model->n_outputs; i++) {
        printf("output %d: %s ", i, model->outputs[i].name);
        print_shape(&model->outputs[i]);
        printf("\n");
    }
    printf("wrote   : %s, %s\n", header_path, source_path);

    free(model);
    return 0;
}
