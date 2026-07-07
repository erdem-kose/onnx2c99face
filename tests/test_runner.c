/*
 * test_runner.c - numeric end-to-end check for generated model code.
 *
 * Compiled once per test model with these macros defined on the command line:
 *   TEST_MODEL_HEADER  e.g. "mlp.h"      (generated header to include)
 *   TEST_RUN           e.g. mlp_run      (generated entry point)
 *   TEST_IN_SIZE       e.g. MLP_INPUT_0_SIZE
 *   TEST_OUT_SIZE      e.g. MLP_OUTPUT_0_SIZE
 *
 * Usage: test_<model> <io_file>
 *
 * The io file (written by scripts/make_test_model.py) holds the flat input
 * values one per line, a blank line, then the expected flat output values.
 * The runner feeds the input through <model>_run() and fails if the max
 * absolute error against the reference exceeds 1e-5. All file I/O lives
 * here - the generated model code itself is I/O-free.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include TEST_MODEL_HEADER

#ifndef TEST_RUN
#error "TEST_RUN must be defined to the generated <model>_run symbol"
#endif

#define TOLERANCE 1e-5f

static float g_input[TEST_IN_SIZE];
static float g_output[TEST_OUT_SIZE];
static float g_expected[TEST_OUT_SIZE];

/* Reads "<inputs...>\n\n<outputs...>" (one float per line) from `path`. */
static int load_io_file(const char *path)
{
    FILE *f = fopen(path, "r");
    char line[128];
    int n_in = 0, n_out = 0;
    int in_outputs = 0;

    if (f == NULL) {
        fprintf(stderr, "cannot open '%s'\n", path);
        return 1;
    }
    while (fgets(line, sizeof(line), f) != NULL) {
        if (line[0] == '\n' || line[0] == '\r') {
            in_outputs = 1;
            continue;
        }
        if (!in_outputs) {
            if (n_in >= TEST_IN_SIZE) {
                fprintf(stderr, "too many input values in '%s'\n", path);
                fclose(f);
                return 1;
            }
            g_input[n_in++] = strtof(line, NULL);
        } else {
            if (n_out >= TEST_OUT_SIZE) {
                fprintf(stderr, "too many output values in '%s'\n", path);
                fclose(f);
                return 1;
            }
            g_expected[n_out++] = strtof(line, NULL);
        }
    }
    fclose(f);

    if (n_in != TEST_IN_SIZE || n_out != TEST_OUT_SIZE) {
        fprintf(stderr, "'%s': got %d inputs / %d outputs, expected %d / %d\n",
                path, n_in, n_out, (int)TEST_IN_SIZE, (int)TEST_OUT_SIZE);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv)
{
    float max_err = 0.0f;
    int i;

    if (argc != 2) {
        fprintf(stderr, "usage: %s <io_file>\n", argv[0]);
        return 2;
    }
    if (load_io_file(argv[1]) != 0) {
        return 1;
    }

    TEST_RUN(g_input, g_output);

    for (i = 0; i < TEST_OUT_SIZE; i++) {
        float err = fabsf(g_output[i] - g_expected[i]);
        if (err > max_err) {
            max_err = err;
        }
    }

    printf("outputs  : %d values\n", (int)TEST_OUT_SIZE);
    printf("max abs error = %.3e (tolerance %.1e)\n", (double)max_err,
           (double)TOLERANCE);
    if (max_err >= TOLERANCE) {
        for (i = 0; i < TEST_OUT_SIZE && i < 16; i++) {
            printf("  [%2d] got % .8e  want % .8e\n", i, (double)g_output[i],
                   (double)g_expected[i]);
        }
        printf("FAIL\n");
        return 1;
    }
    printf("PASS\n");
    return 0;
}
