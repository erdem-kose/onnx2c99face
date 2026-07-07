/*
 * onnx_parser.h - parse an ONNX file (ModelProto wire format) into onnx_model.
 */
#ifndef ONNX2C99_ONNX_PARSER_H
#define ONNX2C99_ONNX_PARSER_H

#include <stddef.h>
#include "onnx_model.h"

/*
 * Parses the ONNX ModelProto in `data`/`len` into `*model`.
 *
 * Returns 0 on success, nonzero on failure; on failure a human-readable
 * message is written to `errbuf` (always NUL-terminated).
 *
 * Decoding uses the protoc-generated onnx.pb-c.c (protobuf-c); this layer
 * validates and converts into onnx_model:
 *  - fp32 only; raw_data and float_data payloads both supported, payloads
 *    are copied out of the unpacked protobuf.
 *  - Graph "input" entries that name an initializer are weights, not
 *    runtime inputs - they land in model->initializers only.
 *  - Allocation is allowed here; only the *generated* code is
 *    allocation-free.
 */
int onnx_parse(const uint8_t *data, size_t len, onnx_model *model,
               char *errbuf, size_t errbuf_size);

#endif /* ONNX2C99_ONNX_PARSER_H */
