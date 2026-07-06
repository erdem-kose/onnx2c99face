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
 * Notes for the implementation:
 *  - ModelProto: field 7 = graph (GraphProto), field 8 = opset_import.
 *  - GraphProto: 1 = node, 5 = initializer, 11 = input, 12 = output.
 *  - TensorProto fp32 payloads may be in raw_data (field 9) or float_data
 *    (field 4, packed) - support both.
 *  - Tensor payloads must be copied out (allocation allowed in the
 *    converter; only *generated* code is allocation-free).
 *  - Graph "input" entries that name an initializer are weights, not
 *    runtime inputs - filter them into model->initializers only.
 */
int onnx_parse(const uint8_t *data, size_t len, onnx_model *model,
               char *errbuf, size_t errbuf_size);

#endif /* ONNX2C99_ONNX_PARSER_H */
