/*
 * pb_reader.h - minimal protobuf wire-format reader (read-only, no libprotobuf)
 *
 * Just enough of the protobuf encoding to walk an ONNX ModelProto:
 * varints, 64-bit and 32-bit fixed fields, and length-delimited fields
 * (strings, bytes, sub-messages, packed repeated scalars).
 */
#ifndef ONNX2C99_PB_READER_H
#define ONNX2C99_PB_READER_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    PB_WIRE_VARINT = 0,
    PB_WIRE_FIXED64 = 1,
    PB_WIRE_LEN = 2,
    PB_WIRE_FIXED32 = 5
} pb_wire_type;

/* Cursor over an in-memory buffer; all reads bounds-checked. */
typedef struct {
    const uint8_t *ptr;
    const uint8_t *end;
    int error; /* sticky: set on malformed input or out-of-bounds read */
} pb_reader;

void pb_init(pb_reader *r, const uint8_t *data, size_t len);
int  pb_at_end(const pb_reader *r);

/* Reads the next field tag. Returns nonzero on success and fills
 * field_number / wire_type; returns 0 at end of buffer or on error. */
int pb_read_tag(pb_reader *r, uint32_t *field_number, pb_wire_type *wire_type);

uint64_t pb_read_varint(pb_reader *r);
uint64_t pb_read_fixed64(pb_reader *r);
uint32_t pb_read_fixed32(pb_reader *r);

/* For PB_WIRE_LEN fields: returns a pointer into the parent buffer and its
 * length; use pb_init on the result to descend into a sub-message. */
const uint8_t *pb_read_bytes(pb_reader *r, size_t *len);

/* Skips a field of the given wire type. */
void pb_skip(pb_reader *r, pb_wire_type wire_type);

#endif /* ONNX2C99_PB_READER_H */
