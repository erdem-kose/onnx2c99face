/*
 * pb_reader.c - minimal protobuf wire-format reader.
 *
 * Implements just enough of the protobuf binary encoding to walk an ONNX
 * ModelProto: varints, fixed64/fixed32, and length-delimited fields. All
 * reads are bounds-checked against the buffer end; any malformed input or
 * out-of-bounds access sets a sticky error flag on the reader so callers
 * can check once at the end of a parsing pass instead of after every call.
 */
#include "pb_reader.h"

void pb_init(pb_reader *r, const uint8_t *data, size_t len)
{
    r->ptr = data;
    r->end = data + len;
    r->error = 0;
}

int pb_at_end(const pb_reader *r)
{
    return r->error || r->ptr >= r->end;
}

uint64_t pb_read_varint(pb_reader *r)
{
    uint64_t result = 0;
    int shift = 0;
    int i;

    if (r->error) {
        return 0;
    }

    for (i = 0; i < 10; i++) {
        uint8_t byte;

        if (r->ptr >= r->end) {
            r->error = 1;
            return 0;
        }
        byte = *r->ptr++;
        result |= (uint64_t)(byte & 0x7Fu) << shift;
        if ((byte & 0x80u) == 0) {
            return result;
        }
        shift += 7;
    }

    /* More than 10 bytes: not a valid varint. */
    r->error = 1;
    return 0;
}

uint64_t pb_read_fixed64(pb_reader *r)
{
    uint64_t result;
    int i;

    if (r->error) {
        return 0;
    }
    if ((size_t)(r->end - r->ptr) < 8) {
        r->error = 1;
        return 0;
    }

    result = 0;
    for (i = 0; i < 8; i++) {
        result |= (uint64_t)r->ptr[i] << (8 * i);
    }
    r->ptr += 8;
    return result;
}

uint32_t pb_read_fixed32(pb_reader *r)
{
    uint32_t result;
    int i;

    if (r->error) {
        return 0;
    }
    if ((size_t)(r->end - r->ptr) < 4) {
        r->error = 1;
        return 0;
    }

    result = 0;
    for (i = 0; i < 4; i++) {
        result |= (uint32_t)r->ptr[i] << (8 * i);
    }
    r->ptr += 4;
    return result;
}

int pb_read_tag(pb_reader *r, uint32_t *field_number, pb_wire_type *wire_type)
{
    uint64_t key;

    if (pb_at_end(r)) {
        return 0;
    }

    key = pb_read_varint(r);
    if (r->error) {
        return 0;
    }

    switch (key & 0x7u) {
    case 0: *wire_type = PB_WIRE_VARINT; break;
    case 1: *wire_type = PB_WIRE_FIXED64; break;
    case 2: *wire_type = PB_WIRE_LEN; break;
    case 5: *wire_type = PB_WIRE_FIXED32; break;
    default:
        r->error = 1;
        return 0;
    }

    *field_number = (uint32_t)(key >> 3);
    return 1;
}

const uint8_t *pb_read_bytes(pb_reader *r, size_t *len)
{
    uint64_t n;
    const uint8_t *start;

    *len = 0;
    if (r->error) {
        return NULL;
    }

    n = pb_read_varint(r);
    if (r->error) {
        return NULL;
    }
    if (n > (uint64_t)(r->end - r->ptr)) {
        r->error = 1;
        return NULL;
    }

    start = r->ptr;
    r->ptr += n;
    *len = (size_t)n;
    return start;
}

void pb_skip(pb_reader *r, pb_wire_type wire_type)
{
    if (r->error) {
        return;
    }

    switch (wire_type) {
    case PB_WIRE_VARINT:
        (void)pb_read_varint(r);
        break;
    case PB_WIRE_FIXED64:
        (void)pb_read_fixed64(r);
        break;
    case PB_WIRE_FIXED32:
        (void)pb_read_fixed32(r);
        break;
    case PB_WIRE_LEN: {
        size_t len;
        (void)pb_read_bytes(r, &len);
        break;
    }
    default:
        r->error = 1;
        break;
    }
}
