/* pb_reader.c - minimal protobuf wire-format reader. TODO: implement. */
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

int pb_read_tag(pb_reader *r, uint32_t *field_number, pb_wire_type *wire_type)
{
    /* TODO: read varint key, split into field number and wire type */
    (void)r; (void)field_number; (void)wire_type;
    return 0;
}

uint64_t pb_read_varint(pb_reader *r)
{
    /* TODO: base-128 varint, max 10 bytes, set r->error on overrun */
    (void)r;
    return 0;
}

uint64_t pb_read_fixed64(pb_reader *r)
{
    /* TODO: 8 bytes little-endian */
    (void)r;
    return 0;
}

uint32_t pb_read_fixed32(pb_reader *r)
{
    /* TODO: 4 bytes little-endian */
    (void)r;
    return 0;
}

const uint8_t *pb_read_bytes(pb_reader *r, size_t *len)
{
    /* TODO: length-prefixed slice, bounds-checked */
    (void)r;
    *len = 0;
    return 0;
}

void pb_skip(pb_reader *r, pb_wire_type wire_type)
{
    /* TODO: skip field payload according to wire type */
    (void)r; (void)wire_type;
}
