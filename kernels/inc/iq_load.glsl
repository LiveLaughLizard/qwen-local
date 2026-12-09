// Loads and sign helpers of the grid formats (TODO V6), shared by the mat-vec (inc/iq_common.glsl) and the
// prefill decoders (inc/w16_iq*.glsl). Blocks are only 2-byte aligned: every load is a u16.
#ifndef IQ_LOAD_GLSL
#define IQ_LOAD_GLSL
#include "wbuf.glsl"
#include "iq_grids.glsl"
uint b16(uint64_t a, uint off) { return uint(W16(a).v[off >> 1]); }             // off even
uint b32(uint64_t a, uint off) { return b16(a, off) | (b16(a, off + 2u) << 16); } // off even
uint b8(uint64_t a, uint off) { return (b16(a, off & ~1u) >> (8u * (off & 1u))) & 255u; }
vec4 ubytes(uint w) { return vec4(w & 255u, (w >> 8) & 255u, (w >> 16) & 255u, w >> 24); }
vec4 sbytes(uint w) {
    int v = int(w);
    return vec4(bitfieldExtract(v, 0, 8), bitfieldExtract(v, 8, 8), bitfieldExtract(v, 16, 8), bitfieldExtract(v, 24, 8));
}
// ±1 for sign bits j0 .. j0 + 3 of s (bit set = negative), kmask_iq2xs
vec4 sgn4(uint s, uint j0) { return vec4(1.0) - 2.0 * vec4(uvec4(s >> j0, s >> (j0 + 1u), s >> (j0 + 2u), s >> (j0 + 3u)) & 1u); }
// ksigns_iq2xs[i]: 7 sign bits and an eighth for an even count of negatives
uint ksigns(uint i) { return i | ((bitCount(i) & 1u) << 7); }
float half_at(uint64_t a) { return unpackHalf2x16(b16(a, 0u)).x; }
#endif
