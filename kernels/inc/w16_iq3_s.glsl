// IQ3_S (110 B per 256), groups as in inc/w16_iq.glsl.
#include "w16_iq.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, ib = (g & 15u) >> 1, h = g & 1u;
    uint64_t a = ra + uint64_t(110u * sb);
    uint q = b32(a, 2u + 8u * ib + 4u * h), qh = b8(a, 66u + ib), sg = b32(a, 74u + 4u * ib);
    uint sc = (b8(a, 106u + (ib >> 1)) >> (4u * (ib & 1u))) & 15u;
    precise float db = half_at(a) * float(1u + 2u * sc);
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint l = 2u * h + k, w = q >> (16u * k);
        uint g1 = (w & 255u) | ((qh << (8u - 2u * l)) & 256u);
        uint g2 = ((w >> 8) & 255u) | ((qh << (7u - 2u * l)) & 256u);
        put8(8u * k, db, IQ3S_GRID[g1], IQ3S_GRID[g2], (sg >> (8u * l)) & 255u);
    }
}
