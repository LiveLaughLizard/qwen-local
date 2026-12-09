// IQ2_S (82 B per 256), groups as in inc/w16_iq.glsl; group g uses the scale nibble h = g % 2.
#include "w16_iq.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, ib = (g & 15u) >> 1, h = g & 1u;
    uint64_t a = ra + uint64_t(82u * sb);
    uint qs = b32(a, 2u + 4u * ib), sg = b32(a, 34u + 4u * ib), qh = b8(a, 66u + ib);
    uint sc = (b8(a, 74u + ib) >> (4u * h)) & 15u;
    precise float db = half_at(a) * (0.5 + float(sc)) * 0.25;
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint l = 2u * h + k;
        uint gi = ((qs >> (8u * l)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u);
        put8(8u * k, db, IQ2S_GRID[2u * gi], IQ2S_GRID[2u * gi + 1u], (sg >> (8u * l)) & 255u);
    }
}
