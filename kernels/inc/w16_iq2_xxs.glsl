// IQ2_XXS (66 B per 256), groups as in inc/w16_iq.glsl.
#include "w16_iq.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, ib = (g & 15u) >> 1, h = g & 1u;
    uint64_t a = ra + uint64_t(66u * sb);
    uint q = b32(a, 2u + 8u * ib), aux = b32(a, 6u + 8u * ib);
    precise float db = half_at(a) * (0.5 + float(aux >> 28)) * 0.25;
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint l = 2u * h + k, gi = (q >> (8u * l)) & 255u;
        put8(8u * k, db, IQ2XXS_GRID[2u * gi], IQ2XXS_GRID[2u * gi + 1u], ksigns((aux >> (7u * l)) & 127u));
    }
}
