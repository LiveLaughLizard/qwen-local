// IQ3_XXS (98 B per 256), groups as in inc/w16_iq.glsl.
#include "w16_iq.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, ib = (g & 15u) >> 1, h = g & 1u;
    uint64_t a = ra + uint64_t(98u * sb);
    uint q = b32(a, 2u + 8u * ib + 4u * h), aux = b32(a, 66u + 4u * ib);
    precise float db = half_at(a) * (0.5 + float(aux >> 28)) * 0.5;
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint l = 2u * h + k, w = q >> (16u * k);
        put8(8u * k, db, IQ3XXS_GRID[w & 255u], IQ3XXS_GRID[(w >> 8) & 255u], ksigns((aux >> (7u * l)) & 127u));
    }
}
