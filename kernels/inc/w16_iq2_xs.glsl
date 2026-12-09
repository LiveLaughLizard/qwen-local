// IQ2_XS (74 B per 256), groups as in inc/w16_iq.glsl; group g uses the scale nibble h = g % 2.
#include "w16_iq.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, ib = (g & 15u) >> 1, h = g & 1u;
    uint64_t a = ra + uint64_t(74u * sb);
    uint sc = (b8(a, 66u + ib) >> (4u * h)) & 15u;
    precise float db = half_at(a) * (0.5 + float(sc)) * 0.25;
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint q = b16(a, 2u + 2u * (4u * ib + 2u * h + k)), gi = q & 511u;
        put8(8u * k, db, IQ2XS_GRID[2u * gi], IQ2XS_GRID[2u * gi + 1u], ksigns(q >> 9));
    }
}
