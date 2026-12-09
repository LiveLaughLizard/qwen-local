// IQ1_M (56 B per 256), groups as in inc/w16_iq.glsl; group g uses the 3-bit scale h = g % 2 of its sub-block.
#include "w16_iq.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, ib = (g & 15u) >> 1, h = g & 1u;
    uint64_t a = ra + uint64_t(56u * sb);
    uint s0 = b16(a, 48u), s1 = b16(a, 50u), s2 = b16(a, 52u), s3 = b16(a, 54u);
    float d = unpackHalf2x16((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u)).x;
    uint sw = b16(a, 48u + 2u * (ib >> 1));
    precise float dl = d * float(2u * ((sw >> (6u * (ib & 1u) + 3u * h)) & 7u) + 1u);
    uint qs = b32(a, 4u * ib), hb = b8(a, 32u + 2u * ib + h);
    [[unroll]] for (uint k = 0u; k < 2u; k++) {
        uint l = 2u * h + k;
        uint gi = ((qs >> (8u * l)) & 255u) | ((k == 0u ? (hb << 8) : (hb << 4)) & 0x700u);
        float delta = (hb & (k == 0u ? 0x08u : 0x80u)) != 0u ? -0.125 : 0.125;
        vec4 lo = sbytes(IQ1S_GRID[2u * gi]), hi = sbytes(IQ1S_GRID[2u * gi + 1u]);
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            precise float y0 = dl * (lo[j] + delta);
            precise float y1 = dl * (hi[j] + delta);
            wq[8u * k + j] = y0;
            wq[8u * k + 4u + j] = y1;
        }
    }
}
