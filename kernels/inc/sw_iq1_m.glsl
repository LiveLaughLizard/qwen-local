// IQ1_M {u8 qs[32]; u8 qh[16]; u8 scales[8]} = 56 B per 256: sub-block ib, scaled (dl · (grid + delta)).
// grid: GRID(i) = word i of IQ1S_GRID (4096 words); a kernel may define GRID before (mvr_iq*: a copy in LDS)
#define IQ_GRID IQ1S_GRID
#define IQ_GRID_N 4096u
#ifndef GRID
#define GRID(i) IQ_GRID[i]
#endif
#define IQ_BLK 56u
void sub_w(uint64_t a, uint ib, out vec4 w[8]) {
    uint s0 = b16(a, 48u), s1 = b16(a, 50u), s2 = b16(a, 52u), s3 = b16(a, 54u);
    float d = unpackHalf2x16((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u)).x;
    uint sw = b16(a, 48u + 2u * (ib >> 1)), sh = 6u * (ib & 1u);
    float dl[2] = float[2](d * float(2u * ((sw >> sh) & 7u) + 1u), d * float(2u * ((sw >> (sh + 3u)) & 7u) + 1u));
    uint qs = b32(a, 4u * ib), qh = b16(a, 32u + 2u * ib);
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint h = (qh >> (8u * (l >> 1))) & 255u;
        uint g = ((qs >> (8u * l)) & 255u) | (((l & 1u) == 0u ? (h << 8) : (h << 4)) & 0x700u);
        float delta = (h & ((l & 1u) == 0u ? 0x08u : 0x80u)) != 0u ? -0.125 : 0.125;
        w[2u * l] = dl[l >> 1] * (sbytes(GRID(2u * g)) + delta);
        w[2u * l + 1u] = dl[l >> 1] * (sbytes(GRID(2u * g + 1u)) + delta);
    }
}
