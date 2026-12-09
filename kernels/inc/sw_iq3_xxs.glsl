// IQ3_XXS {f16 d; u8 qs[64]; u32 scales_and_signs[8]} = 98 B per 256: sub-block ib, scaled.
// grid: GRID(i) = word i of IQ3XXS_GRID (256 words); a kernel may define GRID before (mvr_iq*: a copy in LDS)
#define IQ_GRID IQ3XXS_GRID
#define IQ_GRID_N 256u
#ifndef GRID
#define GRID(i) IQ_GRID[i]
#endif
#define IQ_BLK 98u
void sub_w(uint64_t a, uint ib, out vec4 w[8]) {
    uint q[2] = uint[2](b32(a, 2u + 8u * ib), b32(a, 6u + 8u * ib));
    uint aux = b32(a, 66u + 4u * ib);
    float db = half_at(a) * (0.5 + float(aux >> 28)) * 0.5;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint v = q[l >> 1] >> (16u * (l & 1u)), s = ksigns((aux >> (7u * l)) & 127u);
        w[2u * l] = db * ubytes(GRID(v & 255u)) * sgn4(s, 0u);
        w[2u * l + 1u] = db * ubytes(GRID((v >> 8) & 255u)) * sgn4(s, 4u);
    }
}
