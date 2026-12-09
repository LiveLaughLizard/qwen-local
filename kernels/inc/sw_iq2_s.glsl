// IQ2_S {f16 d; u8 qs[32]; u8 signs[32]; u8 qh[8]; u8 scales[8]} = 82 B per 256: sub-block ib, scaled.
// grid: GRID(i) = word i of IQ2S_GRID (2048 words); a kernel may define GRID before (mvr_iq*: a copy in LDS)
#define IQ_GRID IQ2S_GRID
#define IQ_GRID_N 2048u
#ifndef GRID
#define GRID(i) IQ_GRID[i]
#endif
#define IQ_BLK 82u
void sub_w(uint64_t a, uint ib, out vec4 w[8]) {
    float d = half_at(a);
    uint qs = b32(a, 2u + 4u * ib), sg = b32(a, 34u + 4u * ib), qh = b8(a, 66u + ib), sc = b8(a, 74u + ib);
    float db[2] = float[2](d * (0.5 + float(sc & 15u)) * 0.25, d * (0.5 + float(sc >> 4)) * 0.25);
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint g = ((qs >> (8u * l)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u), s = (sg >> (8u * l)) & 255u;
        w[2u * l] = db[l >> 1] * ubytes(GRID(2u * g)) * sgn4(s, 0u);
        w[2u * l + 1u] = db[l >> 1] * ubytes(GRID(2u * g + 1u)) * sgn4(s, 4u);
    }
}
