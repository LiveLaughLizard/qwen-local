// IQ3_S {f16 d; u8 qs[64]; u8 qh[8]; u8 signs[32]; u8 scales[4]} = 110 B per 256: sub-block ib, scaled.
// grid: GRID(i) = word i of IQ3S_GRID (512 words); a kernel may define GRID before (mvr_iq*: a copy in LDS)
#define IQ_GRID IQ3S_GRID
#define IQ_GRID_N 512u
#ifndef GRID
#define GRID(i) IQ_GRID[i]
#endif
#define IQ_BLK 110u
void sub_w(uint64_t a, uint ib, out vec4 w[8]) {
    uint q[2] = uint[2](b32(a, 2u + 8u * ib), b32(a, 6u + 8u * ib));
    uint qh = b8(a, 66u + ib), sg = b32(a, 74u + 4u * ib), sc = b8(a, 106u + (ib >> 1));
    float db = half_at(a) * float(1u + 2u * ((sc >> (4u * (ib & 1u))) & 15u));
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint v = q[l >> 1] >> (16u * (l & 1u)), s = (sg >> (8u * l)) & 255u;
        uint g1 = (v & 255u) | ((qh << (8u - 2u * l)) & 256u);
        uint g2 = ((v >> 8) & 255u) | ((qh << (7u - 2u * l)) & 256u);
        w[2u * l] = db * ubytes(GRID(g1)) * sgn4(s, 0u);
        w[2u * l + 1u] = db * ubytes(GRID(g2)) * sgn4(s, 4u);
    }
}
