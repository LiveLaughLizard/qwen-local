// IQ2_XXS {f16 d; u16 qs[32]} = 66 B per 256: sub-block ib (32 weights) of the super-block at `a`, scaled,
// as ggml's dequantize_row_iq2_xxs ((db · grid) · ±1). Needs inc/iq_load.glsl.
// grid: GRID(i) = word i of IQ2XXS_GRID (512 words); a kernel may define GRID before (mvr_iq*: a copy in LDS)
#define IQ_GRID IQ2XXS_GRID
#define IQ_GRID_N 512u
#ifndef GRID
#define GRID(i) IQ_GRID[i]
#endif
#define IQ_BLK 66u
void sub_w(uint64_t a, uint ib, out vec4 w[8]) {
    uint q = b32(a, 2u + 8u * ib), aux = b32(a, 6u + 8u * ib);
    float db = half_at(a) * (0.5 + float(aux >> 28)) * 0.25;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint g = (q >> (8u * l)) & 255u, s = ksigns((aux >> (7u * l)) & 127u);
        w[2u * l] = db * ubytes(GRID(2u * g)) * sgn4(s, 0u);
        w[2u * l + 1u] = db * ubytes(GRID(2u * g + 1u)) * sgn4(s, 4u);
    }
}
