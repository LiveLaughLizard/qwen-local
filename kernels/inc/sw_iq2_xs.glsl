// IQ2_XS {f16 d; u16 qs[32]; u8 scales[8]} = 74 B per 256: sub-block ib, scaled (dequantize_row_iq2_xs).
// grid: GRID(i) = word i of IQ2XS_GRID (1024 words); a kernel may define GRID before (mvr_iq*: a copy in LDS)
#define IQ_GRID IQ2XS_GRID
#define IQ_GRID_N 1024u
#ifndef GRID
#define GRID(i) IQ_GRID[i]
#endif
#define IQ_BLK 74u
void sub_w(uint64_t a, uint ib, out vec4 w[8]) {
    float d = half_at(a);
    uint sc = b8(a, 66u + ib);
    float db[2] = float[2](d * (0.5 + float(sc & 15u)) * 0.25, d * (0.5 + float(sc >> 4)) * 0.25);
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint q = b16(a, 2u + 2u * (4u * ib + l)), g = q & 511u, s = ksigns(q >> 9);
        w[2u * l] = db[l >> 1] * ubytes(GRID(2u * g)) * sgn4(s, 0u);
        w[2u * l + 1u] = db[l >> 1] * ubytes(GRID(2u * g + 1u)) * sgn4(s, 4u);
    }
}
