// Shared part of the grid-format prefill decoders (inc/w16_iq*.glsl, TODO V6): group g of a row = weights
// 16 g .. 16 g + 15 = sub-block ib = (g % 16) / 2 of super-block g / 16, its 8-groups l = 2 (g % 2), + 1.
// Values as ggml's dequantize_row_iq*: (db · grid) · ±1, so they match quant::dequantize bit for bit.
#include "iq_load.glsl"
// wq[o .. o + 7] = db · bytes of (lo, hi), negated where sign bit j of s is set
void put8(uint o, float db, uint lo, uint hi, uint s) {
    [[unroll]] for (uint j = 0u; j < 8u; j++) {
        uint by = ((j < 4u ? lo : hi) >> (8u * (j & 3u))) & 255u;
        precise float y = db * float(by);
        wq[o + j] = ((s >> j) & 1u) != 0u ? -y : y;
    }
}
