// IQ3_XXS unit decoder for the mat-vec skeleton: unit u = sub-block u % 8 of super-block u / 8 (32 weights),
// decoded by inc/sw_iq3_xxs.glsl. Needs x4(i) from the including skeleton.
#include "wbuf.glsl"
uint xsel;
vec4 x4(uint i) { return x4c(xsel, i); }
#include "iq_load.glsl"
#include "sw_iq3_xxs.glsl"
float unit_dot(uint64_t ra, uint u) {
    uint sb = u >> 3, ib = u & 7u, e0 = 64u * sb + 8u * ib;
    vec4 w[8];
    sub_w(ra + uint64_t(IQ_BLK * sb), ib, w);
    float s = 0.0;
    [[unroll]] for (uint g = 0u; g < 8u; g++) s += dot(w[g], x4(e0 + g));
    return s;
}
#include "unit_percol.glsl"
