#include "kquant.glsl"
shared float red[8];
float wg_sum(float v) {
    v = subgroupAdd(v);
    barrier();
    if (subgroupElect()) red[gl_SubgroupID] = v;
    barrier();
    float t = 0.0;
    for (uint i = 0u; i < gl_NumSubgroups; i++) t += red[i];
    return t;
}
float q5k(uint64_t row, uint i) {
    uint sb = i >> 8, j = i & 255u;
    U8Buf b = U8Buf(row + uint64_t(sb) * 176ul);
    uint w0 = uint(b.v[0]) | (uint(b.v[1]) << 8) | (uint(b.v[2]) << 16) | (uint(b.v[3]) << 24);
    vec2 dm = unpackHalf2x16(w0);
    uint sc[3];
    [[unroll]] for (uint k = 0u; k < 3u; k++) {
        uint o = 4u + 4u * k;
        sc[k] = uint(b.v[o]) | (uint(b.v[o + 1u]) << 8) | (uint(b.v[o + 2u]) << 16) | (uint(b.v[o + 3u]) << 24);
    }
    uint P = j >> 6, hf = (j >> 5) & 1u, l = j & 31u;
    uint qs = uint(b.v[48u + 32u * P + l]), qh = uint(b.v[16u + l]);
    uint q = (hf == 0u ? (qs & 15u) : (qs >> 4)) | (((qh >> (2u * P + hf)) & 1u) << 4);
    uvec2 sm = scale_min_k4(2u * P + hf, sc);
    precise float d1 = dm.x * float(sm.x);
    precise float m1 = dm.y * float(sm.y);
    precise float y = d1 * float(q) - m1;
    return y;
}
// 1: token_embd is BF16 (4096 B per row; the GSQ-RCO file, TODO V7), 0: Q5_K (1408 B per row)
layout(constant_id = 0) const uint EMB_BF16 = 0;
uint64_t emb_row(uint64_t emb, uint tok) { return emb + uint64_t(tok) * (EMB_BF16 != 0u ? 4096ul : 1408ul); }
float emb_at(uint64_t row, uint i) {
    if (EMB_BF16 == 0u) return q5k(row, i);
    U8Buf b = U8Buf(row + uint64_t(2u * i));
    return uintBitsToFloat((uint(b.v[0]) | (uint(b.v[1]) << 8)) << 16);
}
