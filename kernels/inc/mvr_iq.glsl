// Rows-walking mat-vec for the grid formats (TODO V11; the form of mvr_iq4_xs.comp / mvr_q4_k.comp): y = W x
// for one routed expert, activations in registers. A lane owns one 32-weight sub-block of K, holds its 32
// activations in registers and walks down the rows; the sub-block decoder `sub_w` (inc/sw_iq*.glsl,
// included before this file with IQ_BLK) gives its 32 scaled weights, reading its grid from constant memory (or, with
// MVR_LUT_SHARED, from `lut`, a copy in workgroup-shared memory that main fills first). SBR = K / 32 lanes per row:
//   K = 2048: 64 lanes (two waves) per row, 4 row streams; the two wave sums meet in shared memory.
//   K = 512: 16 lanes (half a wave) per row, 16 row streams; half a wave reduces and writes y.
// Workgroup (g, slot): rows [g · RPG, (g + 1) · RPG) of the slot's matrix. Arguments and slot / column
// conventions of inc/matvec.glsl. Window columns (NCOL > 1): the first slot that holds an expert serves
// every column that picked it (inc/expert_slots.glsl), one pass per column.
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_ballot : require
#define ITER_MAX 32u
layout(constant_id = 0) const uint NCOL = 1u;
// sub-blocks per row (K / 32): 64 or 16
layout(constant_id = 1) const uint SBR = 64u;
layout(local_size_x = 256) in;
layout(push_constant, scalar) uniform P {
    uint64_t w;        // address of row 0
    uint64_t x;        // f32[K], 16-byte aligned
    uint64_t y;        // f32[rows]
    uint row_bytes;
    uint units;        // unused
    uint rows;
    uint x_div;        // slots per input step: slot b reads x + (b / x_div) · x_stride (0 means 1)
    uint64_t ids;      // u32[slots] expert ids, or 0
    uint64_t w_stride; // bytes between matrices
    uint x_stride;     // floats between slot inputs (0 = shared input)
    uint y_stride;     // floats between slot outputs
    uint x_col;        // floats between column inputs
    uint y_col;        // floats between column outputs
} p;
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer XV4 { vec4 v[]; };
shared float pw[SBR == 64u ? ITER_MAX * 8u : 1u];
#include "expert_slots.glsl"
void walk(uint e, uint s) {
    const uint NS = 256u / SBR;                       // row streams
    uint t = gl_LocalInvocationIndex, sbk = t % SBR, stream = t / SBR, wave = t >> 5;
    vec4 xr[8];
    uint64_t xa = p.x + uint64_t(4u * (s / max(p.x_div, 1u)) * p.x_stride);
    [[unroll]] for (uint g = 0u; g < 8u; g++) xr[g] = XV4(xa).v[8u * sbk + g];
    uint rpg = (p.rows + gl_NumWorkGroups.x - 1u) / gl_NumWorkGroups.x;
    uint r0 = gl_WorkGroupID.x * rpg, rend = min(p.rows, r0 + rpg);
    uint iters = (rpg + NS - 1u) / NS;                // uniform
    uint sb = sbk >> 3, ib = sbk & 7u;
    uint64_t wa = p.w + uint64_t(e) * p.w_stride + uint64_t(IQ_BLK * sb);
    for (uint i = 0u; i < iters; i++) {
        uint row = r0 + stream + NS * i;
        precise float a = 0.0;
        if (row < rend) {                             // uniform per SBR-lane group
            vec4 w[8];
            sub_w(wa + uint64_t(row) * uint64_t(p.row_bytes), ib, w);
            [[unroll]] for (uint g = 0u; g < 8u; g++) a += dot(w[g], xr[g]);
        }
        if (SBR == 64u) {
            for (uint o = 16u; o > 0u; o >>= 1u) a += subgroupShuffleXor(a, o);
            if ((t & 31u) == 0u) pw[i * 8u + wave] = a;
        } else {
            for (uint o = SBR / 2u; o > 0u; o >>= 1u) a += subgroupShuffleXor(a, o);
            if (sbk == 0u && row < rend) F32Buf(p.y).v[s * p.y_stride + row] = a;
        }
    }
    if (SBR == 64u) {
        barrier();
        // one lane per row joins its two wave sums (row r0 + t: iteration t / 4, stream t % 4)
        uint row = r0 + t;
        if (row < rend) {
            uint off = (t / 4u) * 8u + 2u * (t & 3u);
            F32Buf(p.y).v[s * p.y_stride + row] = pw[off] + pw[off + 1u];
        }
    }
}
void main() {
    // the grid into shared memory (the including kernel declares `lut` and maps GRID to it)
#ifdef MVR_LUT_SHARED
    for (uint i = gl_LocalInvocationIndex; i < IQ_GRID_N; i += 256u) lut[i] = IQ_GRID[i];
    barrier();
#endif
    uint b = gl_WorkGroupID.y;
    uint e = p.ids != 0ul ? U32Buf(p.ids).v[b] : b;
    uint slots[4];
    uint hits = collect_slots(b, e, slots);
    for (uint h = 0u; h < hits; h++) {
        if (h > 0u) barrier();                        // the previous pass's join has read `pw`
        walk(e, slots[h]);
    }
}
