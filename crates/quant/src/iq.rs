//! IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S: the grid formats of the GSQ-RCO file's routed experts
//! (TODO V3). Ports of `dequantize_row_iq*` in llama.cpp `ggml/src/ggml-quants.c` (MIT, Copyright (c)
//! 2023-2026 The ggml authors), operation for operation and in the same float order.

use crate::iq_grids::*;
use crate::{QK_K, f16_to_f32};

/// `kmask_iq2xs[j]` = 1 << j.
#[inline]
fn neg(signs: u8, j: usize) -> f32 {
    if signs & (1 << j) != 0 { -1.0 } else { 1.0 }
}

/// `ksigns_iq2xs[i]`: the 7 sign bits plus an eighth that makes the count of negatives even.
#[inline]
pub fn ksigns(i: u32) -> u8 {
    (i | ((i.count_ones() & 1) << 7)) as u8
}

#[inline]
fn byte(g: u64, j: usize) -> u8 {
    (g >> (8 * j)) as u8
}

#[inline]
fn u16at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

#[inline]
fn u32at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// IQ2_XXS (66 B): f16 d, u16 qs[32]. Per 32: 4 grid bytes, then u32 with 4 × 7 sign bits and a 4-bit scale.
pub fn deq_iq2_xxs(b: &[u8], y: &mut [f32]) {
    for (blk, out) in b.chunks_exact(66).zip(y.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(u16at(blk, 0));
        for ib in 0..8 {
            let q = &blk[2 + 8 * ib..];
            let aux1 = u32at(q, 4);
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            for l in 0..4 {
                let g = IQ2XXS_GRID[q[l] as usize];
                let s = ksigns((aux1 >> (7 * l)) & 127);
                for j in 0..8 {
                    out[32 * ib + 8 * l + j] = db * byte(g, j) as f32 * neg(s, j);
                }
            }
        }
    }
}

/// IQ2_XS (74 B): f16 d, u16 qs[32] (9-bit grid index + 7 sign bits), u8 scales[8] (two 4-bit).
pub fn deq_iq2_xs(b: &[u8], y: &mut [f32]) {
    for (blk, out) in b.chunks_exact(74).zip(y.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(u16at(blk, 0));
        for ib in 0..8 {
            let sc = blk[66 + ib];
            let db = [
                d * (0.5 + (sc & 0xf) as f32) * 0.25,
                d * (0.5 + (sc >> 4) as f32) * 0.25,
            ];
            for l in 0..4 {
                let q = u16at(blk, 2 + 2 * (4 * ib + l)) as u32;
                let g = IQ2XS_GRID[(q & 511) as usize];
                let s = ksigns(q >> 9);
                for j in 0..8 {
                    out[32 * ib + 8 * l + j] = db[l / 2] * byte(g, j) as f32 * neg(s, j);
                }
            }
        }
    }
}

/// IQ2_S (82 B): f16 d, u8 qs[32] grid low bits, u8 signs[32], u8 qh[8] (2 high bits per 8), u8 scales[8].
pub fn deq_iq2_s(b: &[u8], y: &mut [f32]) {
    for (blk, out) in b.chunks_exact(82).zip(y.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(u16at(blk, 0));
        let (qs, signs, qh, scales) = (&blk[2..34], &blk[34..66], &blk[66..74], &blk[74..82]);
        for ib in 0..8 {
            let db = [
                d * (0.5 + (scales[ib] & 0xf) as f32) * 0.25,
                d * (0.5 + (scales[ib] >> 4) as f32) * 0.25,
            ];
            for l in 0..4 {
                let idx = qs[4 * ib + l] as u32 | (((qh[ib] as u32) << (8 - 2 * l)) & 0x300);
                let g = IQ2S_GRID[idx as usize];
                let s = signs[4 * ib + l];
                for j in 0..8 {
                    out[32 * ib + 8 * l + j] = db[l / 2] * byte(g, j) as f32 * neg(s, j);
                }
            }
        }
    }
}

/// IQ3_XXS (98 B): f16 d, u8 qs[64] grid indices, then per 32 a u32 with 4 × 7 sign bits and a 4-bit scale.
pub fn deq_iq3_xxs(b: &[u8], y: &mut [f32]) {
    for (blk, out) in b.chunks_exact(98).zip(y.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(u16at(blk, 0));
        for ib in 0..8 {
            let qs = &blk[2 + 8 * ib..];
            let aux = u32at(blk, 66 + 4 * ib);
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            for l in 0..4 {
                let s = ksigns((aux >> (7 * l)) & 127);
                let g1 = IQ3XXS_GRID[qs[2 * l] as usize] as u64;
                let g2 = IQ3XXS_GRID[qs[2 * l + 1] as usize] as u64;
                for j in 0..4 {
                    out[32 * ib + 8 * l + j] = db * byte(g1, j) as f32 * neg(s, j);
                    out[32 * ib + 8 * l + j + 4] = db * byte(g2, j) as f32 * neg(s, j + 4);
                }
            }
        }
    }
}

/// IQ3_S (110 B): f16 d, u8 qs[64], u8 qh[8], u8 signs[32], u8 scales[4] (two 4-bit per 64).
pub fn deq_iq3_s(b: &[u8], y: &mut [f32]) {
    for (blk, out) in b.chunks_exact(110).zip(y.chunks_exact_mut(QK_K)) {
        let d = f16_to_f32(u16at(blk, 0));
        let (qs, qh, signs, scales) = (&blk[2..66], &blk[66..74], &blk[74..106], &blk[106..110]);
        for ib in 0..8 {
            let sc = scales[ib / 2];
            let db = d * (1 + 2 * (if ib % 2 == 0 { sc & 0xf } else { sc >> 4 }) as i32) as f32;
            let h = qh[ib] as u32;
            for l in 0..4 {
                let q = &qs[8 * ib + 2 * l..];
                let g1 = IQ3S_GRID[(q[0] as u32 | ((h << (8 - 2 * l)) & 256)) as usize] as u64;
                let g2 = IQ3S_GRID[(q[1] as u32 | ((h << (7 - 2 * l)) & 256)) as usize] as u64;
                let s = signs[4 * ib + l];
                for j in 0..4 {
                    out[32 * ib + 8 * l + j] = db * byte(g1, j) as f32 * neg(s, j);
                    out[32 * ib + 8 * l + j + 4] = db * byte(g2, j) as f32 * neg(s, j + 4);
                }
            }
        }
    }
}

/// `IQ1S_DELTA` = `IQ1M_DELTA` in ggml-common.h.
pub const IQ1S_DELTA: f32 = 0.125;

/// IQ1_M (56 B): u8 qs[32], u8 qh[16], u8 scales[8]; the f16 super-scale is the top 4 bits of the four
/// u16 scale words.
pub fn deq_iq1_m(b: &[u8], y: &mut [f32]) {
    for (blk, out) in b.chunks_exact(56).zip(y.chunks_exact_mut(QK_K)) {
        let (qs, qh) = (&blk[0..32], &blk[32..48]);
        let sc: [u16; 4] = std::array::from_fn(|i| u16at(blk, 48 + 2 * i));
        let d = f16_to_f32(
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000),
        );
        for ib in 0..8 {
            let s = sc[ib / 2] as u32;
            let dl1 = d * (2 * ((s >> (6 * (ib % 2))) & 7) + 1) as f32;
            let dl2 = d * (2 * ((s >> (6 * (ib % 2) + 3)) & 7) + 1) as f32;
            let (q, h) = (&qs[4 * ib..], [qh[2 * ib] as u32, qh[2 * ib + 1] as u32]);
            let idx = [
                q[0] as u32 | ((h[0] << 8) & 0x700),
                q[1] as u32 | ((h[0] << 4) & 0x700),
                q[2] as u32 | ((h[1] << 8) & 0x700),
                q[3] as u32 | ((h[1] << 4) & 0x700),
            ];
            let delta = [
                if h[0] & 0x08 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if h[0] & 0x80 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if h[1] & 0x08 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if h[1] & 0x80 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
            ];
            for l in 0..4 {
                let g = IQ1S_GRID[idx[l] as usize];
                let dl = if l < 2 { dl1 } else { dl2 };
                for j in 0..8 {
                    out[32 * ib + 8 * l + j] = dl * (byte(g, j) as i8 as f32 + delta[l]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ksigns_table() {
        // first and last rows of ksigns_iq2xs in ggml-common.h
        let head = [
            0u8, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
        ];
        let tail = [
            240u8, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
        ];
        for i in 0..16 {
            assert_eq!(ksigns(i as u32), head[i]);
            assert_eq!(ksigns(112 + i as u32), tail[i]);
        }
    }

    #[test]
    fn iq1m_scale_and_grid() {
        // a block whose four scale words carry the f16 1.0 (0x3c00) in their top nibbles, scale fields 0
        let mut b = [0u8; 56];
        let words = [0x0000u16, 0x0000, 0xc000, 0x3000];
        for (i, w) in words.iter().enumerate() {
            b[48 + 2 * i..50 + 2 * i].copy_from_slice(&w.to_le_bytes());
        }
        let mut y = [0f32; 256];
        deq_iq1_m(&b, &mut y);
        // grid 0 is all -1, delta +0.125, dl = 1 · (2 · 0 + 1)
        assert!(y.iter().all(|&v| v == -0.875), "{:?}", &y[..8]);
    }
}
