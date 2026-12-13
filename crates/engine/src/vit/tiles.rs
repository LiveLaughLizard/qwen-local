//! Weights as f16 GEMM tiles.

use super::*;

pub(super) fn f16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    let sign = ((u >> 16) & 0x8000) as u16;
    let a = f32::from_bits(u & 0x7fff_ffff);
    if a.is_nan() {
        return sign | 0x7e00;
    }
    if a >= 65520.0 {
        return sign | 0x7c00;
    }
    if a < 6.103_515_6e-5 {
        // subnormal: multiples of 2^-24, ties to even
        let q = (a * 16_777_216.0).round_ties_even() as u16;
        return sign | q;
    }
    let e = ((u >> 23) & 0xff) as i32 - 127 + 15;
    let m = u & 0x7f_ffff;
    let mut h = ((e as u32) << 10) | (m >> 13);
    let rest = m & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

/// `[row tile of 64][K / 16][row][16]` f16 of a row-major matrix given by `at(row, col)`.
pub(super) fn tiles(rows: u32, k: u32, at: impl Fn(usize, usize) -> f32 + Sync, out: &mut [u8]) {
    use rayon::prelude::*;
    let (kg, rp) = (k as usize / 16, pad(rows) as usize);
    assert_eq!(out.len(), rp * k as usize * 2);
    out.par_chunks_mut(64 * k as usize * 2)
        .enumerate()
        .for_each(|(rt, blk)| {
            for g in 0..kg {
                for r in 0..64 {
                    let row = rt * 64 + r;
                    for j in 0..16 {
                        let v = if row < rows as usize {
                            at(row, g * 16 + j)
                        } else {
                            0.0
                        };
                        let o = ((g * 64 + r) * 16 + j) * 2;
                        blk[o..o + 2].copy_from_slice(&f16_bits(v).to_le_bytes());
                    }
                }
            }
        });
}
