//! CPU matmul for the encoder: `y[t][o] = Σ_i x[t][i] · W[o][i] + b[o]` with BF16 weights.
//!
//! Activations are rounded to BF16 first, as ggml does for a BF16 `mul_mat` (`vec_dot_type` = BF16); the
//! products are then summed in f32. Work is split over (output tile × token tile); each task widens its
//! weight tile to f32 once and runs a 4-token × 2-output AVX2/FMA micro-kernel over it.

use rayon::prelude::*;

pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Round-to-nearest-even to BF16, as `ggml_compute_fp32_to_bf16` (NaN kept quiet).
pub fn round_bf16(x: f32) -> f32 {
    let u = x.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return f32::from_bits((u | 0x0040_0000) & 0xffff_0000);
    }
    f32::from_bits((u.wrapping_add(0x7fff + ((u >> 16) & 1))) & 0xffff_0000)
}

const O_TILE: usize = 32;
const T_TILE: usize = 128;

/// `x`: `[t][n_in]`, `w`: BF16 `[n_out][n_in]`, `b`: `[n_out]`. Returns `[t][n_out]`.
pub fn matmul(
    x: &[f32],
    t: usize,
    n_in: usize,
    w: &[u16],
    b: Option<&[f32]>,
    n_out: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), t * n_in);
    assert_eq!(w.len(), n_out * n_in);
    let xr: Vec<f32> = x.par_iter().map(|&v| round_bf16(v)).collect();
    let mut y = vec![0f32; t * n_out];
    let n_ot = n_out.div_ceil(O_TILE);
    let n_tt = t.div_ceil(T_TILE);
    // each task owns a token tile × output tile block; write through a raw pointer (disjoint blocks)
    let yp = y.as_mut_ptr() as usize;
    (0..n_ot * n_tt).into_par_iter().for_each(|job| {
        let (ot, tt) = (job % n_ot, job / n_ot);
        let o0 = ot * O_TILE;
        let no = O_TILE.min(n_out - o0);
        let t0 = tt * T_TILE;
        let nt = T_TILE.min(t - t0);
        let mut wf = vec![0f32; no * n_in];
        for (d, &s) in wf.iter_mut().zip(&w[o0 * n_in..(o0 + no) * n_in]) {
            *d = bf16_to_f32(s);
        }
        let ys = unsafe { std::slice::from_raw_parts_mut(yp as *mut f32, t * n_out) };
        block(
            &xr[t0 * n_in..(t0 + nt) * n_in],
            nt,
            n_in,
            &wf,
            no,
            |tk, o, v| {
                ys[(t0 + tk) * n_out + o0 + o] = v + b.map_or(0.0, |b| b[o0 + o]);
            },
        );
    });
    y
}

fn block(
    x: &[f32],
    nt: usize,
    n: usize,
    w: &[f32],
    no: usize,
    mut put: impl FnMut(usize, usize, f32),
) {
    #[cfg(target_arch = "x86_64")]
    {
        if n.is_multiple_of(8)
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            let mut tk = 0;
            while tk + 4 <= nt {
                let mut o = 0;
                while o + 2 <= no {
                    let r = unsafe { k4x2(x, tk, n, w, o) };
                    for a in 0..4 {
                        for c in 0..2 {
                            put(tk + a, o + c, r[a][c]);
                        }
                    }
                    o += 2;
                }
                if o < no {
                    for a in 0..4 {
                        put(
                            tk + a,
                            o,
                            dot(&x[(tk + a) * n..(tk + a + 1) * n], &w[o * n..(o + 1) * n]),
                        );
                    }
                }
                tk += 4;
            }
            for a in tk..nt {
                for o in 0..no {
                    put(a, o, dot(&x[a * n..(a + 1) * n], &w[o * n..(o + 1) * n]));
                }
            }
            return;
        }
    }
    for a in 0..nt {
        for o in 0..no {
            put(a, o, dot(&x[a * n..(a + 1) * n], &w[o * n..(o + 1) * n]));
        }
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    let (ac, bc) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ac
        .remainder()
        .iter()
        .zip(bc.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in ac.zip(bc) {
        for i in 0..8 {
            s[i] = x[i].mul_add(y[i], s[i]);
        }
    }
    s.iter().sum::<f32>() + tail
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn k4x2(x: &[f32], tk: usize, n: usize, w: &[f32], o: usize) -> [[f32; 2]; 4] {
    unsafe {
        use std::arch::x86_64::*;
        let xp = x.as_ptr().add(tk * n);
        let wp = w.as_ptr().add(o * n);
        let mut acc = [[_mm256_setzero_ps(); 2]; 4];
        let mut i = 0;
        while i < n {
            let w0 = _mm256_loadu_ps(wp.add(i));
            let w1 = _mm256_loadu_ps(wp.add(n + i));
            for a in 0..4 {
                let xv = _mm256_loadu_ps(xp.add(a * n + i));
                acc[a][0] = _mm256_fmadd_ps(xv, w0, acc[a][0]);
                acc[a][1] = _mm256_fmadd_ps(xv, w1, acc[a][1]);
            }
            i += 8;
        }
        let hsum = |v: __m256| -> f32 {
            let lo = _mm256_castps256_ps128(v);
            let hi = _mm256_extractf128_ps(v, 1);
            let s = _mm_add_ps(lo, hi);
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            _mm_cvtss_f32(s)
        };
        let mut r = [[0f32; 2]; 4];
        for a in 0..4 {
            for c in 0..2 {
                r[a][c] = hsum(acc[a][c]);
            }
        }
        r
    }
}
