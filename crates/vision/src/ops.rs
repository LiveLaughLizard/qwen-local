//! The CPU encoder's element-wise and attention ops (f32).

use super::*;

/// Per token: (cos, sin) of the 36 rotation pairs, as `ggml_mrope_cache_init` in vision mode
/// (independent sections: pairs 0..17 start at the row, 18..35 restart at the column; f32 ladder).
pub(crate) fn rope_tables(order: &[[u32; 2]]) -> Vec<[(f32, f32); 36]> {
    let s = ROPE_BASE.powf(-2.0 / 36.0);
    order
        .iter()
        .map(|&[gy, gx]| {
            let mut r = [(0f32, 0f32); 36];
            let (mut tt, mut th) = (gy as f32, gx as f32);
            for (m, e) in r.iter_mut().enumerate() {
                if m == 18 {
                    th = gx as f32;
                }
                let th_m = if m < 18 { tt } else { th };
                *e = (th_m.cos(), th_m.sin());
                tt *= s;
                th *= s;
            }
            r
        })
        .collect()
}

pub(crate) fn layer_norm(x: &[f32], (w, b): &(Vec<f32>, Vec<f32>), n: usize) -> Vec<f32> {
    let mut y = vec![0f32; x.len()];
    y.par_chunks_mut(n).zip(x.par_chunks(n)).for_each(|(y, x)| {
        let mean = x.iter().sum::<f32>() / n as f32;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
        let s = 1.0 / (var + EPS).sqrt();
        for i in 0..n {
            y[i] = (x[i] - mean) * s * w[i] + b[i];
        }
    });
    y
}

/// GELU, tanh form (`gelu_pytorch_tanh` of the HF vision config).
pub(crate) fn gelu(x: &mut [f32]) {
    const C: f32 = 0.797_884_6; // sqrt(2 / pi)
    x.par_iter_mut().for_each(|v| {
        let u = *v;
        *v = 0.5 * u * (1.0 + (C * u * (1.0 + 0.044715 * u * u)).tanh());
    });
}

pub(crate) fn add(x: &mut [f32], y: &[f32]) {
    x.par_iter_mut().zip(y).for_each(|(a, b)| *a += b);
}

/// Full attention over all patches. `qkv`: `[t][3 · 1152]` (q | k | v, head h at 72h). Returns `[t][1152]`.
pub(crate) fn attention(
    qkv: &[f32],
    t: usize,
    rope: &[[(f32, f32); 36]],
    dump_q: &mut dyn FnMut(&[f32]),
) -> Vec<f32> {
    // head-major copies of roped q, k and plain v: [h][t][72]
    let mut q = vec![0f32; HEADS * t * DH];
    let mut k = vec![0f32; HEADS * t * DH];
    let mut v = vec![0f32; HEADS * t * DH];
    let scale = 1.0 / (DH as f32).sqrt();
    q.par_chunks_mut(t * DH)
        .zip(k.par_chunks_mut(t * DH))
        .zip(v.par_chunks_mut(t * DH))
        .enumerate()
        .for_each(|(h, ((qh, kh), vh))| {
            for i in 0..t {
                let row = &qkv[i * 3 * D..];
                let rot = |src: &[f32], dst: &mut [f32], mul: f32| {
                    for m in 0..36 {
                        let (c, s) = rope[i][m];
                        let (a, b) = (src[m], src[m + 36]);
                        dst[m] = (a * c - b * s) * mul;
                        dst[m + 36] = (a * s + b * c) * mul;
                    }
                };
                rot(
                    &row[h * DH..h * DH + DH],
                    &mut qh[i * DH..(i + 1) * DH],
                    scale,
                );
                rot(
                    &row[D + h * DH..D + h * DH + DH],
                    &mut kh[i * DH..(i + 1) * DH],
                    1.0,
                );
                vh[i * DH..(i + 1) * DH].copy_from_slice(&row[2 * D + h * DH..2 * D + h * DH + DH]);
            }
        });
    {
        // token-major [t][h][72], unscaled, for the dump
        let mut qt = vec![0f32; t * D];
        for h in 0..HEADS {
            for i in 0..t {
                for d in 0..DH {
                    qt[i * D + h * DH + d] = q[(h * t + i) * DH + d] / scale;
                }
            }
        }
        dump_q(&qt);
    }
    let mut out = vec![0f32; t * D];
    let op = out.as_mut_ptr() as usize;
    const QB: usize = 16;
    let nqb = t.div_ceil(QB);
    (0..HEADS * nqb).into_par_iter().for_each(|job| {
        let (h, qb) = (job / nqb, job % nqb);
        let (qh, kh, vh) = (&q[h * t * DH..], &k[h * t * DH..], &v[h * t * DH..]);
        let out = unsafe { std::slice::from_raw_parts_mut(op as *mut f32, t * D) };
        let mut sc = vec![0f32; t];
        let mut acc = [0f32; DH];
        for i in qb * QB..(qb * QB + QB).min(t) {
            let qi = &qh[i * DH..(i + 1) * DH];
            let mut mx = f32::NEG_INFINITY;
            for j in 0..t {
                let s = gemm::dot(qi, &kh[j * DH..(j + 1) * DH]);
                sc[j] = s;
                mx = mx.max(s);
            }
            let mut sum = 0f32;
            acc.fill(0.0);
            for j in 0..t {
                let p = (sc[j] - mx).exp();
                sum += p;
                let vj = &vh[j * DH..(j + 1) * DH];
                for d in 0..DH {
                    acc[d] = p.mul_add(vj[d], acc[d]);
                }
            }
            let o = &mut out[i * D + h * DH..i * D + h * DH + DH];
            for d in 0..DH {
                o[d] = acc[d] / sum;
            }
        }
    });
    out
}
