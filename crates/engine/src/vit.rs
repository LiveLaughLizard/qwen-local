//! The vision encoder on the GPU (TODO VIS): the CPU encoder's graph (`vision` crate) with its matrices
//! on the prefill GEMM ([`crate::gemm`], f16 operands, f32 sums) and four small kernels: `vit_ln`
//! (LayerNorm), `vit_post` (bias, GELU, residual), `vit_qkv` (bias + 2-D RoPE, head-major q / k / v) and
//! `vit_attn` (full attention, online softmax, f32).
//!
//! Memory: the weights sit in host memory as f16 GEMM tiles (0.9 GB, uploaded once); each layer's four
//! matrices are copied into a staging region on the card before its products. Activations and staging
//! live in a scratch the caller lends (the decoder's prefill scratch, idle between requests): an image
//! needs about 35 KB per patch plus 62 MB ([`VitGpu::scratch_bytes`]).

use crate::gemm::{Correction, Gemm, pad, w_bytes, x_bytes};
use gpu::{Args, Buffer, Gpu, Heap, Kernel, Recorder, Result, kernels};
use vision::{D, Encoder, FF, HEADS, Linear, MERGED, OUT, Patches};

const KK: u32 = 768; // 3 · 16 · 16
const DH: u32 = 72;
/// Tokens per product chunk (a multiple of the GEMM tile).
const CH: u32 = 2048;
const FFP: u32 = (FF as u32).next_multiple_of(64);

mod encode;
mod tiles;
use tiles::tiles;

macro_rules! args {
    ($name:ident { $($f:ident : $t:ty),* $(,)? }) => {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct $name { $($f: $t),* }
        unsafe impl Args for $name {}
    };
}
args!(LnArgs {
    x: u64,
    w: u64,
    b: u64,
    y: u64,
    n: u32,
    xs: u32,
    ys: u32,
    eps: f32,
    bf16: u32,
    pad: u32
});
args!(PostArgs {
    c: u64,
    bias: u64,
    y: u64,
    n: u32,
    cs: u32,
    ys: u32,
    bs: u32,
    mode: u32,
    bf16: u32
});
args!(QkvArgs {
    c: u64,
    bias: u64,
    pos: u64,
    q: u64,
    k: u64,
    v: u64,
    cs: u32,
    t0: u32,
    nt: u32,
    scale: f32
});
args!(AttnArgs {
    q: u64,
    k: u64,
    v: u64,
    o: u64,
    nt: u32,
    os: u32,
    bf16: u32,
    pad: u32
});

/// A matrix in the host buffer: f16 tiles at `off`, `rows × k`.
#[derive(Clone, Copy)]
struct Mat {
    off: u64,
    rows: u32,
    k: u32,
}

impl Mat {
    fn bytes(&self) -> u64 {
        w_bytes(self.rows, self.k)
    }
}

/// Offsets of f32 parameters inside the parameter block.
struct LayerP {
    ln1: (u64, u64),
    ln2: (u64, u64),
    bqkv: u64,
    bout: u64,
    bup: u64,
    bdown: u64,
    m: [Mat; 4],
}

pub struct VitGpu {
    gemm: Gemm,
    ln: Kernel,
    post: Kernel,
    qkv: Kernel,
    attn: Kernel,
    /// Host memory: weight tiles, then the f32 parameters (`params .. params + params_len`).
    host: Buffer,
    params: u64,
    params_len: u64,
    patch: Mat,
    layers: Vec<LayerP>,
    post_ln: (u64, u64),
    mm: [(Mat, u64); 2],
    /// Largest set of matrices on the card at once.
    stage_bytes: u64,
    /// Activations in two f16 parts (about 22 bits; one more product each; `VIT_SPLIT=1`, off by default: it did not move the
    /// comparison with llama.cpp, TODO VIS).
    pub split: bool,
    /// Round every GEMM input to BF16 first, as ggml does for BF16 weights (`VIT_BF16`).
    pub bf16: bool,
}

impl VitGpu {
    /// Uploads the weights of `enc` (0.9 GB of host memory).
    pub fn new(gpu: &Gpu, enc: &Encoder) -> Result<VitGpu> {
        let t = std::time::Instant::now();
        // layout: matrices first (256-aligned), then parameters
        let mut off = 0u64;
        let mut mat = |rows: usize, k: usize| {
            let m = Mat {
                off,
                rows: rows as u32,
                k: k as u32,
            };
            off += m.bytes().next_multiple_of(256);
            m
        };
        let patch = mat(D, KK as usize);
        let lm: Vec<[Mat; 4]> = enc
            .blocks
            .iter()
            .map(|_| [mat(3 * D, D), mat(D, D), mat(FF, D), mat(D, FF)])
            .collect();
        let mm = [mat(MERGED, MERGED), mat(OUT, MERGED)];
        let params = off;
        let mut pv: Vec<f32> = Vec::new();
        let mut put = |v: &[f32]| {
            let o = (pv.len() * 4) as u64;
            pv.extend_from_slice(v);
            pv.resize(pv.len().next_multiple_of(64), 0.0);
            o
        };
        let layers: Vec<LayerP> = enc
            .blocks
            .iter()
            .zip(&lm)
            .map(|(b, m)| LayerP {
                ln1: (put(&b.ln1.0), put(&b.ln1.1)),
                ln2: (put(&b.ln2.0), put(&b.ln2.1)),
                bqkv: put(&b.qkv.b),
                bout: put(&b.out.b),
                bup: put(&b.up.b),
                bdown: put(&b.down.b),
                m: *m,
            })
            .collect();
        let post_ln = (put(&enc.post_ln.0), put(&enc.post_ln.1));
        let mmb = [put(&enc.mm0.b), put(&enc.mm2.b)];
        let params_len = (pv.len() * 4) as u64;
        let mut host = gpu.buffer(Heap::Host, params + params_len)?;
        {
            // SAFETY: a fresh buffer nobody else uses
            let b = unsafe { host.bytes_mut() };
            let lin = |l: &Linear, m: &Mat, b: &mut [u8]| {
                let w = &l.w;
                let k = l.n_in;
                tiles(
                    m.rows,
                    m.k,
                    |r, c| vision::gemm::bf16_to_f32(w[r * k + c]),
                    &mut b[m.off as usize..(m.off + m.bytes()) as usize],
                );
            };
            let pw = &enc.patch_w;
            tiles(
                patch.rows,
                patch.k,
                |r, c| pw[r * KK as usize + c],
                &mut b[patch.off as usize..(patch.off + patch.bytes()) as usize],
            );
            for (blk, m) in enc.blocks.iter().zip(&lm) {
                lin(&blk.qkv, &m[0], b);
                lin(&blk.out, &m[1], b);
                lin(&blk.up, &m[2], b);
                lin(&blk.down, &m[3], b);
            }
            lin(&enc.mm0, &mm[0], b);
            lin(&enc.mm2, &mm[1], b);
            // SAFETY: plain f32 → bytes
            let pb = unsafe { std::slice::from_raw_parts(pv.as_ptr() as *const u8, pv.len() * 4) };
            b[params as usize..(params + params_len) as usize].copy_from_slice(pb);
        }
        let layer_bytes: u64 = lm[0].iter().map(|m| m.bytes().next_multiple_of(256)).sum();
        let split = std::env::var("VIT_SPLIT").is_ok_and(|v| v == "1");
        let stage_bytes = layer_bytes
            .max(patch.bytes())
            .max(mm[0].bytes().next_multiple_of(256) + mm[1].bytes());
        eprintln!(
            "vision: {:.0} MB of GPU weights prepared in {:.1} s",
            (params + params_len) as f64 / 1e6,
            t.elapsed().as_secs_f64()
        );
        Ok(VitGpu {
            gemm: {
                let g = Gemm::new(gpu, split)?;
                g.correction.set(Correction::Activation);
                g
            },
            ln: gpu.kernel("vit_ln", kernels::VIT_LN, 32, &[])?,
            post: gpu.kernel("vit_post", kernels::VIT_POST, 32, &[])?,
            qkv: gpu.kernel("vit_qkv", kernels::VIT_QKV, 32, &[])?,
            attn: gpu.kernel("vit_attn", kernels::VIT_ATTN, 32, &[])?,
            host,
            params,
            params_len,
            patch,
            layers,
            post_ln,
            mm: [(mm[0], mmb[0]), (mm[1], mmb[1])],
            stage_bytes,
            split,
            bf16: std::env::var("VIT_BF16").map_or(true, |v| v != "0"),
        })
    }

    pub fn destroy(self, gpu: &Gpu) {
        self.gemm.destroy(gpu);
        for k in [self.ln, self.post, self.qkv, self.attn] {
            gpu.destroy_kernel(k);
        }
        gpu.free(self.host);
    }

    /// Scratch regions for `t` patches: (name, bytes), in order.
    pub(super) fn regions(&self, t: u32) -> [(&'static str, u64); 12] {
        let tt = t as u64;
        let ch = CH.min(pad(t)) as u64;
        [
            ("params", self.params_len),
            ("stage", self.stage_bytes),
            ("x", tt * D as u64 * 4),
            // LN outputs, attention output, the patch columns, the final embeddings
            ("hf", tt * D as u64 * 4),
            // f16 tiles of a whole-image product input (K ≤ 1152, or 4608 over t / 4 tokens)
            (
                "ht",
                x_bytes(t, D as u32)
                    .max(x_bytes(t / 4, MERGED as u32))
                    .max(x_bytes(t, KK)),
            ),
            // q f32 (and the patch bias + position addend before the layers)
            ("q", HEADS as u64 * tt * DH as u64 * 4),
            ("kv", 2 * HEADS as u64 * tt * DH as u64 * 4),
            // a chunk's product output
            ("c", ch * (FFP as u64).max(MERGED as u64) * 4),
            // a chunk's f16 tiles of the second product (FFN down, mm.2)
            (
                "ut",
                x_bytes(ch as u32, FF as u32).max(x_bytes(ch as u32, MERGED as u32)),
            ),
            ("pos", tt * 8),
            // the lo halves of `ht` and `ut` (split activations, [`VitGpu::split`])
            (
                "htl",
                if self.split {
                    x_bytes(t, D as u32)
                        .max(x_bytes(t / 4, MERGED as u32))
                        .max(x_bytes(t, KK))
                } else {
                    0
                },
            ),
            (
                "utl",
                if self.split {
                    x_bytes(ch as u32, FF as u32).max(x_bytes(ch as u32, MERGED as u32))
                } else {
                    0
                },
            ),
        ]
    }

    /// Scratch bytes an image of `t` patches needs.
    pub fn scratch_bytes(&self, t: u32) -> u64 {
        self.regions(t)
            .iter()
            .map(|r| r.1.next_multiple_of(256))
            .sum()
    }

    pub(super) fn ln(&self, r: &mut Recorder<'_>, x: u64, w: u64, b: u64, y: u64, t: u32) {
        r.dispatch(
            &self.ln,
            [t, 1, 1],
            &LnArgs {
                x,
                w,
                b,
                y,
                n: D as u32,
                xs: D as u32,
                ys: D as u32,
                eps: 1e-6,
                bf16: self.bf16 as u32,
                pad: 0,
            },
        );
    }

    /// `vit_post` over `n` tokens: y = act(c + bias) (mode 0 / 1) or y += c + bias (mode 2); `bs` = 0 for a
    /// bias vector, else the bias is a matrix with that stride.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn post(
        &self,
        r: &mut Recorder<'_>,
        c: u64,
        bias: u64,
        cs: u32,
        y: u64,
        cols: u32,
        bs: u32,
        n: u32,
        mode: u32,
    ) {
        r.dispatch(
            &self.post,
            [cols.div_ceil(256), n, 1],
            &PostArgs {
                c,
                bias,
                y,
                n: cols,
                cs,
                ys: if c == y { cs } else { cols },
                bs,
                mode,
                bf16: self.bf16 as u32,
            },
        );
    }
}
