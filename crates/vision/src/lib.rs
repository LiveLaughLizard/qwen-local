//! Vision encoder of Qwen4-35B-A3B: an unmodified Qwen3-VL ViT (27 blocks, 1152 wide, 16 heads of 72)
//! plus the 2×2 patch merger, read from the mmproj GGUF (`research/01` §13). CPU, f32 activations,
//! BF16 weights ([`gemm`]).
//!
//! Graph as llama.cpp `tools/mtmd/models/qwen3vl.cpp` (MIT, ggml-org):
//! patch conv (the two temporal kernels summed: a still image is both frames) → reorder the patches
//! into 2×2 merge groups → + patch bias → + learned 48×48 position embedding, bilinearly resized
//! (align corners) → 27 pre-LN blocks `x += attn(LN1 x)`, `x += ffn(LN2 x)` with 2-D vision RoPE
//! (pairs (m, m + 36); m < 18 rotate by row, m ≥ 18 by column, base 10000) and full non-causal attention
//! → post LN → each 2×2 group concatenated to 4608 → `mm.0` → GELU → `mm.2` → 2048.
//!
//! Output: one 2048-dim embedding per merged token, row-major over the merged grid `(gy, gx)`.

pub mod gemm;
mod ops;
pub mod preprocess;

use ops::{add, attention, gelu, layer_norm, rope_tables};

use gemm::{bf16_to_f32, matmul};
use preprocess::Pixels;
use rayon::prelude::*;
use std::path::Path;

pub const PATCH: usize = 16;
pub const D: usize = 1152;
pub const HEADS: usize = 16;
pub const DH: usize = 72;
pub const FF: usize = 4304;
pub const LAYERS: usize = 27;
pub const MERGED: usize = 4 * D;
pub const OUT: usize = 2048;
const GRID: usize = 48;
const EPS: f32 = 1e-6;
const ROPE_BASE: f32 = 10000.0;

/// `y = W x + b`, W BF16 `[n_out][n_in]`.
pub struct Linear {
    pub w: Vec<u16>,
    pub b: Vec<f32>,
    pub n_in: usize,
    pub n_out: usize,
}

impl Linear {
    fn fwd(&self, x: &[f32], t: usize) -> Vec<f32> {
        matmul(x, t, self.n_in, &self.w, Some(&self.b), self.n_out)
    }
}

pub struct Block {
    pub ln1: (Vec<f32>, Vec<f32>),
    pub ln2: (Vec<f32>, Vec<f32>),
    pub qkv: Linear,
    pub out: Linear,
    pub up: Linear,
    pub down: Linear,
}

pub struct Encoder {
    /// `[1152][3][16][16]`, both temporal kernels summed.
    pub patch_w: Vec<f32>,
    pub patch_b: Vec<f32>,
    /// `[48 × 48][1152]`, row = gy · 48 + gx.
    pos: Vec<f32>,
    pub blocks: Vec<Block>,
    pub post_ln: (Vec<f32>, Vec<f32>),
    pub mm0: Linear,
    pub mm2: Linear,
}

/// What the transformer blocks start from, prepared on the host ([`Encoder::patches`]): tokens in the
/// merger's order (2 × 2 groups).
pub struct Patches {
    /// Patch grid.
    pub px: usize,
    pub py: usize,
    /// `[t][3 · 16 · 16]` pixels of each patch in the kernel's (c, ky, kx) order.
    pub cols: Vec<f32>,
    /// `[t][1152]` patch bias + resized position embedding.
    pub addend: Vec<f32>,
    /// (row, column) of each patch, the 2-D RoPE positions.
    pub pos: Vec<[u32; 2]>,
}

/// The encoder's output for one image.
pub struct Embeddings {
    /// Merged grid (tokens per row, rows).
    pub nx: usize,
    pub ny: usize,
    /// `[ny · nx][2048]`.
    pub data: Vec<f32>,
}

fn f32s(m: &gguf::Model, name: &str) -> Result<Vec<f32>, String> {
    let t = m
        .tensor(name)
        .ok_or_else(|| format!("mmproj: missing {name}"))?;
    let d = m.data(t);
    Ok(match t.ty {
        gguf::GgmlType::F32 => d
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        gguf::GgmlType::BF16 => d
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        ty => return Err(format!("mmproj: {name} is {}", ty.name())),
    })
}

fn bf16s(m: &gguf::Model, name: &str, n_in: usize, n_out: usize) -> Result<Vec<u16>, String> {
    let t = m
        .tensor(name)
        .ok_or_else(|| format!("mmproj: missing {name}"))?;
    if t.ty != gguf::GgmlType::BF16 || t.dims != [n_in as u64, n_out as u64] {
        return Err(format!("mmproj: {name} is {} {:?}", t.ty.name(), t.dims));
    }
    Ok(m.data(t)
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

fn linear(m: &gguf::Model, p: &str, n_in: usize, n_out: usize) -> Result<Linear, String> {
    Ok(Linear {
        w: bf16s(m, &format!("{p}.weight"), n_in, n_out)?,
        b: f32s(m, &format!("{p}.bias"))?,
        n_in,
        n_out,
    })
}

impl Encoder {
    pub fn load(path: impl AsRef<Path>) -> Result<Encoder, String> {
        let m = gguf::Model::open(path.as_ref()).map_err(|e| format!("mmproj: {e}"))?;
        let ty = m.kv("clip.projector_type").and_then(|v| v.as_str());
        if ty != Some("qwen3vl_merger") {
            return Err(format!(
                "mmproj: projector type {ty:?}, expected qwen3vl_merger"
            ));
        }
        let get = |k: &str| m.kv(k).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let shape = (
            get("clip.vision.embedding_length"),
            get("clip.vision.block_count"),
            get("clip.vision.attention.head_count"),
            get("clip.vision.feed_forward_length"),
            get("clip.vision.patch_size"),
            get("clip.vision.projection_dim"),
        );
        if shape != (D, LAYERS, HEADS, FF, PATCH, OUT) {
            return Err(format!("mmproj: unexpected shape {shape:?}"));
        }
        let w0 = f32s(&m, "v.patch_embd.weight")?;
        let w1 = f32s(&m, "v.patch_embd.weight.1")?;
        let patch_w = w0.iter().zip(&w1).map(|(a, b)| a + b).collect();
        let ln = |p: &str| -> Result<(Vec<f32>, Vec<f32>), String> {
            Ok((
                f32s(&m, &format!("{p}.weight"))?,
                f32s(&m, &format!("{p}.bias"))?,
            ))
        };
        let blocks = (0..LAYERS)
            .map(|l| {
                let p = format!("v.blk.{l}");
                Ok(Block {
                    ln1: ln(&format!("{p}.ln1"))?,
                    ln2: ln(&format!("{p}.ln2"))?,
                    qkv: linear(&m, &format!("{p}.attn_qkv"), D, 3 * D)?,
                    out: linear(&m, &format!("{p}.attn_out"), D, D)?,
                    up: linear(&m, &format!("{p}.ffn_up"), D, FF)?,
                    down: linear(&m, &format!("{p}.ffn_down"), FF, D)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Encoder {
            patch_w,
            patch_b: f32s(&m, "v.patch_embd.bias")?,
            pos: f32s(&m, "v.position_embd.weight")?,
            blocks,
            post_ln: ln("v.post_ln")?,
            mm0: linear(&m, "mm.0", MERGED, MERGED)?,
            mm2: linear(&m, "mm.2", MERGED, OUT)?,
        })
    }

    pub fn encode(&self, img: &Pixels) -> Embeddings {
        self.encode_with(img, &mut |_, _| {})
    }

    /// [`Encoder::encode`], handing intermediate tensors to `dump` under llama.cpp's graph names
    /// (`inp_pos_emb`, `ln1-L`, `Qcur_rope-L`, `attn_out-L`, `ffn_inp-L`, `layer_out-L`), token-major.
    pub fn encode_with(&self, img: &Pixels, dump: &mut dyn FnMut(&str, &[f32])) -> Embeddings {
        let pt = self.patches(img);
        let (px, py) = (pt.px, pt.py);
        let t = px * py;
        let kk = 3 * PATCH * PATCH;
        let mut x = vec![0f32; t * D];
        x.par_chunks_mut(D).enumerate().for_each(|(k, row)| {
            let c = &pt.cols[k * kk..(k + 1) * kk];
            for o in 0..D {
                row[o] = gemm::dot(c, &self.patch_w[o * kk..(o + 1) * kk]) + pt.addend[k * D + o];
            }
        });

        dump("inp_pos_emb", &x);
        let rope = rope_tables(&pt.pos);
        for (l, b) in self.blocks.iter().enumerate() {
            let h = layer_norm(&x, &b.ln1, D);
            dump(&format!("ln1-{l}"), &h);
            let qkv = b.qkv.fwd(&h, t);
            let att = attention(&qkv, t, &rope, &mut |q| dump(&format!("Qcur_rope-{l}"), q));
            let o = b.out.fwd(&att, t);
            dump(&format!("attn_out-{l}"), &o);
            add(&mut x, &o);
            dump(&format!("ffn_inp-{l}"), &x);
            let h = layer_norm(&x, &b.ln2, D);
            let mut u = b.up.fwd(&h, t);
            gelu(&mut u);
            let d = b.down.fwd(&u, t);
            add(&mut x, &d);
            dump(&format!("layer_out-{l}"), &x);
        }
        Embeddings {
            nx: px / 2,
            ny: py / 2,
            data: self.merge(&x),
        }
    }

    /// The merger over the residual `x` `[t][1152]` after the last block: post LN, 2 × 2 groups, mm.0, GELU,
    /// mm.2 → `[t / 4][2048]`.
    pub fn merge(&self, x: &[f32]) -> Vec<f32> {
        let t = x.len() / D;
        let x = layer_norm(x, &self.post_ln, D);
        let mut u = self.mm0.fwd(&x, t / 4);
        gelu(&mut u);
        self.mm2.fwd(&u, t / 4)
    }

    /// The host part of the encoder: patches in the merger's order, their bias + position embedding and
    /// their RoPE positions.
    pub fn patches(&self, img: &Pixels) -> Patches {
        let (px, py) = (img.w / PATCH, img.h / PATCH);
        assert!(
            px % 2 == 0 && py % 2 == 0 && px > 0 && py > 0,
            "image {}×{}",
            img.w,
            img.h
        );
        let t = px * py;
        // patch order of the merger: (ty, tx, dy, dx) → patch (2tx + dx, 2ty + dy)
        let order: Vec<(usize, usize)> = (0..t)
            .map(|k| {
                let (g, r) = (k / 4, k % 4);
                let (ty, tx) = (g / (px / 2), g % (px / 2));
                (2 * tx + r % 2, 2 * ty + r / 2)
            })
            .collect();
        let kk = 3 * PATCH * PATCH;
        let mut cols = vec![0f32; t * kk];
        cols.par_chunks_mut(kk)
            .zip(&order)
            .for_each(|(row, &(gx, gy))| {
                for c in 0..3 {
                    for ky in 0..PATCH {
                        for kx in 0..PATCH {
                            let (x, y) = (gx * PATCH + kx, gy * PATCH + ky);
                            row[(c * PATCH + ky) * PATCH + kx] =
                                img.planes[(c * img.h + y) * img.w + x];
                        }
                    }
                }
            });
        let pos = self.pos_embd(px, py);
        let mut addend = vec![0f32; t * D];
        addend
            .par_chunks_mut(D)
            .zip(&order)
            .for_each(|(row, &(gx, gy))| {
                let pe = &pos[(gy * px + gx) * D..][..D];
                for o in 0..D {
                    row[o] = self.patch_b[o] + pe[o];
                }
            });
        let pos = order
            .iter()
            .map(|&(gx, gy)| [gy as u32, gx as u32])
            .collect();
        Patches {
            px,
            py,
            cols,
            addend,
            pos,
        }
    }

    /// The 48 × 48 learned grid resized to `px × py` (ggml_interpolate bilinear, align corners), `[py][px][D]`.
    fn pos_embd(&self, px: usize, py: usize) -> Vec<f32> {
        if px == GRID && py == GRID {
            return self.pos.clone();
        }
        let sf = |n: usize| {
            if n > 1 {
                (n - 1) as f32 / (GRID - 1) as f32
            } else {
                n as f32 / GRID as f32
            }
        };
        let (sx, sy) = (sf(px), sf(py));
        let coord = |i: usize, s: f32| {
            let v = i as f32 / s;
            let i0 = (v.floor() as i64).clamp(0, GRID as i64 - 1) as usize;
            let i1 = (v.floor() as i64 + 1).clamp(0, GRID as i64 - 1) as usize;
            (i0, i1, (v - i0 as f32).clamp(0.0, 1.0))
        };
        let mut out = vec![0f32; px * py * D];
        out.par_chunks_mut(D).enumerate().for_each(|(k, row)| {
            let (y0, y1, dy) = coord(k / px, sy);
            let (x0, x1, dx) = coord(k % px, sx);
            let g = |x: usize, y: usize, o: usize| self.pos[(y * GRID + x) * D + o];
            for o in 0..D {
                row[o] = g(x0, y0, o) * (1.0 - dx) * (1.0 - dy)
                    + g(x1, y0, o) * dx * (1.0 - dy)
                    + g(x0, y1, o) * (1.0 - dx) * dy
                    + g(x1, y1, o) * dx * dy;
            }
        });
        out
    }
}
