//! Single-token and batched Vulkan graphs for the Unsloth Muse Glimmer 1.5 UD-Q4_K_XL file.
mod dense;
use crate::Result;
pub use dense::batch_for;
use dense::{BATCHES, Dense, MAX_BATCH};
use engine::{matvec::MvArgs, weights};
use gguf::{GgmlType, Model};
use gpu::{Args, Buffer, Commands, Gpu, Heap, Kernel, kernels};

const WIDTH: u64 = 6656;
pub const VOCAB: u64 = 202048;
const WINDOW: u32 = 2048;
const LAYERS: usize = 52;

fn local(i: usize) -> bool {
    i % 4 != 3
}
pub const MAX_CTX: u32 = 524288;
pub const BATCH: usize = 4;
// Mage replays the last assistant message without private reasoning. Retain
// enough old keys to rewind that suffix without reprocessing its system prompt.
pub const REWIND: usize = 512;
const _: () = assert!(REWIND >= BATCH);
const SCRATCH: u64 = 80 << 20;
pub fn q8(ctx: u32) -> bool {
    ctx > 131072
}

// The next query needs WINDOW-1 earlier tokens. Keep REWIND more
// positions for history edits (also covers batched writes).
fn capacity(i: usize, ctx: u32) -> u32 {
    if local(i) {
        ctx.min(WINDOW + REWIND as u32 - 1)
    } else {
        ctx
    }
}
fn layer_bytes(i: usize, ctx: u32) -> u64 {
    let stride = if !local(i) && q8(ctx) { 544 } else { 1024 };
    capacity(i, ctx) as u64 * stride
}
pub fn cache_bytes(ctx: u32) -> u64 {
    (0..LAYERS).map(|i| layer_bytes(i, ctx)).sum()
}
pub fn validate(m: &Model) -> Result<()> {
    if m.files.len() != 1
        || m.kv_str("general.architecture")? != "muse-glimmer"
        || m.kv_str("general.name")? != "Muse-Glimmer-1.5-30B"
        || m.kv_str("tokenizer.ggml.pre")? != "inkling2"
    {
        return Err("expected a single Muse-Glimmer-1.5-30B UD-Q4_K_XL GGUF".into());
    }
    for (key, n) in [
        ("block_count", 52),
        ("embedding_length", WIDTH),
        ("feed_forward_length", 19968),
        ("attention.head_count", 32),
        ("attention.head_count_kv", 2),
        ("attention.sliding_window", 2048),
        ("attention.key_length", 128),
        ("attention.value_length", 128),
    ] {
        let key = format!("muse-glimmer.{key}");
        if m.kv_u64(&key)? != n {
            return Err(format!("incompatible {key}").into());
        }
    }
    if m.kv_f64("muse-glimmer.rope.freq_base")? != 500000.
        || m.kv_f64("muse-glimmer.attention.layer_norm_rms_epsilon")? as f32 != 1e-5
        || m.kv_f64("muse-glimmer.logit_scale")? as f32 != 0.19611613
        || m.kv_f64("muse-glimmer.final_logit_softcapping")? != 20.
        || m.kv_u64("muse-glimmer.context_length")? < MAX_CTX as u64
    {
        return Err("incompatible Glimmer normalization, RoPE or context parameters".into());
    }
    let pattern = m
        .kv("muse-glimmer.attention.sliding_window_pattern")
        .and_then(|v| v.as_array())
        .ok_or("missing attention pattern")?;
    if pattern.len() != LAYERS
        || pattern
            .iter()
            .enumerate()
            .any(|(i, v)| v.as_bool() != Some(local(i)))
    {
        return Err("unexpected attention pattern".into());
    }
    let check = |name: &str, dims: &[u64]| -> Result<()> {
        let t = m.tensor(name).ok_or_else(|| format!("missing {name}"))?;
        let ty = if dims.len() == 1 {
            GgmlType::F32
        } else {
            GgmlType::Q4_K
        };
        if t.dims != dims || t.ty != ty {
            return Err(format!("{name}: expected {ty:?} {dims:?}").into());
        }
        Ok(())
    };
    check("output.weight", &[WIDTH, VOCAB])?;
    check("token_embd.weight", &[WIDTH, VOCAB])?;
    check("output_norm.weight", &[WIDTH])?;
    for i in 0..LAYERS {
        for (name, k, n) in [
            ("attn_norm", WIDTH, 0),
            ("attn_q_norm", 128, 0),
            ("attn_k_norm", 128, 0),
            ("post_attention_norm", WIDTH, 0),
            ("ffn_norm", WIDTH, 0),
            ("post_ffw_norm", WIDTH, 0),
            ("attn_q", WIDTH, 4096),
            ("attn_k", WIDTH, 256),
            ("attn_v", WIDTH, 256),
            ("attn_gate", WIDTH, 4096),
            ("attn_output", 4096, WIDTH),
            ("ffn_gate", WIDTH, 19968),
            ("ffn_up", WIDTH, 19968),
            ("ffn_down", 19968, WIDTH),
        ] {
            let dims = [k, n];
            check(
                &format!("blk.{i}.{name}.weight"),
                &dims[..if n == 0 { 1 } else { 2 }],
            )?;
        }
    }
    if m.tensors().len() != 731 {
        return Err("unexpected tensor count".into());
    }
    Ok(())
}

// All push constants below are device addresses followed by two u32s.
#[repr(C)]
#[derive(Clone, Copy)]
struct Push<const N: usize>([u64; N], u32, u32);
unsafe impl<const N: usize> Args for Push<N> {}

pub struct Decoder<'a> {
    gpu: &'a Gpu,
    model: &'a Model,
    ctx: u32,
    graph: Commands<'a>,
    prefill: Commands<'a>,
    large: Vec<Commands<'a>>,
    dense: Option<Dense>,
    cache: Vec<Buffer>,
    io: Vec<Buffer>,
    scale: f32,
    cap: f32,
    weights: Option<weights::DeviceWeights>,
    scratch: Option<Buffer>,
    kernels: Vec<Kernel>,
}

impl<'a> Decoder<'a> {
    pub fn new(gpu: &'a Gpu, m: &'a Model, ctx: u32) -> Result<Self> {
        let scale = m.kv_f64("muse-glimmer.logit_scale")? as f32;
        let cap = m.kv_f64("muse-glimmer.final_logit_softcapping")? as f32;
        if !(1..=MAX_CTX).contains(&ctx) {
            return Err("invalid context".into());
        }
        let bytes = cache_bytes(ctx) + SCRATCH;
        let (weights, report) = weights::load(gpu, m, bytes + (1024 << 20))?;
        eprintln!(
            "{}: {:.2} GiB weights, {} MiB KV",
            gpu.name,
            gpu::gib(report.device_bytes),
            cache_bytes(ctx) >> 20
        );
        // Each layer fits a single allocation even at 512K (272 MiB).
        let cache = (0..LAYERS)
            .map(|i| gpu.buffer(Heap::Device, layer_bytes(i, ctx)))
            .collect::<gpu::Result<Vec<_>>>()?;
        let mut arena = gpu.arena(Heap::Device, SCRATCH)?;
        let parts = arena.alloc(dense::PART_BYTES)?.addr;
        let dense = Dense::new(gpu, &mut arena)?;
        let input = gpu.buffer(Heap::Host, WIDTH * 4 * MAX_BATCH as u64 + 4)?;
        let logits = gpu.buffer(Heap::Host, VOCAB * 4)?;
        let pos = input.addr + WIDTH * 4 * MAX_BATCH as u64;
        let mut alloc = |n| arena.alloc(n * 4u64 * MAX_BATCH as u64).map(|s| s.addr);
        let x = alloc(WIDTH)?;
        let tmp = alloc(WIDTH)?;
        let proj = alloc(WIDTH)?;
        let q = alloc(4096)?;
        let k = alloc(256)?;
        let v = alloc(256)?;
        let gate = alloc(19968)?;
        let up = alloc(19968)?;
        let pipes = vec![
            gpu.kernel("mv_q4_k", kernels::MV_Q4_K, 32, &[32, 256])?,
            gpu.kernel("norm", kernels::GLIMMER_NORM, 32, &[])?,
            gpu.kernel("kv", kernels::GLIMMER_KV, 32, &[])?,
            gpu.kernel("attention", kernels::GLIMMER_ATTN, 32, &[])?,
            gpu.kernel("swiglu", kernels::GLIMMER_SWIGLU, 32, &[])?,
            gpu.kernel("merge", kernels::GLIMMER_MERGE, 32, &[])?,
            gpu.kernel(
                "mv_batch",
                kernels::MV_Q4_K,
                32,
                &[32, 256, 0, BATCH as u32],
            )?,
        ];
        let record = |batch: u32| -> gpu::Result<Commands<'a>> {
            let mut r = gpu.record(false)?;
            let addr = |name: &str| weights.get(name).unwrap().addr;
            let norm = |r: &mut gpu::Recorder, src, w, dst, residual| {
                r.dispatch(
                    &pipes[1],
                    [1, batch, 1],
                    &Push([src, w, dst], WIDTH as u32, residual),
                );
                r.barrier();
            };
            let mv = |r: &mut gpu::Recorder, name: &str, src, dst| {
                let t = weights.get(name).unwrap();
                if batch > BATCH as u32 {
                    dense.record(r, t, batch, src, dst);
                    return;
                }
                let cols = t.dims[0] as u32;
                let rows = t.dims[1] as u32;
                // Glimmer has 104 or 312 units per row. The shader handles tails.
                r.dispatch(
                    &pipes[if batch == 1 { 0 } else { 6 }],
                    [rows.div_ceil(8), 1, 1],
                    &MvArgs {
                        w: t.addr,
                        x: src,
                        y: dst,
                        row_bytes: cols / 256 * 144,
                        units: cols / 64,
                        rows,
                        x_div: 1,
                        ids: 0,
                        w_stride: 0,
                        x_stride: 0,
                        y_stride: 0,
                        x_col: cols,
                        y_col: rows,
                    },
                );
            };
            r.barrier();
            norm(&mut r, input.addr, 0, x, 0);
            for (i, buf) in cache.iter().enumerate() {
                let name = |s: &str| format!("blk.{i}.{s}.weight");
                let w = |s: &str| addr(&name(s));
                let size = capacity(i, ctx);
                let kv = buf.addr;
                let mode = if local(i) {
                    1
                } else if q8(ctx) {
                    2
                } else {
                    0
                };
                norm(&mut r, x, w("attn_norm"), tmp, 0);
                for (s, dst) in [
                    ("attn_q", q),
                    ("attn_k", k),
                    ("attn_v", v),
                    ("attn_gate", gate),
                ] {
                    mv(&mut r, &name(s), tmp, dst);
                }
                r.barrier();
                r.dispatch(
                    &pipes[2],
                    [34, batch, 1],
                    &Push(
                        [q, k, v, w("attn_q_norm"), w("attn_k_norm"), kv, pos],
                        size,
                        mode,
                    ),
                );
                r.barrier();
                let tiles = size.div_ceil(4096).min(dense::tiles(batch as usize) as u32);
                let attn = Push([q, gate, up, kv, pos, parts], size, mode);
                r.dispatch(&pipes[3], [32, batch, tiles], &attn);
                r.barrier();
                if tiles > 1 {
                    r.dispatch(&pipes[5], [32, batch, 1], &attn);
                    r.barrier();
                }
                mv(&mut r, &name("attn_output"), up, proj);
                r.barrier();
                norm(&mut r, proj, w("post_attention_norm"), x, 1);
                norm(&mut r, x, w("ffn_norm"), tmp, 0);
                mv(&mut r, &name("ffn_up"), tmp, up);
                mv(&mut r, &name("ffn_gate"), tmp, gate);
                r.barrier();
                r.dispatch(&pipes[4], [78, batch, 1], &Push([gate, up], 0, 0));
                r.barrier();
                mv(&mut r, &name("ffn_down"), gate, proj);
                r.barrier();
                norm(&mut r, proj, w("post_ffw_norm"), x, 1);
            }
            // Leave the final prompt token for the decode graph.
            if batch > 1 {
                return r.finish();
            }
            norm(&mut r, x, addr("output_norm.weight"), tmp, 0);
            mv(&mut r, "output.weight", tmp, logits.addr);
            r.barrier_host();
            r.finish()
        };
        let graph = record(1)?;
        let prefill = record(BATCH as u32)?;
        let large = BATCHES
            .iter()
            .map(|&n| record(n as u32))
            .collect::<gpu::Result<Vec<_>>>()?;
        Ok(Self {
            large,
            dense: Some(dense),
            gpu,
            model: m,
            ctx,
            graph,
            prefill,
            cache,
            io: vec![input, logits],
            scale,
            cap,
            weights: Some(weights),
            scratch: Some(arena.buffer),
            kernels: pipes,
        })
    }

    pub fn step(&mut self, id: u32, pos: u32, output: bool) -> Result<Vec<f32>> {
        self.submit(&[id], pos)?;
        if !output {
            return Ok(Vec::new());
        }
        let raw = unsafe {
            std::slice::from_raw_parts(self.io[1].mapped().unwrap().cast::<f32>(), VOCAB as usize)
        };
        if !raw.iter().all(|v| v.is_finite()) {
            return Err("non-finite logits".into());
        }
        Ok(raw
            .iter()
            .map(|x| self.cap * (x * self.scale / self.cap).tanh())
            .collect())
    }
    pub fn submit(&mut self, ids: &[u32], pos: u32) -> Result<()> {
        if pos as usize + ids.len() > self.ctx as usize
            || !dense::fits(ids.len().max(1), pos as usize + ids.len())
            || ids.iter().any(|&id| id as u64 >= VOCAB)
        {
            return Err("invalid batch or position".into());
        }
        let graph = match ids.len() {
            1 => &self.graph,
            BATCH => &self.prefill,
            n => {
                &self.large[BATCHES
                    .iter()
                    .position(|&b| b == n)
                    .ok_or("unsupported batch")?]
            }
        };
        let t = self.model.tensor("token_embd.weight").unwrap();
        // Coherent mapped input. The previous submit has completed its fence.
        unsafe {
            let ptr = self.io[0].mapped().unwrap().cast::<f32>();
            for (col, &id) in ids.iter().enumerate() {
                let row = self.model.rows(t, id as u64, 1);
                let dst = ptr.add(col * WIDTH as usize);
                quant::dequantize(
                    t.ty,
                    row,
                    std::slice::from_raw_parts_mut(dst, WIDTH as usize),
                );
            }
            ptr.add(WIDTH as usize * MAX_BATCH).cast::<u32>().write(pos);
        }
        self.gpu.run(graph)?;
        Ok(())
    }
}

impl Drop for Decoder<'_> {
    fn drop(&mut self) {
        self.dense.take().unwrap().free(self.gpu);
        for k in self.kernels.drain(..) {
            self.gpu.destroy_kernel(k)
        }
        for buffer in self.io.drain(..).chain(self.cache.drain(..)) {
            self.gpu.free(buffer);
        }
        self.weights.take().unwrap().free(self.gpu);
        self.gpu.free(self.scratch.take().unwrap());
    }
}

#[cfg(test)]
mod tests;
