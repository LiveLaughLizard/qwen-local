//! The vision encoder on the GPU (TODO VIS) against llama.cpp's embeddings (`data/vision/*.ref`, written by
//! `tools/vision-refs.sh`) with the gate of the CPU encoder (`crates/vision/tests/parity.rs`), and against
//! the CPU encoder itself.

use engine::vit::VitGpu;
use gpu::{Gpu, Heap};
use std::path::PathBuf;
use vision::preprocess::{self, Rgb8};

fn data() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/vision")
}

fn mmproj() -> PathBuf {
    std::env::var_os("VISION_MMPROJ")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("HOME")).join("models/qwen4-gsq/mmproj-Qwen4-35B-A3B-BF16.gguf")
        })
}

fn read_ref(name: &str) -> (usize, Vec<f32>) {
    let b = std::fs::read(data().join(name)).unwrap();
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    let (n, e) = (u(0), u(4));
    let o = 16 + 12 * n;
    (
        n,
        b[o..o + 4 * n * e]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
    )
}

/// (mean, 1st percentile, worst) per-token cosine.
fn cosines(a: &[f32], b: &[f32], n: usize) -> (f64, f64, f64) {
    let mut v: Vec<f64> = a
        .chunks(n)
        .zip(b.chunks(n))
        .map(|(x, y)| {
            let d: f64 = x.iter().zip(y).map(|(p, q)| *p as f64 * *q as f64).sum();
            let nx: f64 = x.iter().map(|p| (*p as f64).powi(2)).sum();
            let ny: f64 = y.iter().map(|q| (*q as f64).powi(2)).sum();
            d / (nx.sqrt() * ny.sqrt())
        })
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (
        v.iter().sum::<f64>() / v.len() as f64,
        v[v.len() / 100],
        v[0],
    )
}

#[test]
#[ignore = "needs the GPU"]
fn vit_gpu_vs_references() {
    let enc = vision::Encoder::load(mmproj()).unwrap();
    let g = Gpu::new().unwrap();
    let mut fails = Vec::new();
    let vit = VitGpu::new(&g, &enc).unwrap();
    for (rgb, w, h, rf, cpu) in [
        ("noise-128x96.rgb", 128, 96, "noise-128x96.ref", true),
        ("grad-333x517.rgb", 333, 517, "grad-333x517.ref", true),
        ("grad-1000x700.rgb", 1000, 700, "grad-1000x700.ref", false),
        (
            "grad-2000x1500.rgb",
            2000,
            1500,
            "grad-2000x1500.ref",
            false,
        ),
        ("test1-640x488.rgb", 640, 488, "test1-640x488.ref", true),
    ] {
        if !data().join(rf).exists() {
            eprintln!("skipped {rf}: run tools/vision-refs.sh");
            continue;
        }
        let px = std::fs::read(data().join(rgb)).unwrap();
        let pix = preprocess::preprocess(
            &Rgb8 { w, h, px },
            preprocess::MIN_TOKENS,
            preprocess::MAX_TOKENS,
        );
        let p = enc.patches(&pix);
        let t = (p.px * p.py) as u32;
        let scratch = g.buffer(Heap::Device, vit.scratch_bytes(t)).unwrap();
        // warm-up (pipelines, clocks), then timed
        vit.encode(&g, &scratch, &p).unwrap();
        let t0 = std::time::Instant::now();
        let e = vit.encode(&g, &scratch, &p).unwrap();
        let dt = t0.elapsed();
        g.free(scratch);
        let (n, r) = read_ref(rf);
        assert_eq!(e.len(), n * vision::OUT);
        let (mean, p1, worst) = cosines(&e, &r, vision::OUT);
        eprintln!(
            "{rgb}: {t} patches → {n} tokens in {:.1} ms (scratch {:.0} MB); vs llama.cpp: cosine mean {mean:.6}, 1st pct {p1:.6}, worst {worst:.6}",
            dt.as_secs_f64() * 1e3,
            vit.scratch_bytes(t) as f64 / 1e6
        );
        if cpu {
            let c = enc.encode(&pix);
            let (mean, p1, worst) = cosines(&e, &c.data, vision::OUT);
            eprintln!(
                "{rgb}: vs the CPU encoder: cosine mean {mean:.6}, 1st pct {p1:.6}, worst {worst:.6}"
            );
            let (cm, cp, cw) = cosines(&c.data, &r, vision::OUT);
            eprintln!(
                "{rgb}: (CPU encoder vs llama.cpp: mean {cm:.6}, 1st pct {cp:.6}, worst {cw:.6})"
            );
        }
        fails.push((rgb, mean, p1, worst));
    }
    vit.destroy(&g);
    for (rgb, mean, p1, worst) in fails {
        // The photo has a few tokens that amplify any rounding difference: the CPU encoder itself is at
        // mean 0.99907, 1st pct 0.976, worst 0.88 against llama.cpp there (2026-12-12).
        let gate = if rgb.starts_with("test1") {
            (0.998, 0.96, 0.7)
        } else {
            (0.9998, 0.998, 0.99)
        };
        assert!(
            mean > gate.0 && p1 > gate.1 && worst > gate.2,
            "{rgb} vs llama.cpp"
        );
    }
}

/// Debug: the residual after `VIT_STOP` layers against the CPU encoder's.
#[test]
#[ignore = "needs the GPU"]
fn vit_gpu_layers() {
    let enc = vision::Encoder::load(mmproj()).unwrap();
    let g = Gpu::new().unwrap();
    let vit = VitGpu::new(&g, &enc).unwrap();
    let (f, w, h) = match std::env::var("VIT_IMAGE").as_deref() {
        Ok("333") => (data().join("grad-333x517.rgb"), 333, 517),
        Ok("rgb") => {
            let wh: Vec<usize> = std::env::var("VIT_WH")
                .unwrap()
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            (
                PathBuf::from(std::env::var("VIT_RGB").unwrap()),
                wh[0],
                wh[1],
            )
        }
        _ => (data().join("noise-128x96.rgb"), 128, 96),
    };
    let px = std::fs::read(f).unwrap();
    let pix = preprocess::preprocess(
        &Rgb8 { w, h, px },
        preprocess::MIN_TOKENS,
        preprocess::MAX_TOKENS,
    );
    let p = enc.patches(&pix);
    let t = (p.px * p.py) as u32;
    let scratch = g.buffer(Heap::Device, vit.scratch_bytes(t)).unwrap();
    let mut cpu = std::collections::HashMap::new();
    enc.encode_with(&pix, &mut |n, v| {
        cpu.insert(n.to_string(), v.to_vec());
    });
    unsafe { std::env::set_var("VIT_STOP_ATTN", "1") };
    let x = {
        unsafe { std::env::set_var("VIT_STOP", "1") };
        vit.encode(&g, &scratch, &p).unwrap()
    };
    let (mean, _, worst) = cosines(&x, &cpu["ffn_inp-0"], vision::D);
    eprintln!("layer 0 attention residual (ffn_inp-0): cosine mean {mean:.6}, worst {worst:.6}");
    unsafe { std::env::remove_var("VIT_STOP_ATTN") };
    for stop in [0usize, 1, 2, 4, 8, 16, 27] {
        unsafe { std::env::set_var("VIT_STOP", stop.to_string()) };
        let x = vit.encode(&g, &scratch, &p).unwrap();
        let name = if stop == 0 {
            "inp_pos_emb".to_string()
        } else {
            format!("layer_out-{}", stop - 1)
        };
        let (mean, _, worst) = cosines(&x, &cpu[&name], vision::D);
        eprintln!("after {stop} layers ({name}): cosine mean {mean:.6}, worst {worst:.6}");
        if stop == 27 {
            unsafe { std::env::remove_var("VIT_STOP") };
            let e = vit.encode(&g, &scratch, &p).unwrap();
            let m = enc.merge(&x);
            let (mean, _, worst) = cosines(&e, &m, vision::OUT);
            eprintln!(
                "GPU embeddings vs the CPU merger over the GPU residual: mean {mean:.6}, worst {worst:.6}"
            );
            let c = enc.merge(&cpu["layer_out-26"]);
            let (mean, _, worst) = cosines(&m, &c, vision::OUT);
            eprintln!("CPU merger over GPU vs CPU residual: mean {mean:.6}, worst {worst:.6}");
        }
    }
    unsafe { std::env::remove_var("VIT_STOP") };
    g.free(scratch);
    vit.destroy(&g);
}

/// The GPU encoder in a scratch full of NaN (as the lent prefill scratch is full of old data) against the
/// CPU encoder, on the raw RGB in `VIT_RGB` (`W H` in `VIT_WH`, e.g. from the `to_rgb` example).
#[test]
#[ignore = "needs the GPU and VIT_RGB / VIT_WH"]
fn vit_gpu_dirty_scratch() {
    let (Ok(f), Ok(wh)) = (std::env::var("VIT_RGB"), std::env::var("VIT_WH")) else {
        eprintln!("skipped: VIT_RGB / VIT_WH unset");
        return;
    };
    let mut it = wh.split_whitespace().map(|v| v.parse::<usize>().unwrap());
    let (w, h) = (it.next().unwrap(), it.next().unwrap());
    let enc = vision::Encoder::load(mmproj()).unwrap();
    let g = Gpu::new().unwrap();
    let vit = VitGpu::new(&g, &enc).unwrap();
    let pix = preprocess::preprocess(
        &Rgb8 {
            w,
            h,
            px: std::fs::read(f).unwrap(),
        },
        preprocess::MIN_TOKENS,
        preprocess::MAX_TOKENS,
    );
    let p = enc.patches(&pix);
    let t = (p.px * p.py) as u32;
    let scratch = g.buffer(Heap::Device, vit.scratch_bytes(t)).unwrap();
    g.once(|r| r.fill(&scratch, 0, scratch.size, 0x7fc0_0000))
        .unwrap();
    let e = vit.encode(&g, &scratch, &p).unwrap();
    let nan = e.iter().filter(|v| !v.is_finite()).count();
    let c = enc.encode(&pix);
    let (mean, p1, worst) = cosines(&e, &c.data, vision::OUT);
    eprintln!(
        "{}×{} px: {} non-finite; vs CPU: cosine mean {mean:.6}, 1st pct {p1:.6}, worst {worst:.6}",
        pix.w, pix.h, nan
    );
    g.free(scratch);
    vit.destroy(&g);
}
