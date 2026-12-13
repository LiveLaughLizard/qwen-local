//! Encoder against llama.cpp (`~/llama.cpp-qwen4/build-cpu/bin/amd-vision-ref`, CPU, BF16 weights):
//! the reference files in `data/vision/*.ref` hold the image tokens' embeddings for `*.rgb` inputs.
//! Needs the mmproj at `~/models/qwen4-gsq/mmproj-Qwen4-35B-A3B-BF16.gguf` (or `VISION_MMPROJ`).

use std::path::PathBuf;
use vision::preprocess::{self, Rgb8};

fn mmproj() -> PathBuf {
    std::env::var_os("VISION_MMPROJ")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap())
                .join("models/qwen4-gsq/mmproj-Qwen4-35B-A3B-BF16.gguf")
        })
}

fn data() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/vision")
}

struct Ref {
    n_tok: usize,
    n_embd: usize,
    pos: Vec<[u32; 3]>,
    embd: Vec<f32>,
}

fn read_ref(name: &str) -> Ref {
    let b = std::fs::read(data().join(name)).unwrap();
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let (n_tok, n_embd) = (u(0) as usize, u(4) as usize);
    let mut o = 16;
    let pos = (0..n_tok)
        .map(|_| {
            let p = [u(o), u(o + 4), u(o + 8)];
            o += 12;
            p
        })
        .collect();
    let embd = b[o..o + 4 * n_tok * n_embd]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    Ref {
        n_tok,
        n_embd,
        pos,
        embd,
    }
}

thread_local! { static COS: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) }; }

/// Mean and 1st percentile of the per-token cosines of the last [`compare`] calls (then cleared).
fn cos_stats() -> (f64, f64) {
    COS.with(|c| {
        let mut v = std::mem::take(&mut *c.borrow_mut());
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (v.iter().sum::<f64>() / v.len() as f64, v[v.len() / 100])
    })
}

/// (worst cosine similarity over tokens, max |a - b| / rms(b) over all values)
fn compare(a: &[f32], b: &[f32], n: usize) -> (f64, f64) {
    let rms = (b.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / b.len() as f64).sqrt();
    let mut worst = 1.0f64;
    let mut maxd = 0f64;
    for (x, y) in a.chunks(n).zip(b.chunks(n)) {
        let (mut d, mut nx, mut ny) = (0f64, 0f64, 0f64);
        for (p, q) in x.iter().zip(y) {
            d += *p as f64 * *q as f64;
            nx += (*p as f64).powi(2);
            ny += (*q as f64).powi(2);
            maxd = maxd.max((*p as f64 - *q as f64).abs() / rms);
        }
        worst = worst.min(d / (nx.sqrt() * ny.sqrt()));
        COS.with(|c| c.borrow_mut().push(d / (nx.sqrt() * ny.sqrt())));
    }
    (worst, maxd)
}

fn check(rgb: &str, w: usize, h: usize, refname: &str) {
    if !data().join(refname).exists() {
        eprintln!("skipped: data/vision/{refname} missing (tools/vision-refs.sh writes it)");
        return;
    }
    let r = read_ref(refname);
    let px = std::fs::read(data().join(rgb)).unwrap();
    let img = Rgb8 { w, h, px };
    let pix = preprocess::preprocess(&img, preprocess::MIN_TOKENS, preprocess::MAX_TOKENS);
    let enc = vision::Encoder::load(mmproj()).unwrap();
    let t = std::time::Instant::now();
    let e = enc.encode(&pix);
    eprintln!(
        "{rgb}: {}×{} px → {}×{} tokens in {:?}",
        pix.w,
        pix.h,
        e.nx,
        e.ny,
        t.elapsed()
    );
    assert_eq!(e.nx * e.ny, r.n_tok);
    assert_eq!(r.n_embd, vision::OUT);
    for (i, p) in r.pos.iter().enumerate() {
        assert_eq!(
            [p[0], p[1], p[2]],
            [0, (i / e.nx) as u32, (i % e.nx) as u32],
            "decoder pos of token {i}"
        );
    }
    let (cos, maxd) = compare(&e.data, &r.embd, r.n_embd);
    let (mean, p1) = cos_stats();
    eprintln!(
        "{rgb} vs {refname}: token cosine mean {mean:.6}, 1st pct {p1:.6}, worst {cos:.6}; max |Δ| / rms {maxd:.4}"
    );
    // llama.cpp rounds GELU through an f16 table and (flash attention) keeps K/V in f16; its own
    // FA and non-FA paths differ by a worst-token cosine of 0.998 at 682 tokens. Measured here (2026-12-12):
    // mean >= 0.99990, 1st percentile >= 0.9986, a few edge tokens down to 0.979.
    assert!(
        mean > 0.9998 && p1 > 0.998 && cos > 0.97,
        "cosine mean {mean} p1 {p1} worst {cos}"
    );
}

#[test]
fn noise_128x96() {
    check("noise-128x96.rgb", 128, 96, "noise-128x96.ref");
}

#[test]
fn smart_resize_sizes() {
    use preprocess::{MAX_TOKENS, MIN_TOKENS, target_size};
    assert_eq!(target_size(128, 96, MIN_TOKENS, MAX_TOKENS), (128, 96));
    assert_eq!(target_size(64, 64, MIN_TOKENS, MAX_TOKENS), (96, 96));
    let (w, h) = target_size(4000, 3000, MIN_TOKENS, MAX_TOKENS);
    assert!(w * h <= MAX_TOKENS * 1024 && w % 32 == 0 && h % 32 == 0);
}

#[test]
fn grad_1000x700_resized() {
    check("grad-1000x700.rgb", 1000, 700, "grad-1000x700.ref");
}

#[test]
fn grad_2000x1500_token_cap() {
    check("grad-2000x1500.rgb", 2000, 1500, "grad-2000x1500.ref");
}

#[test]
fn grad_333x517_upscaled_odd() {
    check("grad-333x517.rgb", 333, 517, "grad-333x517.ref");
}

/// Per-tensor comparison against a reference written with graph dumps (debugging aid; prints only).
#[test]
fn intermediates_333x517() {
    let name = "dbg-333.ref";
    if !data().join(name).exists() {
        eprintln!("skipped: data/vision/{name} missing");
        return;
    }
    let b = std::fs::read(data().join(name)).unwrap();
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    let (n_tok, n_embd, n_dumps) = (u(0), u(4), u(12));
    let mut o = 16 + 12 * n_tok + 4 * n_tok * n_embd;
    let mut refs = std::collections::HashMap::new();
    for _ in 0..n_dumps {
        let nl = u(o);
        let nm = String::from_utf8(b[o + 4..o + 4 + nl].to_vec()).unwrap();
        o += 4 + nl + 4;
        let ne: Vec<usize> = (0..4)
            .map(|i| i64::from_le_bytes(b[o + 8 * i..o + 8 * i + 8].try_into().unwrap()) as usize)
            .collect();
        o += 32;
        let n: usize = ne.iter().product();
        let v: Vec<f32> = b[o..o + 4 * n]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        o += 4 * n;
        refs.insert(nm, (ne, v));
    }
    let px = std::fs::read(data().join("grad-333x517.rgb")).unwrap();
    let pix = preprocess::preprocess(
        &Rgb8 { w: 333, h: 517, px },
        preprocess::MIN_TOKENS,
        preprocess::MAX_TOKENS,
    );
    let enc = vision::Encoder::load(mmproj()).unwrap();
    let mut order = Vec::new();
    enc.encode_with(&pix, &mut |nm, v| {
        if let Some((ne, r)) = refs.get(nm) {
            let (cos, maxd) = compare(v, r, ne[0]);
            let rms = (r.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / r.len() as f64).sqrt();
            let err = (v
                .iter()
                .zip(r)
                .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
                .sum::<f64>()
                / r.len() as f64)
                .sqrt();
            order.push(format!(
                "{nm:14} ne {ne:?}: worst cos {cos:.6}, rel rms err {:.2e}, max |Δ|/rms {maxd:.3}",
                err / rms
            ));
        }
    });
    for l in order {
        eprintln!("{l}");
    }
}

/// How far llama.cpp's flash-attention path (f16 K/V) is from its own f32 attention: the noise floor.
#[test]
fn reference_fa_vs_no_fa_1000x700() {
    if !data().join("grad-1000x700-nofa.ref").exists() || !data().join("grad-1000x700.ref").exists()
    {
        eprintln!("skipped: references missing");
        return;
    }
    let a = read_ref("grad-1000x700.ref");
    let b = read_ref("grad-1000x700-nofa.ref");
    let (cos, maxd) = compare(&a.embd, &b.embd, a.n_embd);
    eprintln!("llama.cpp FA vs no FA: worst token cosine {cos:.6}, max |Δ| / rms {maxd:.4}");
}

#[test]
fn grad_1000x700_vs_no_fa() {
    check("grad-1000x700.rgb", 1000, 700, "grad-1000x700-nofa.ref");
}
