//! Image → normalized f32 planes at the encoder's size, as llama.cpp's `mtmd_image_preprocessor_qwen3vl`
//! (`tools/mtmd/mtmd-image.cpp`, MIT, ggml-org): "smart resize" to multiples of 32 px within a token budget,
//! Pillow-compatible bicubic resampling on 8-bit pixels (fixed point, 22 fractional bits), then
//! `(x / 255 - 0.5) / 0.5`. Ported for bit-equal pixels with the reference.

/// An 8-bit RGB image, row-major, 3 bytes per pixel.
#[derive(Clone)]
pub struct Rgb8 {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

/// Merged tokens allowed per image (llama.cpp `set_limit_image_tokens(8, 4096)` capped by
/// `set_default_max_tokens(46 * 46)`).
pub const MIN_TOKENS: usize = 8;
pub const MAX_TOKENS: usize = 46 * 46;
/// patch 16 × merge 2.
pub const ALIGN: usize = 32;

/// `calc_size_preserved_ratio` with `round_half_even` (Python `round`), in f32 as the reference.
pub fn target_size(w: usize, h: usize, min_tokens: usize, max_tokens: usize) -> (usize, usize) {
    let f = ALIGN as f32;
    let area = (ALIGN * ALIGN) as f32;
    let (min_px, max_px) = (min_tokens as f32 * area, max_tokens as f32 * area);
    let round = |x: f32| ((x / f).round_ties_even() as i64).max(1) as f32 * f;
    let ceil = |x: f32| (x / f).ceil() * f;
    let floor = |x: f32| (x / f).floor() * f;
    let (wf, hf) = (w as f32, h as f32);
    let mut wb = round(wf).max(f);
    let mut hb = round(hf).max(f);
    if hb * wb > max_px {
        let beta = (hf * wf / max_px).sqrt();
        hb = floor(hf / beta).max(f);
        wb = floor(wf / beta).max(f);
    } else if hb * wb < min_px {
        let beta = (min_px / (hf * wf)).sqrt();
        hb = ceil(hf * beta);
        wb = ceil(wf * beta);
    }
    (wb as usize, hb as usize)
}

const PRECISION_BITS: u32 = 22;

fn bicubic(x: f64) -> f64 {
    let x = x.abs();
    let a = -0.5;
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

/// Pillow `precompute_coeffs`: per output pixel the first input pixel, the count and fixed-point weights.
fn weights(n_in: usize, n_out: usize) -> (usize, Vec<(usize, usize)>, Vec<i32>) {
    let scale = n_in as f64 / n_out as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(n_out);
    let mut k = vec![0i32; n_out * ksize];
    let mut pre = vec![0f64; ksize];
    for xx in 0..n_out {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(n_in as i64) as usize - xmin;
        let mut ww = 0.0;
        for x in 0..xmax {
            let w = bicubic((x as f64 + xmin as f64 - center + 0.5) * ss);
            pre[x] = w;
            ww += w;
        }
        for x in 0..ksize {
            let w = if x < xmax && ww != 0.0 {
                pre[x] / ww
            } else if x < xmax {
                pre[x]
            } else {
                0.0
            };
            let s = (1u64 << PRECISION_BITS) as f64;
            k[xx * ksize + x] = (w * s + if w < 0.0 { -0.5 } else { 0.5 }) as i32;
        }
        bounds.push((xmin, xmax));
    }
    (ksize, bounds, k)
}

fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Separable two-pass resize (horizontal first), as `img_tool::resize_pillow` with bicubic.
pub fn resize(img: &Rgb8, w: usize, h: usize) -> Rgb8 {
    let half = 1i32 << (PRECISION_BITS - 1);
    let mut cur = img.clone();
    if w != cur.w {
        let (ks, b, k) = weights(cur.w, w);
        let mut out = vec![0u8; w * cur.h * 3];
        for y in 0..cur.h {
            let row = &cur.px[y * cur.w * 3..];
            for (xx, &(x0, n)) in b.iter().enumerate() {
                let mut s = [half; 3];
                for x in 0..n {
                    let kw = k[xx * ks + x];
                    for c in 0..3 {
                        s[c] += row[(x0 + x) * 3 + c] as i32 * kw;
                    }
                }
                for c in 0..3 {
                    out[(y * w + xx) * 3 + c] = clip8(s[c] >> PRECISION_BITS);
                }
            }
        }
        cur = Rgb8 {
            w,
            h: cur.h,
            px: out,
        };
    }
    if h != cur.h {
        let (ks, b, k) = weights(cur.h, h);
        let re = cur.w * 3;
        let mut out = vec![0u8; re * h];
        let mut acc = vec![0i32; re];
        for (yy, &(y0, n)) in b.iter().enumerate() {
            acc.fill(half);
            for y in 0..n {
                let kw = k[yy * ks + y];
                let row = &cur.px[(y0 + y) * re..(y0 + y + 1) * re];
                for (a, &p) in acc.iter_mut().zip(row) {
                    *a += p as i32 * kw;
                }
            }
            for (o, &a) in out[yy * re..(yy + 1) * re].iter_mut().zip(&acc) {
                *o = clip8(a >> PRECISION_BITS);
            }
        }
        cur = Rgb8 {
            w: cur.w,
            h,
            px: out,
        };
    }
    cur
}

/// The encoder input: channel planes `[3][h][w]`, normalized.
pub struct Pixels {
    pub w: usize,
    pub h: usize,
    pub planes: Vec<f32>,
}

pub fn preprocess(img: &Rgb8, min_tokens: usize, max_tokens: usize) -> Pixels {
    let (w, h) = target_size(img.w, img.h, min_tokens, max_tokens);
    let r = if (w, h) == (img.w, img.h) {
        img.clone()
    } else {
        resize(img, w, h)
    };
    let mut planes = vec![0f32; 3 * w * h];
    for i in 0..w * h {
        for c in 0..3 {
            let v = r.px[i * 3 + c] as f32 / 255.0;
            planes[c * w * h + i] = (v - 0.5) / 0.5;
        }
    }
    Pixels { w, h, planes }
}

/// Decodes JPEG / PNG / WebP / GIF / BMP bytes into RGB8 (alpha dropped, as stb/Wuffs in llama.cpp).
pub fn decode(bytes: &[u8]) -> Result<Rgb8, String> {
    let img = image::load_from_memory(bytes).map_err(|e| format!("image decode: {e}"))?;
    let rgb = img.to_rgb8();
    Ok(Rgb8 {
        w: rgb.width() as usize,
        h: rgb.height() as usize,
        px: rgb.into_raw(),
    })
}
