//! Images in chat requests (TODO VIS): `image_url` parts with `data:` URLs → the vision encoder
//! (`vision` crate, mmproj GGUF) → image tokens of the prompt ([`engine::spec::PromptImage`]).
//!
//! A conversation sends its images again with every turn, so encodings are kept by content hash
//! ([`CACHE`] of them); the hash also gives the image's prompt ids, which lets prefix reuse keep the
//! state of an image it has seen.

use engine::spec::PromptImage;
use engine::vit::VitGpu;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// Encoded images kept for later requests.
const CACHE: usize = 16;

pub struct Media {
    path: Option<PathBuf>,
    enc: Mutex<Option<Arc<vision::Encoder>>>,
    cache: Mutex<Vec<(u64, Arc<Encoded>)>>,
    /// Merged-token budget of one image (llama.cpp's default: 46 × 46).
    pub max_tokens: usize,
}

/// An image of a request: its merged grid now, its embeddings once the engine thread has run the
/// encoder (on the GPU in the decoder's idle prefill scratch, or on the CPU when that is too small).
pub struct Encoded {
    pub hash: u64,
    pub nx: u32,
    pub ny: u32,
    /// The encoder input; dropped once `embd` is set.
    pub pixels: Mutex<Option<vision::preprocess::Pixels>>,
    pub embd: std::sync::OnceLock<Arc<Vec<f32>>>,
    pub encoder: Arc<vision::Encoder>,
}

/// An image's place in a prompt.
#[derive(Clone)]
pub struct Slot {
    pub start: usize,
    pub img: Arc<Encoded>,
}

impl Media {
    /// `path`: the mmproj GGUF; `None` = no vision (image parts are refused).
    pub fn new(path: Option<PathBuf>) -> Media {
        Media {
            path,
            enc: Mutex::new(None),
            cache: Mutex::new(Vec::new()),
            max_tokens: vision::preprocess::MAX_TOKENS,
        }
    }

    pub fn available(&self) -> bool {
        self.path.is_some()
    }

    fn encoder(&self) -> Result<Arc<vision::Encoder>, String> {
        let mut e = self.enc.lock().unwrap();
        if e.is_none() {
            let p = self
                .path
                .as_ref()
                .ok_or("image_url parts need a vision projector: this server has none (--mmproj)")?;
            let t = std::time::Instant::now();
            *e = Some(Arc::new(vision::Encoder::load(p)?));
            eprintln!(
                "vision encoder loaded from {} in {:.1} s",
                p.display(),
                t.elapsed().as_secs_f64()
            );
        }
        Ok(e.as_ref().unwrap().clone())
    }

    /// The image of an `image_url` URL, decoded and resized for the encoder (cheap; the encoder itself
    /// runs on the engine thread).
    pub fn prepare(&self, url: &str) -> Result<Arc<Encoded>, String> {
        if !self.available() {
            return Err("image_url parts need a vision projector: this server has none (--mmproj)".into());
        }
        let bytes = data_url(url)?;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        bytes.hash(&mut h);
        self.max_tokens.hash(&mut h);
        let hash = h.finish();
        if let Some((_, e)) = self.cache.lock().unwrap().iter().find(|(k, _)| *k == hash) {
            return Ok(e.clone());
        }
        let img = vision::preprocess::decode(&bytes)?;
        let px =
            vision::preprocess::preprocess(&img, vision::preprocess::MIN_TOKENS, self.max_tokens);
        let (nx, ny) = ((px.w / 32) as u32, (px.h / 32) as u32);
        eprintln!(
            "image {}×{} → {}×{} px → {nx}×{ny} tokens",
            img.w, img.h, px.w, px.h
        );
        let e = Arc::new(Encoded {
            hash,
            nx,
            ny,
            pixels: Mutex::new(Some(px)),
            embd: std::sync::OnceLock::new(),
            encoder: self.encoder()?,
        });
        let mut c = self.cache.lock().unwrap();
        if c.len() >= CACHE {
            c.remove(0);
        }
        c.push((hash, e.clone()));
        Ok(e)
    }
}

/// Replaces each `pad` token of `ids` by the tokens of the matching image (in order); returns where
/// the images went.
pub fn expand(ids: &mut Vec<u32>, pad: u32, images: &[Arc<Encoded>]) -> Result<Vec<Slot>, String> {
    let n_pad = ids.iter().filter(|&&t| t == pad).count();
    if n_pad != images.len() {
        return Err(format!(
            "{} images but {n_pad} image tokens in the rendered prompt (is <|image_pad|> in the text?)",
            images.len()
        ));
    }
    let mut out = Vec::with_capacity(ids.len());
    let mut it = images.iter();
    let mut spans = Vec::new();
    for &t in ids.iter() {
        if t == pad {
            let e = it.next().unwrap();
            let n = (e.nx * e.ny) as usize;
            spans.push(Slot {
                start: out.len(),
                img: e.clone(),
            });
            out.extend(engine::spec::image_ids(e.hash, n));
        } else {
            out.push(t);
        }
    }
    *ids = out;
    Ok(spans)
}

/// The bytes of a `data:[<type>][;base64],<data>` URL.
fn data_url(url: &str) -> Result<Vec<u8>, String> {
    let rest = url.strip_prefix("data:").ok_or_else(|| {
        format!(
            "image_url must be a data: URL (the server fetches nothing), got \"{}…\"",
            url.chars().take(24).collect::<String>()
        )
    })?;
    let (head, data) = rest.split_once(',').ok_or("data: URL without a comma")?;
    if !head.ends_with(";base64") {
        return Err("data: URL is not base64".into());
    }
    base64(data)
}

fn base64(s: &str) -> Result<Vec<u8>, String> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        } as u32)
    };
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for &c in s.as_bytes() {
        if c == b'=' {
            break;
        }
        if c.is_ascii_whitespace() {
            continue;
        }
        acc = (acc << 6) | val(c).ok_or("invalid base64")?;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

/// The engine thread's side: runs the encoder for every image of `slots` that has no embeddings yet —
/// on the GPU (`vit`, built on first use; `scratch` = the decoder's idle prefill scratch) when the image
/// fits the scratch, else on the CPU — and returns the images for the engine.
pub fn encode_all(
    slots: &[Slot],
    gpu: &gpu::Gpu,
    vit: &mut Option<VitGpu>,
    scratch: &gpu::Buffer,
) -> Result<Vec<PromptImage>, String> {
    let mut out = Vec::with_capacity(slots.len());
    for s in slots {
        let e = &s.img;
        if e.embd.get().is_none() {
            let px = e.pixels.lock().unwrap().take();
            let embd = match px {
                Some(px) => {
                    let t = std::time::Instant::now();
                    let p = e.encoder.patches(&px);
                    let n = (p.px * p.py) as u32;
                    if vit.is_none() {
                        *vit = Some(
                            VitGpu::new(gpu, &e.encoder).map_err(|e| format!("vision: {e:?}"))?,
                        );
                    }
                    let v = vit.as_ref().unwrap();
                    // VISION_CPU=1: always the CPU encoder (a check of the GPU one)
                    let cpu = std::env::var("VISION_CPU").is_ok_and(|v| v == "1");
                    let (data, how) = if !cpu && v.scratch_bytes(n) <= scratch.size {
                        (
                            v.encode(gpu, scratch, &p)
                                .map_err(|e| format!("vision: {e:?}"))?,
                            "GPU",
                        )
                    } else {
                        (e.encoder.encode(&px).data, "CPU")
                    };
                    eprintln!(
                        "image {}×{} tokens encoded on the {how} in {:.0} ms",
                        e.nx,
                        e.ny,
                        t.elapsed().as_secs_f64() * 1e3
                    );
                    Arc::new(data)
                }
                // another request encodes it right now (one engine thread: cannot happen)
                None => return Err("image without pixels or embeddings".into()),
            };
            let _ = e.embd.set(embd);
        }
        out.push(PromptImage {
            start: s.start,
            nx: e.nx,
            ny: e.ny,
            embd: e.embd.get().unwrap().clone(),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_decodes() {
        assert_eq!(base64("aGVsbG8gd29ybGQ=").unwrap(), b"hello world");
        assert_eq!(base64("YQ==").unwrap(), b"a");
        assert_eq!(base64("YWI").unwrap(), b"ab");
        assert!(data_url("https://x/y.png").is_err());
        assert_eq!(data_url("data:image/png;base64,YWJj").unwrap(), b"abc");
    }
}
