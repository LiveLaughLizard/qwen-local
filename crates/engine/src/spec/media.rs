//! Images in a prompt (TODO VIS, research/01 §13).
//!
//! An image is a run of `nx · ny` prompt tokens whose embeddings come from the vision encoder. In the
//! prompt they carry ids `>= IMG_ID_BASE` derived from the image's content ([`image_ids`]), so that prefix
//! reuse ([`Session`]) tells two images apart; the model sees the image token
//! ([`IMG_MODEL_ID`]) in their place wherever it needs a token id (PLE rows, penalty history).
//!
//! Rotation positions (llama.cpp `mtmd_image_tokens_get_decoder_pos`): token k of an image that starts
//! at position p0 rotates by (p0, p0 + k / nx, p0 + k % nx); the image advances the position by
//! max(nx, ny), so later text sits at `cell + delta` with delta = Σ (max(nx, ny) − nx · ny).
//!
//! Image tokens only ever go through prefill chunks: a chunk that holds one is taken at any size, and a
//! sequence is never resumed inside an image (the steps and windows have no image path).

use super::*;
use std::sync::Arc;

/// Prompt ids at or above this stand for image tokens (no vocabulary id comes close: 248,320 tokens).
pub const IMG_ID_BASE: u32 = 0x4000_0000;
/// The image token of the vocabulary (`<|image_pad|>`, `qwen4exp.ple.image_token_id`).
pub const IMG_MODEL_ID: u32 = 248_056;

/// One image of a prompt: its tokens are `prompt[start .. start + nx · ny]`, row-major over the merged
/// grid; `embd` holds 2048 floats per token.
#[derive(Clone)]
pub struct PromptImage {
    pub start: usize,
    pub nx: u32,
    pub ny: u32,
    pub embd: Arc<Vec<f32>>,
}

impl PromptImage {
    pub fn len(&self) -> usize {
        (self.nx * self.ny) as usize
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Prompt ids of the `n` tokens of an image whose content hashes to `hash`.
pub fn image_ids(hash: u64, n: usize) -> Vec<u32> {
    (0..n as u64)
        .map(|k| {
            let mut x = hash ^ k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
            x ^= x >> 33;
            IMG_ID_BASE | (x as u32 & (IMG_ID_BASE - 1))
        })
        .collect()
}

/// The id the model sees for prompt id `t`.
pub fn model_id(t: u32) -> u32 {
    if t >= IMG_ID_BASE { IMG_MODEL_ID } else { t }
}

/// The images of one prompt with their position bookkeeping.
pub(super) struct Media<'a> {
    pub(super) images: &'a [PromptImage],
    /// Delta of the text before image i (and, last, after all of them).
    deltas: Vec<i64>,
}

impl<'a> Media<'a> {
    /// `images` must be ascending, apart, inside `prompt` and never cover its last token; their tokens
    /// must be the image ids and every other token a vocabulary id.
    pub(super) fn new(images: &'a [PromptImage], prompt: &[u32]) -> Media<'a> {
        let mut deltas = vec![0i64];
        let mut end = 0;
        for im in images {
            assert!(
                im.start >= end && im.nx > 0 && im.ny > 0,
                "images overlap or are empty"
            );
            assert!(
                im.start + im.len() < prompt.len(),
                "an image ends the prompt"
            );
            assert_eq!(im.embd.len(), im.len() * 2048, "image embeddings");
            end = im.start + im.len();
            let d = i64::from(im.nx.max(im.ny)) - im.len() as i64;
            deltas.push(deltas.last().unwrap() + d);
        }
        let m = Media { images, deltas };
        for (i, &t) in prompt.iter().enumerate() {
            assert_eq!(
                t >= IMG_ID_BASE,
                m.image_at(i).is_some(),
                "prompt token {i} vs the images"
            );
        }
        m
    }

    /// (image, token index) of cell `c`.
    pub(super) fn image_at(&self, c: usize) -> Option<(usize, usize)> {
        let i = self.images.partition_point(|im| im.start + im.len() <= c);
        let im = self.images.get(i)?;
        (c >= im.start).then(|| (i, c - im.start))
    }

    /// Delta of a text cell `c` (or of anything after the prompt).
    pub(super) fn delta_at(&self, c: usize) -> i32 {
        let i = self.images.partition_point(|im| im.start + im.len() <= c);
        self.deltas[i] as i32
    }

    /// Rotation position (t, y, x) of cell `c`.
    pub(super) fn pos(&self, c: usize) -> [u32; 3] {
        match self.image_at(c) {
            Some((i, k)) => {
                let im = &self.images[i];
                let p0 = (im.start as i64 + self.deltas[i]) as u32;
                let nx = im.nx as usize;
                [p0, p0 + (k / nx) as u32, p0 + (k % nx) as u32]
            }
            None => [(c as i64 + i64::from(self.delta_at(c))) as u32; 3],
        }
    }

    /// Whether a sequence may resume with cell `r` next: not inside an image (its first token included).
    pub(super) fn resumable(&self, r: usize) -> bool {
        self.image_at(r).is_none()
    }

    /// Whether cells `a .. b` hold an image token.
    pub(super) fn any_in(&self, a: usize, b: usize) -> bool {
        let i = self.images.partition_point(|im| im.start + im.len() <= a);
        self.images.get(i).is_some_and(|im| im.start < b)
    }

    /// Points the decoder's rotation table at cells `a .. b` (and the 3 before: an indexer block takes the
    /// position of its first cell), with the delta of the text after them.
    pub(super) fn set_rope(&self, dec: &mut Decoder, a: usize, b: usize) {
        if self.images.is_empty() {
            return;
        }
        let base = a.saturating_sub(3);
        let table: Vec<[u32; 3]> = (base..b).map(|c| self.pos(c)).collect();
        dec.set_rope(self.delta_at(b), base as u32, &table);
    }

    /// The token words and image rows of a prefill chunk over cells `a .. b`.
    pub(super) fn chunk(&self, prompt: &[u32], a: usize, b: usize) -> (Vec<u32>, Vec<f32>) {
        let mut rows = Vec::new();
        let words = (a..b)
            .map(|c| match self.image_at(c) {
                Some((i, k)) => {
                    let r = (rows.len() / 2048) as u32;
                    rows.extend_from_slice(&self.images[i].embd[k * 2048..(k + 1) * 2048]);
                    crate::decode::IMG_TOKEN | r
                }
                None => prompt[c],
            })
            .collect();
        (words, rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(start: usize, nx: u32, ny: u32) -> PromptImage {
        PromptImage {
            start,
            nx,
            ny,
            embd: Arc::new(vec![0.0; (nx * ny) as usize * 2048]),
        }
    }

    #[test]
    fn positions_follow_mtmd() {
        // 5 text, a 4 × 3 image, 3 text, a 2 × 2 image, 2 text
        let ims = [img(5, 4, 3), img(20, 2, 2)];
        let mut prompt: Vec<u32> = (0..26).collect();
        for im in &ims {
            let ids = image_ids(im.start as u64, im.len());
            prompt[im.start..im.start + im.len()].copy_from_slice(&ids);
        }
        let m = Media::new(&ims, &prompt);
        assert_eq!(m.pos(4), [4; 3]);
        assert_eq!(m.pos(5), [5, 5, 5]);
        assert_eq!(m.pos(5 + 6), [5, 6, 7]); // k = 6: row 1, column 2
        // the image takes 12 cells and 4 positions: delta −8
        assert_eq!(m.delta_at(17), -8);
        assert_eq!(m.pos(17), [9; 3]);
        assert_eq!(m.pos(20), [12, 12, 12]);
        assert_eq!(m.pos(23), [12, 13, 13]);
        // the second image: 4 cells, 2 positions → delta −10
        assert_eq!(m.pos(24), [14; 3]);
        assert!(m.resumable(4) && !m.resumable(5) && !m.resumable(16) && m.resumable(17));
        assert!(m.any_in(0, 6) && !m.any_in(0, 5) && !m.any_in(17, 20) && m.any_in(17, 21));
    }
}
