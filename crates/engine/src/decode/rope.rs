//! M-RoPE positions of image prompts (TODO VIS, research/01 §13).
//!
//! An image of `nx × ny` merged tokens takes `nx · ny` cells but advances the rotation position by
//! `max(nx, ny)` only, and its tokens rotate by (t, y, x) = (p0, p0 + row, p0 + col) instead of (p, p, p).
//! The decoder keeps a small BAR table that `attn_prep.comp` reads: the explicit (t, y, x) of a range of
//! cells, and `delta` for every cell outside it, which is then text at `cell + delta`. Without images
//! the table is empty and delta 0: every position is the cell, bit for bit as before.

use super::*;

/// Token word of a prefill chunk that stands for row `k` of the chunk's image embeddings.
pub const IMG_TOKEN: u32 = 0x8000_0000;
/// Cells the table can hold: a prefill chunk and the 3 cells before it (a 4-cell indexer block is
/// rotated to the position of its first cell, which may lie in the chunk before).
pub const ROPE_MAX: usize = PF_MAX as usize + 3;
pub(super) const ROPE_BYTES: u64 = 4 * (3 + 3 * ROPE_MAX as u64);

impl Decoder<'_> {
    /// Sets the rotation positions: cells `base .. base + table.len()` rotate by `table`, every other cell
    /// `c` by `(c + delta) × 3`. Call between steps (the GPU must be idle), before the commands that
    /// should see it; it holds until the next call.
    pub fn set_rope(&mut self, delta: i32, base: u32, table: &[[u32; 3]]) {
        assert!(
            table.len() <= ROPE_MAX,
            "{} cells in the rope table",
            table.len()
        );
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let b = unsafe { self.rope.bytes_mut() };
        let mut put = |i: usize, v: u32| b[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        put(0, delta as u32);
        put(1, base);
        put(2, table.len() as u32);
        for (j, p) in table.iter().enumerate() {
            for (a, &v) in p.iter().enumerate() {
                put(3 + 3 * j + a, v);
            }
        }
    }
}
