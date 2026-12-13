//! Feeding the prompt (TODO 7.1, 7.7; images TODO VIS): prefill chunks, quiet windows and quiet steps.

use super::*;

/// The PLE row of token `cur` after `seq` (image tokens hash as the image token).
pub(super) fn ple_row(w: &model::Weights, seq: &[u32], cur: u32) -> Vec<f32> {
    let n = seq.len();
    let prev = [
        n.checked_sub(1).map(|i| model_id(seq[i])),
        n.checked_sub(2).map(|i| model_id(seq[i])),
    ];
    model::ple::embedding(w, &model::ple::rows(&w.cfg, model_id(cur), prev))
}

/// Decodes `prompt[start .. np - 1]` (the last token is the first step of the generation). `false` =
/// cancelled: `sess` then holds what was fed.
#[allow(clippy::too_many_arguments)]
pub(super) fn feed(
    w: &model::Weights,
    dec: &mut Decoder,
    sess: &mut Session,
    st: &mut Stats,
    prompt: &[u32],
    media: &Media,
    start: usize,
    spec: bool,
    cfg: &Config,
    gone: &dyn Fn() -> bool,
) -> Result<bool> {
    let np = prompt.len();
    let ple = |seq: &[u32], cur: u32| ple_row(w, seq, cur);
    // No prediction is read from a prompt token but the last: no LM head, no sampler. Whole groups of
    // MAX_COLS tokens go through one quiet window (TODO 7.1: every weight read once per group, columns
    // bit-identical to steps); the rest, and always the last of them, through quiet steps, which leave
    // the state committed and the MTP cache level with the sequence for the checkpoint below.
    let mut pos = start;
    let mut last_ck = start;
    // The chunk at `pos`: everything up to the last prompt token, at most PF_MAX. About 74 ms of a chunk
    // do not depend on its size (expert and dense weight decode, TODO 7.7), so few large chunks beat many
    // small, and below CHUNK_MIN tokens the quiet windows are cheaper (≈ 2.3 ms per token).
    const CHUNK_MIN: usize = 40;
    let chunk_at = |pos: usize| (np - 1).saturating_sub(pos).min(pf_max() as usize);
    let gather = |pos: usize, n: usize| -> Vec<f32> {
        (pos..pos + n)
            .into_par_iter()
            .flat_map_iter(|i| ple(&prompt[..i], prompt[i]))
            .collect()
    };
    // PLE rows of the next chunk, gathered on the host while the GPU runs the current one
    let mut ahead: Option<(usize, usize, Vec<f32>)> = None;
    while pos < np - 1 {
        if gone() {
            // Each completed iteration leaves the decoder at pos. Keep the next
            // token too, as parking a speculative window can need it for catch-up.
            sess.seq.extend_from_slice(&prompt[..=pos]);
            sess.fed = pos;
            sess.spec = spec;
            sess.np = pos + 1;
            return Ok(false);
        }
        // Prefill chunks first (TODO 7.1), of any size (7.7). A chunk with MTP cells needs the hidden
        // row of the position before it: after a window (a resumed sequence) one quiet step comes first.
        let left = np - 1 - pos;
        let chunk = chunk_at(pos);
        // image tokens have no other way in: their chunk is taken at any size
        let img = media.any_in(pos, pos + chunk);
        let want_chunk = cfg.prefill
            && (chunk >= CHUNK_MIN || img)
            && dec.prefill_fits(pos as u32, chunk as u32);
        if want_chunk && (!spec || dec.prefill_ready(pos as u32)) {
            let ples = match ahead.take() {
                Some((p, n, v)) if p == pos && n == chunk => v,
                _ => gather(pos, chunk),
            };
            let next = (pos + chunk, chunk_at(pos + chunk));
            media.set_rope(dec, pos, pos + chunk);
            let (words, rows) = if img {
                media.chunk(prompt, pos, pos + chunk)
            } else {
                (prompt[pos..pos + chunk].to_vec(), Vec::new())
            };
            let (r, v) = std::thread::scope(|s| {
                let h = (next.1 >= CHUNK_MIN).then(|| s.spawn(|| gather(next.0, next.1)));
                let r = dec.prefill(&words, pos as u32, &ples, &rows, spec);
                (r, h.map(|h| h.join().unwrap()))
            });
            r?;
            ahead = v.map(|v| (next.0, next.1, v));
            pos += chunk;
            if cfg.ckpt_every > 0 && pos < np - 1 && pos - last_ck >= cfg.ckpt_every {
                checkpoint(dec, st, pos, None, np - 1)?;
                last_ck = pos;
            }
            continue;
        }
        let cols = if cfg.prompt_window && !want_chunk && left > MAX_COLS {
            MAX_COLS
        } else {
            1
        };
        assert!(
            !media.any_in(pos, pos + cols),
            "image token outside a prefill chunk at {pos}"
        );
        media.set_rope(dec, pos, pos + cols);
        if spec {
            dec.draft(prompt[pos], pos as u32, 0)?;
        }
        if cfg.prompt_window && !want_chunk && left > MAX_COLS {
            let mut ples = Vec::with_capacity(MAX_COLS * 2048);
            for i in pos..pos + MAX_COLS {
                ples.extend(ple(&prompt[..i], prompt[i]));
            }
            dec.window_quiet(&prompt[pos..pos + MAX_COLS], pos as u32, &ples)?;
            dec.accept(MAX_COLS as u32);
            pos += MAX_COLS;
        } else {
            dec.step_quiet(prompt[pos], pos as u32, &ple(&prompt[..pos], prompt[pos]))?;
            pos += 1;
        }
        if cfg.ckpt_every > 0 && pos < np - 1 && pos - last_ck >= cfg.ckpt_every {
            checkpoint(dec, st, pos, spec.then(|| prompt[pos]), np - 1)?;
            last_ck = pos;
        }
    }
    Ok(true)
}
