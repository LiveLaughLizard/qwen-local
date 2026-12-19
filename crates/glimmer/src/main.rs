mod decode;
use gguf::Model;
use gpu::Gpu;
use serde_json::{Value, json};
use template::ChatTemplate;
use tokenizer::Tokenizer;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Chat {
    tok: Tokenizer,
    template: ChatTemplate,
    bos: u32,
    stop: Vec<u32>,
}
impl Chat {
    fn new(m: &Model) -> Result<Self> {
        let tok = Tokenizer::from_gguf(m)?;
        let bos = m.kv_u64("tokenizer.ggml.bos_token_id")? as u32;
        if tok.tokens.len() != decode::VOCAB as usize || bos as usize >= tok.tokens.len() {
            return Err("invalid vocabulary".into());
        }
        let mut stop = vec![tok.eos];
        for token in ["<|eot|>", "<|eom|>", "<|start|>"] {
            stop.push(tok.token_id(token).ok_or("missing end token")?);
        }
        Ok(Self {
            tok,
            template: ChatTemplate::from_gguf(m)?,
            bos,
            stop,
        })
    }
    fn prompt(&self, messages: &Value) -> Result<Vec<u32>> {
        let msgs = messages.as_array().ok_or("messages must be an array")?;
        if msgs.is_empty()
            || msgs.iter().any(|m| {
                !matches!(
                    m["role"].as_str(),
                    Some("system" | "developer" | "assistant" | "user")
                ) || !m["content"].is_string()
                    || !m["tool_calls"].is_null()
            })
        {
            return Err("expected text chat messages".into());
        }
        let text = self
            .template
            .glimmer_text(messages, &self.tok.tokens[self.bos as usize])?;
        let ids = self.tok.encode(&text, true);
        if ids.first() != Some(&self.bos) || self.tok.decode(&ids) != text.as_bytes() {
            return Err("tokenizer round trip failed".into());
        }
        Ok(ids)
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_else(|| "info".into());
    let path = std::env::var("AMD_ENGINE_MODEL").unwrap_or_else(|_| {
        format!(
            "{}/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
            std::env::var("HOME").unwrap_or_default()
        )
    });
    let ctx: u32 = std::env::var("CTX")
        .unwrap_or_else(|_| "32768".into())
        .parse()?;
    if !(1..=131072).contains(&ctx) {
        return Err("CTX must be 1..131072".into());
    }
    let m = Model::open(&path).map_err(|e| format!("{path}: {e}"))?;
    decode::validate(&m)?;
    let chat = Chat::new(&m)?;
    eprintln!(
        "{} | {} tensors | ctx {ctx} | KV {} MiB",
        m.kv_str("general.name")?,
        m.tensors().len(),
        decode::cache_bytes(ctx) >> 20
    );
    if mode == "serve" {
        return api::serve(chat, &m, ctx);
    }
    if !matches!(mode.as_str(), "info" | "chat") {
        return Err("usage: glimmer info | serve | chat 'prompt' [max_tokens]".into());
    }
    let prompt = args.next().unwrap_or_else(|| "What is 2 + 2?".into());
    let max: usize = args.next().unwrap_or_else(|| "128".into()).parse()?;
    let ids = chat.prompt(&json!([{"role":"user","content":prompt}]))?;
    eprintln!("{} prompt tokens", ids.len());
    if mode == "info" {
        return Ok(());
    }
    let request = Request::new(ids, max, ctx)?;
    let gpu = Gpu::new()?;
    let mut d = decode::Decoder::new(&gpu, &m, ctx)?;
    let start = std::time::Instant::now();
    let (count, _) = generate(
        &mut d,
        &chat,
        &mut Vec::new(),
        request,
        || false,
        |part| {
            use std::io::Write;
            print!("{part}");
            std::io::stdout().flush()?;
            Ok(())
        },
    )?;
    println!();
    eprintln!(
        "{count} output tokens in {:.2}s including prompt",
        start.elapsed().as_secs_f32()
    );
    Ok(())
}

mod api;
use engine::sample::{self, Mt19937, SampleParams};
struct Request {
    ids: Vec<u32>,
    max: usize,
    params: SampleParams,
    seed: u32,
}
impl Request {
    fn new(ids: Vec<u32>, max: usize, ctx: u32) -> Result<Self> {
        if ids.is_empty() || ids.len() >= ctx as usize || max == 0 {
            return Err("prompt must fit context and max_tokens must be positive".into());
        }
        Ok(Self {
            max: max.min(ctx as usize - ids.len()),
            ids,
            params: SampleParams::greedy(),
            seed: 0,
        })
    }
}

// Once a local KV ring wraps, a shorter prefix can no longer recover its
// earliest keys. Start over in that case, including after cancellation.
fn reusable(old: &[u32], new: &[u32]) -> usize {
    if old.len() > 2048 {
        return 0;
    }
    old.iter()
        .zip(new)
        .take_while(|(a, b)| a == b)
        .count()
        .min(new.len().saturating_sub(1))
}

fn generate(
    d: &mut decode::Decoder,
    chat: &Chat,
    history: &mut Vec<u32>,
    mut req: Request,
    cancelled: impl Fn() -> bool,
    mut emit: impl FnMut(&str) -> Result<()>,
) -> Result<(usize, &'static str)> {
    let mut rng = Mt19937::new(req.seed);
    let mut logits = Vec::new();
    history.truncate(reusable(history, &req.ids));
    for &token in &req.ids[history.len()..] {
        if cancelled() {
            return Err("cancelled".into());
        }
        logits = d.step(
            token,
            history.len() as u32,
            history.len() + 1 == req.ids.len(),
        )?;
        history.push(token);
    }
    let mut pending = Vec::new();
    let mut reason = "length";
    let mut count = 0;
    for i in 0..req.max {
        if cancelled() {
            return Err("cancelled".into());
        }
        req.params.rnd = rng.uniform();
        let id = sample::reference(&logits, &req.params).token;
        count += 1;
        if chat.stop.contains(&id) {
            reason = "stop";
            break;
        }
        pending.extend(chat.tok.token_bytes(id));
        // A UTF-8 codepoint can span multiple BPE tokens.
        match std::str::from_utf8(&pending) {
            Ok(s) => {
                emit(s)?;
                pending.clear();
            }
            Err(e) if e.error_len().is_some() => {
                emit(&String::from_utf8_lossy(&pending))?;
                pending.clear();
            }
            _ => {}
        }
        if i + 1 < req.max {
            logits = d.step(id, history.len() as u32, true)?;
            history.push(id);
        }
    }
    if !pending.is_empty() {
        emit(&String::from_utf8_lossy(&pending))?
    }
    Ok((count, reason))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cache_boundaries() {
        assert_eq!(decode::cache_bytes(32768), 494 << 20);
        assert_eq!(decode::cache_bytes(1024), 52 << 20);
        assert_eq!(reusable(&[1, 2, 3], &[1, 2, 4]), 2);
        assert_eq!(reusable(&[1, 2, 3], &[1, 2]), 1);
        assert_eq!(reusable(&[1; 2049], &[1; 2049]), 0);
    }
    #[test]
    fn context_limits() {
        assert!(Request::new(vec![1; 8], 1, 8).is_err());
        assert_eq!(Request::new(vec![1; 7], 20, 8).unwrap().max, 1);
    }
}
