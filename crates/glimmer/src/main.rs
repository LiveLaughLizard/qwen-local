mod decode;
mod tools;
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
        self.prompt_with_tools(messages, &Value::Null)
    }
    fn prompt_with_tools(&self, messages: &Value, defs: &Value) -> Result<Vec<u32>> {
        let messages = template::normalize_messages(messages);
        let msgs = messages.as_array().ok_or("messages must be an array")?;
        if msgs.is_empty()
            || msgs.iter().any(|m| {
                !matches!(
                    m["role"].as_str(),
                    Some("system" | "developer" | "assistant" | "user" | "tool")
                ) || !m["content"].is_string()
            })
        {
            return Err("expected text chat messages".into());
        }
        let text =
            self.template
                .glimmer_text(&messages, &self.tok.tokens[self.bos as usize], defs)?;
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
    if !(1..=decode::MAX_CTX).contains(&ctx) {
        return Err("CTX must be 1..524288".into());
    }
    let m = Model::open(&path).map_err(|e| format!("{path}: {e}"))?;
    decode::validate(&m)?;
    let chat = Chat::new(&m)?;
    eprintln!(
        "{} | {} tensors | ctx {ctx} | KV {} MiB | global {}",
        m.kv_str("general.name")?,
        m.tensors().len(),
        decode::cache_bytes(ctx) >> 20,
        if decode::q8(ctx) { "Q8_0" } else { "FP16" }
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
    let (count, _, _) = generate(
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
use engine::sample::{Mt19937, SampleParams};
struct Request {
    ids: Vec<u32>,
    max: usize,
    params: SampleParams,
    seed: u32,
    tools: Value,
    include_usage: bool,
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
            tools: Value::Null,
            include_usage: false,
        })
    }
}

// After wrap we can resume only if the earliest key of the next
// attention window still exists. Leave one token to regenerate logits.
fn reusable(old: &[u32], new: &[u32]) -> usize {
    let common = old
        .iter()
        .zip(new)
        .take_while(|(a, b)| a == b)
        .count()
        .min(new.len().saturating_sub(1));
    if old.len() < 2048 + decode::REWIND || old.len() - common <= decode::REWIND {
        common
    } else {
        0
    }
}

fn generate(
    d: &mut decode::Decoder,
    chat: &Chat,
    history: &mut Vec<u32>,
    mut req: Request,
    cancelled: impl Fn() -> bool,
    mut emit: impl FnMut(&str) -> Result<()>,
) -> Result<(usize, &'static str, Option<Value>)> {
    let mut rng = Mt19937::new(req.seed);
    let mut logits = Vec::new();
    let started = std::time::Instant::now();
    history.truncate(reusable(history, &req.ids));
    let cached = history.len();
    let mut progress = started;
    eprintln!("prompt: {} tokens, {cached} cached", req.ids.len());
    while history.len() < req.ids.len() {
        if cancelled() {
            return Err("cancelled".into());
        }
        let pos = history.len();
        let rest = &req.ids[pos..];
        if progress.elapsed().as_secs() >= 5 {
            eprintln!(
                "prefill: {pos}/{} tokens, {:.1} tok/s",
                req.ids.len(),
                (pos - cached) as f64 / started.elapsed().as_secs_f64()
            );
            progress = std::time::Instant::now();
        }
        let batch = decode::batch_for(pos, rest.len());
        if batch > 1 {
            d.submit(&rest[..batch], pos as u32)?;
            history.extend_from_slice(&rest[..batch]);
        } else {
            logits = d.step(rest[0], pos as u32, rest.len() == 1)?;
            history.push(rest[0]);
        }
    }
    let secs = started.elapsed().as_secs_f64();
    eprintln!(
        "prefill: {} new tokens in {secs:.2}s ({:.1} tok/s)",
        history.len() - cached,
        (history.len() - cached) as f64 / secs
    );
    let message = chat.tok.token_id("<|message|>");
    let mut headers = tools::Headers::new(&req.tools, &chat.tok);
    let mut reply = tools::Reply::new(req.tools);
    let mut forced = std::collections::VecDeque::new();
    let mut pending = Vec::new();
    let mut reason = "length";
    let mut count = 0;
    let decoding = std::time::Instant::now();
    for i in 0..req.max {
        if cancelled() {
            return Err("cancelled".into());
        }
        let id = forced.pop_front().unwrap_or_else(|| {
            req.params.rnd = rng.uniform();
            headers.sample(&logits, &req.params)
        });
        count += 1;
        if chat.stop.contains(&id) || Some(id) == message {
            if !pending.is_empty() {
                reply.text(&String::from_utf8_lossy(&pending), &mut emit)?;
                pending.clear();
            }
            if reply.control(&chat.tok.tokens[id as usize])? {
                reason = if reply.call.is_some() {
                    "tool_calls"
                } else {
                    "stop"
                };
                break;
            }
            if chat.tok.tokens[id as usize] == "<|eom|>" {
                forced.extend(chat.tok.encode("<|start|>assistant", true));
                headers.restart();
            }
            if Some(id) == message
                && let Some(prefix) = reply.invocation_prefix()
            {
                forced.extend(chat.tok.encode(&prefix, true));
            }
        } else {
            pending.extend(chat.tok.token_bytes(id));
            match std::str::from_utf8(&pending) {
                Ok(s) => {
                    reply.text(s, &mut emit)?;
                    pending.clear();
                }
                Err(e) if e.error_len().is_some() => {
                    reply.text(&String::from_utf8_lossy(&pending), &mut emit)?;
                    pending.clear();
                }
                _ => {}
            }
        }
        if i + 1 < req.max {
            logits = d.step(id, history.len() as u32, true)?;
            history.push(id);
        }
    }
    if !pending.is_empty() {
        emit(&String::from_utf8_lossy(&pending))?
    }
    // The last prompt token provided the first set of logits.
    if count > 1 {
        let seconds = decoding.elapsed().as_secs_f64();
        eprintln!(
            "decode: {} steps in {seconds:.2}s ({:.1} tok/s)",
            count - 1,
            (count - 1) as f64 / seconds
        );
    }
    Ok((count, reason, reply.call))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cache_boundaries() {
        assert_eq!(decode::cache_bytes(32768), (494 << 20) + 39 * 511 * 1024);
        assert_eq!(decode::cache_bytes(1024), 52 << 20);
        assert_eq!(reusable(&[1, 2, 3], &[1, 2, 4]), 2);
        assert_eq!(reusable(&[1, 2, 3], &[1, 2]), 1);
        assert_eq!(reusable(&[1; 4096], &[1; 4096]), 4095);
        assert_eq!(reusable(&[1; 4096], &[1; 4000]), 3999);
        assert_eq!(reusable(&[1; 4096], &[1; 3584]), 0);
        assert_eq!(decode::cache_bytes(524288), (3614 << 20) + 39 * 511 * 1024);
        assert!(!decode::q8(131072));
        assert!(decode::q8(131073));
    }
    #[test]
    fn context_limits() {
        assert!(Request::new(vec![1; 8], 1, 8).is_err());
        assert_eq!(Request::new(vec![1; 7], 20, 8).unwrap().max, 1);
    }
}
