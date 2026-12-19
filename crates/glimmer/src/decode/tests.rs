use super::*;

// Exercises the actual writer, split attention and merge without model weights.
// A nonzero value at position zero competes with four different signed values
// at the very end. The rest of the context has zero keys and zero values.
#[test]
#[ignore = "uses an idle RX 7900 XT"]
fn q8_far_end() -> Result<()> {
    let gpu = Gpu::new()?;
    let write = gpu.kernel("kv", kernels::GLIMMER_KV, 32, &[])?;
    let attention = gpu.kernel("attn", kernels::GLIMMER_ATTN, 32, &[])?;
    let merge = gpu.kernel("merge", kernels::GLIMMER_MERGE, 32, &[])?;
    let cache = gpu.buffer(Heap::Device, layer_bytes(3, MAX_CTX))?;
    let parts = gpu.buffer(Heap::Device, SCRATCH)?;
    let mut host = gpu.arena(Heap::Host, 1 << 20)?;
    let q = host.alloc(4096 * 4 * 4)?;
    let k = host.alloc(256 * 4 * 4)?;
    let v = host.alloc(256 * 4 * 4)?;
    let w = host.alloc(128 * 4)?;
    let gate = host.alloc(4096 * 4 * 4)?;
    let out = host.alloc(4096 * 4 * 4)?;
    let pos = host.alloc(4)?;
    let kv = Push(
        [q.addr, k.addr, v.addr, w.addr, w.addr, cache.addr, pos.addr],
        MAX_CTX,
        2,
    );
    let args = Push(
        [
            q.addr, gate.addr, out.addr, cache.addr, pos.addr, parts.addr,
        ],
        MAX_CTX,
        2,
    );
    // All host access happens outside the synchronous submissions.
    let values = [-2.0f32, 1., 4., -8., 16.];
    let value = |token: usize, d: usize| {
        values[token] * if d < 128 { 1. } else { -1. } * (1 + (d / 32) % 4) as f32
    };
    for (start, n) in [(0u32, 1u32), (MAX_CTX - 4, 4)] {
        let bytes = unsafe { host.buffer.bytes_mut() };
        bytes.fill(0);
        for s in [q, k, w] {
            for x in bytes[s.offset as usize..(s.offset + s.size) as usize].chunks_exact_mut(4) {
                x.copy_from_slice(&1f32.to_ne_bytes());
            }
        }
        bytes[pos.offset as usize..pos.offset as usize + 4].copy_from_slice(&start.to_ne_bytes());
        for col in 0..n as usize {
            for d in 0..256 {
                let offset = v.offset as usize + 4 * (col * 256 + d);
                bytes[offset..offset + 4]
                    .copy_from_slice(&value(col + usize::from(start > 0), d).to_ne_bytes());
            }
        }
        gpu.once(|r| {
            if start == 0 {
                r.fill(&cache, 0, cache.size, 0);
            }
            r.barrier();
            r.dispatch(&write, [34, n, 1], &kv);
            r.barrier();
            r.dispatch(&attention, [32, n, 128], &args);
            r.barrier();
            r.dispatch(&merge, [32, n, 1], &args);
            r.barrier_host();
        })?;
        // Uniform nonzero key scores, all remaining scores zero. Allow for
        // the stored half scales and Q/K RMS epsilon. sigmoid(0) = 1/2.
        let bytes = unsafe { host.buffer.bytes_mut() };
        let score = (128f64).sqrt() / 1.00001;
        for col in 0..n as usize {
            let count = 1 + col + usize::from(start > 0);
            let zeros = (start as usize + col + 1 - count) as f64;
            for d in 0..4096 {
                let idx = (d / 2048) * 128 + d % 128;
                let sum: f64 = (0..count).map(|token| value(token, idx) as f64).sum();
                let want = 0.5 * sum / (count as f64 + zeros * (-score).exp());
                let off = out.offset as usize + 4 * (col * 4096 + d);
                let got = f32::from_ne_bytes(bytes[off..off + 4].try_into().unwrap()) as f64;
                assert!(
                    (got - want).abs() < 0.002 * (1. + want.abs()),
                    "col {col} d {d}: {got} vs {want}"
                );
            }
        }
    }
    for b in [cache, parts, host.buffer] {
        gpu.free(b);
    }
    for k in [write, attention, merge] {
        gpu.destroy_kernel(k);
    }
    Ok(())
}

// Run the complete decoder with known zero-filled earlier history. Compare
// batched vs scalar prefill across the local ring and the final global tile.
#[test]
#[ignore = "requires AMD_ENGINE_MODEL and an idle RX 7900 XT"]
fn model_512k() -> Result<()> {
    let model = Model::open(std::env::var("AMD_ENGINE_MODEL")?)?;
    validate(&model)?;
    let gpu = Gpu::new()?;
    let mut d = Decoder::new(&gpu, &model, MAX_CTX)?;
    eprintln!(
        "GPU allocations {:.3} GiB; remaining budget {:.3} GiB",
        gpu::gib(gpu.held(Heap::Device).bytes),
        gpu::gib(gpu.budget(Heap::Device)?.free())
    );
    let ids = [200000, 17, 81, 293];
    let clear = |d: &Decoder| {
        gpu.once(|r| {
            for b in &d.cache {
                r.fill(b, 0, b.size, 0);
            }
            r.barrier();
        })
    };

    for pos in [0, 2047, 4094, MAX_CTX - 5] {
        clear(&d)?;
        let start = std::time::Instant::now();
        d.submit(&ids, pos)?;
        let batched = d.step(91, pos + 4, true)?;
        let elapsed = start.elapsed();
        clear(&d)?;
        for (j, id) in ids.iter().enumerate() {
            d.submit(&[*id], pos + j as u32)?;
        }
        let single = d.step(91, pos + 4, true)?;
        let diff = batched
            .iter()
            .zip(&single)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!("pos {pos}, 4+1 tokens {elapsed:?}, max logit delta {diff}");
        assert!(diff < 0.01);
    }
    assert!(d.submit(&ids, MAX_CTX - 3).is_err());
    // Exercise real chat generation after the synthetic cache is discarded.
    let chat = crate::Chat::new(&model)?;
    let prompt=chat.prompt(&serde_json::json!([{"role":"user","content":"What is the capital of France? Just give the city name."}]))?;
    let mut history = Vec::new();
    let mut text = String::new();
    let start = std::time::Instant::now();
    crate::generate(
        &mut d,
        &chat,
        &mut history,
        crate::Request::new(prompt, 12, MAX_CTX)?,
        || false,
        |part| {
            text.push_str(part);
            Ok(())
        },
    )?;
    eprintln!("{} tokens in {:?}: {text}", history.len(), start.elapsed());
    assert!(text.contains("Paris"));
    Ok(())
}

// This exercises tokenization and request limits only. Running attention
// on a real half-million-token prompt is a separate, long-running benchmark.
#[test]
#[ignore = "requires AMD_ENGINE_MODEL"]
fn prompt_512k() -> Result<()> {
    let model = Model::open(std::env::var("AMD_ENGINE_MODEL")?)?;
    let chat = crate::Chat::new(&model)?;
    let tokenize =
        |n| chat.prompt(&serde_json::json!([{"role":"user","content":" hello".repeat(n)}]));
    let overhead = tokenize(1)?.len() - 1;
    let ids = tokenize(MAX_CTX as usize - overhead - 1)?;
    eprintln!("Rendered and tokenized {} prompt tokens", ids.len());
    assert_eq!(ids.len(), MAX_CTX as usize - 1);
    assert_eq!(crate::Request::new(ids, 32, MAX_CTX)?.max, 1);
    Ok(())
}

fn log_probs(logits: &[f32]) -> Vec<f64> {
    let z = logits.iter().map(|&x| (x as f64).exp()).sum::<f64>().ln();
    logits.iter().map(|&x| x as f64 - z).collect()
}

#[test]
#[ignore = "uses the whole GPU and AMD_ENGINE_MODEL"]
fn prefill_parity() -> Result<()> {
    let m = Model::open(std::env::var("AMD_ENGINE_MODEL")?)?;
    validate(&m)?;
    let gpu = Gpu::new()?;
    let mut d = Decoder::new(&gpu, &m, MAX_CTX)?;
    let chat = crate::Chat::new(&m)?;
    let mut kl = 0.;
    let mut samples = 0;
    for (n, prompt) in [
        (
            128,
            "What is the capital of France? Answer with just the city name.",
        ),
        (
            32,
            "Write a Rust function that finds the maximum of a slice of integers.",
        ),
        (16, "List three large cities in Japan."),
    ] {
        let ids = chat.prompt(&serde_json::json!([{"role":"user","content":prompt}]))?;
        let mut run = |batch: usize| -> Result<Vec<Vec<f64>>> {
            let start = std::time::Instant::now();
            let data = &ids[..ids.len() - 1];
            let mut pos = 0;
            while pos < data.len() {
                let left = data.len() - pos;
                let size = if left >= batch {
                    batch
                } else if left >= 4 {
                    4
                } else {
                    1
                };
                d.submit(&data[pos..pos + size], pos as u32)?;
                pos += size;
            }
            eprintln!(
                "batch {batch}, {pos} tokens: {:.1} tok/s",
                pos as f64 / start.elapsed().as_secs_f64()
            );
            let mut out = Vec::new();
            for (i, token) in std::iter::once(*ids.last().unwrap())
                .chain([17, 81, 293])
                .enumerate()
            {
                out.push(log_probs(&d.step(token, (pos + i) as u32, true)?));
            }
            Ok(out)
        };
        let baseline = run(4)?;
        let fast = run(n)?;
        for (a, b) in baseline.iter().zip(&fast) {
            let delta = a.iter().zip(b).map(|(x, y)| x.exp() * (x - y)).sum::<f64>();
            eprintln!("batch {n}, KL {delta:.6}");
            kl += delta;
            samples += 1;
        }
    }
    let mean = kl / samples as f64;
    eprintln!("mean KL {mean:.6}");
    assert!(mean < 0.016);
    let start = std::time::Instant::now();
    let prompt = chat.tok.encode(&" hello".repeat(4224), false);
    for (i, batch) in prompt.chunks_exact(128).enumerate() {
        d.submit(batch, (i * 128) as u32)?;
    }
    eprintln!(
        "4224 tokens elapsed {:?}, {:.1} tok/s",
        start.elapsed(),
        4224. / start.elapsed().as_secs_f64()
    );
    d.step(91, 4224, true)?;
    Ok(())
}

// Synthetic history isolates decode cost without timing prompt processing.
#[test]
#[ignore = "requires AMD_ENGINE_MODEL and an idle GPU"]
fn decode_speed() -> Result<()> {
    let m = Model::open(std::env::var("AMD_ENGINE_MODEL")?)?;
    validate(&m)?;
    let gpu = Gpu::new()?;
    let mut d = Decoder::new(&gpu, &m, MAX_CTX)?;
    gpu.once(|r| {
        for b in &d.cache {
            r.fill(b, 0, b.size, 0);
        }
        r.barrier();
    })?;
    let chat = crate::Chat::new(&m)?;
    let mut headers = crate::tools::Headers::new(&serde_json::Value::Null, &chat.tok);
    let pos = 15540;
    for j in 0..6 {
        d.step(91, pos + j, true)?;
    }
    let start = std::time::Instant::now();
    let mut sample_time = 0.;
    let mut token = 91;
    for j in 0..40 {
        let logits = d.step(token, pos + 6 + j, true)?;
        let t = std::time::Instant::now();
        token = headers.sample(&logits, &engine::sample::SampleParams::greedy());
        sample_time += t.elapsed().as_secs_f64();
    }
    let duration = start.elapsed().as_secs_f64();
    eprintln!(
        "decode {:.2} tok/s, {:.2} ms/token incl sampling {:.2} ms",
        40. / duration,
        25. * duration,
        25. * sample_time
    );
    let start = std::time::Instant::now();
    for j in 0..16 {
        d.submit(&[91], pos + 46 + j)?;
    }
    eprintln!(
        "GPU + embedding {:.2} ms",
        start.elapsed().as_secs_f64() * 62.5
    );
    Ok(())
}

// A speculative verifier must at least run the transformer on its whole
// block. Exclude the vocabulary projection, drafting and sampling to give
// an optimistic bound for the existing batch kernels, not generation speed.
#[test]
#[ignore = "requires AMD_ENGINE_MODEL and an idle GPU"]
fn verification_cost() -> Result<()> {
    let m = Model::open(std::env::var("AMD_ENGINE_MODEL")?)?;
    validate(&m)?;
    let gpu = Gpu::new()?;
    let mut d = Decoder::new(&gpu, &m, MAX_CTX)?;
    gpu.once(|r| {
        for b in &d.cache {
            r.fill(b, 0, b.size, 0);
        }
        r.barrier();
    })?;
    for pos in [256, 15540] {
        for n in [4, 16] {
            let block = &([91u32; 16])[..n];
            for _ in 0..3 {
                d.submit(block, pos)?;
            }
            let start = std::time::Instant::now();
            for _ in 0..12 {
                d.submit(block, pos)?;
            }
            let secs = start.elapsed().as_secs_f64() / 12.;
            eprintln!(
                "pos {pos}, block {n}: {:.2} ms, ideal {:.1} tok/s, 200 tok/s needs {:.2} committed tokens per pass before overhead",
                1000. * secs,
                n as f64 / secs,
                200. * secs
            );
        }
    }
    Ok(())
}
