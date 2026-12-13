//! amd-engine-server: the engine behind an OpenAI-compatible endpoint.
//!
//!   amd-engine-server [--host 0.0.0.0] [--port 8090] [--ctx 131072 (65536 | 262144 | 524288 | 1048576)] [--kv q8|f16] [--spec 2]
//!       [--margins 0.5,1[,m3] | --no-margins] [--shortlist 40960] [--idle-unload SECONDS]
//!       [--round-log FILE] [--suffix auto|K | --no-suffix]
//!       [--mmproj FILE | --no-mmproj] [--image-max-tokens 2116]
//!
//! `--margins` takes three numbers with `--spec 3` (TODO S2). `--suffix K` (TODO C3): a round whose last
//! K ≥ 3 tokens occurred earlier in the sequence verifies the tokens that followed instead of MTP drafts;
//! `--suffix auto` (TODO C4, the default) by region: never in thinking, from 8 matched tokens in answer
//! text, from 6 inside a tool call; `--no-suffix` = MTP drafts only.
//!
//! `--round-log FILE` (TODO B6): append one JSON line per generation round (draft source, drafts made /
//! verified / accepted, their margins, certain rejection by the draft shortlist, draft / verify / round
//! ms) to FILE.
//!
//! The model (`AMD_ENGINE_MODEL`, default the GGUF in `~/Downloads`) is opened at start for the
//! tokenizer and the chat template; it is loaded into VRAM by the first chat request, and only if the
//! card has room (the same budget check as every engine run). Nothing touches the GPU before that.

use server::api::{App, router};
use server::engine_worker::{self, Options};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

// the abliterated GSQ-RCO IQ3_XXS file (SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF; shard 2 is a
// symlink to the original GSQ-RCO shard 2, which it leaves unchanged). The original GSQ-RCO file and the
// UD-IQ4_XS file through AMD_ENGINE_MODEL (TODO V).
const DEFAULT_MODEL: &str =
    "models/qwen4-gsq/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf";

fn die(msg: String) -> ! {
    eprintln!("amd-engine-server: {msg}");
    std::process::exit(2)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let arg = |k: &str| {
        a.iter().position(|x| x == k).map(|i| {
            a.get(i + 1)
                .cloned()
                .unwrap_or_else(|| die(format!("{k} needs a value")))
        })
    };
    let parsed = |k: &str, d: &str| arg(k).unwrap_or_else(|| d.to_string());
    let mut opt = Options::serving();
    opt.ctx = match parsed("--ctx", "131072").as_str() {
        "65536" => 65536,
        "131072" => 131072,
        // tiered K/V cache (TODO T2): the K/V history in host memory, a ring of it on the card
        "262144" => 262144,
        // the model's trained context (TODO V12): the same tier, 5.8 / 11.7 GiB of K/V history in host RAM
        "524288" => 524288,
        "1048576" => 1048576,
        o => die(format!(
            "--ctx {o}: 65536, 131072, 262144, 524288 or 1048576"
        )),
    };
    opt.kv_q8 = match parsed("--kv", if opt.ctx > 65536 { "q8" } else { "f16" }).as_str() {
        "q8" => true,
        "f16" => false,
        o => die(format!("--kv {o}: q8 or f16")),
    };
    let n: usize = match parsed("--spec", "2").parse() {
        Ok(d) if d <= 3 => d,
        _ => die("--spec: 0 to 3".into()),
    };
    // margins: two gate depth 2 (default 0.5,1), three gate depth 3 (TODO S2); a count that does not
    // match the depth is ignored
    let mut margins = if n == 2 { opt.depth.margins() } else { None };
    if a.iter().any(|x| x == "--no-margins") {
        margins = None;
    } else if let Some(m) = arg("--margins") {
        let v: Vec<f32> = m.split(',').filter_map(|x| x.parse().ok()).collect();
        if !(2..=3).contains(&v.len()) {
            die(format!("--margins {m}: two or three numbers, e.g. 0.5,1"));
        }
        margins = Some(v);
    }
    opt.depth = engine::spec::Depth::from_parts(n, margins.as_deref());
    // `auto` (the default since TODO C4) needs the marker ids: resolved once the model file is open
    let suffix_arg = if a.iter().any(|x| x == "--no-suffix") {
        None
    } else {
        Some(arg("--suffix").unwrap_or_else(|| "auto".into()))
    };
    if let Some(k) = suffix_arg.as_deref().filter(|&k| k != "auto") {
        let k = k
            .parse()
            .ok()
            .filter(|&k| k >= engine::spec::suffix::KMIN)
            .unwrap_or_else(|| {
                die(format!(
                    "--suffix {k}: auto or a match length of at least 3"
                ))
            });
        opt.suffix = Some(engine::spec::suffix::SuffixPolicy::uniform(k));
    }
    opt.shortlist = parsed("--shortlist", "40960")
        .parse()
        .unwrap_or_else(|_| die("--shortlist: a number".into()));
    opt.idle = arg("--idle-unload").map(|s| {
        Duration::from_secs(
            s.parse()
                .unwrap_or_else(|_| die("--idle-unload: seconds".into())),
        )
    });
    opt.round_log = arg("--round-log").map(std::path::PathBuf::from);
    let addr = format!(
        "{}:{}",
        parsed("--host", "0.0.0.0"),
        parsed("--port", "8090")
    );

    let path = std::env::var("AMD_ENGINE_MODEL")
        .unwrap_or_else(|_| format!("{}/{DEFAULT_MODEL}", std::env::var("HOME").unwrap()));
    let w = Arc::new(
        model::Weights::open(&path).unwrap_or_else(|e| die(format!("cannot open {path}: {e}"))),
    );
    if suffix_arg.as_deref() == Some("auto") {
        let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap_or_else(|e| die(e));
        let id = |s: &str| {
            tok.token_id(s)
                .unwrap_or_else(|| die(format!("no token {s}")))
        };
        opt.suffix = Some(engine::spec::suffix::SuffixPolicy::auto([
            id("<think>"),
            id("</think>"),
            id("<tool_call>"),
            id("</tool_call>"),
        ]));
    }
    // what to print at startup: the GGUF's own name and the shard-1 file name without the split suffix
    let name = w.model.kv_str("general.name").unwrap_or("?").to_string();
    let file = std::path::Path::new(&path)
        .file_name()
        .map(|f| f.to_string_lossy().replace("-00001-of-00002.gguf", ""))
        .unwrap_or_default();
    let ctx = opt.ctx;
    let (tx, rx) = std::sync::mpsc::channel();
    let loaded = Arc::new(AtomicBool::new(false));
    let mut app =
        App::new(&w.model, opt.ctx as usize, tx, loaded.clone()).unwrap_or_else(|e| die(e));
    // vision (TODO VIS): --mmproj FILE, else an mmproj-*.gguf beside the model; --no-mmproj = text only
    let mmproj = if std::env::args().any(|a| a == "--no-mmproj") {
        None
    } else {
        arg("--mmproj").map(std::path::PathBuf::from).or_else(|| {
            let dir = std::path::Path::new(&path).parent()?;
            std::fs::read_dir(dir)
                .ok()?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .find(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("mmproj") && n.ends_with(".gguf"))
                })
        })
    };
    if let Some(p) = &mmproj {
        eprintln!("vision: {}", p.display());
    }
    app.media = server::media::Media::new(mmproj.clone());
    if let Some(n) = arg("--image-max-tokens") {
        app.media.max_tokens = n
            .parse()
            .ok()
            .filter(|&n| n >= vision::preprocess::MIN_TOKENS)
            .unwrap_or_else(|| die("--image-max-tokens: a number of at least 8".into()));
    }
    let exe = std::env::current_exe().ok();
    app.config = serde_json::json!({
        "mmproj": mmproj.as_ref().map(|p| p.display().to_string()),
        "image_max_tokens": app.media.max_tokens,
        "kv": if opt.kv_q8 { "q8_0" } else { "f16" },
        "spec_depth": opt.depth.drafts(),
        "margins": opt.depth.margins(),
        "suffix": opt.suffix.map(|p| p.min_k),
        "shortlist": opt.shortlist,
        "prefill_chunk_tokens": engine::decode::pf_max(),
        "prefill_scratch_bytes": engine::decode::Decoder::prefill_plan_bytes(opt.ctx),
        "prefill_dense_correction": std::env::var("PF_DENSE_CORRECTION").as_deref().unwrap_or("both"),
        "prefill_expert_correction": std::env::var("PF_EXPERT_CORRECTION").as_deref().unwrap_or("both"),
        "idle_unload_s": opt.idle.map(|d| d.as_secs()),
        "round_log": opt.round_log.as_ref().map(|p| p.display().to_string()),
        "binary": exe.as_ref().map(|p| p.to_string_lossy().into_owned()),
        "binary_mtime": exe
            .and_then(|p| std::fs::metadata(p).ok()?.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs()),
    });
    let (eog, special) = (app.eog.clone(), app.tok.special_ids());
    let worker = std::thread::Builder::new()
        .name("engine".into())
        .spawn(move || engine_worker::run(rx, w, eog, special, opt, loaded))
        .unwrap();

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .unwrap_or_else(|e| die(format!("cannot listen on {addr}: {e}")));
        eprintln!("amd-engine-server: listening on http://{addr}");
        eprintln!(
            "amd-engine-server: model {name} ({file}), context {ctx}; API model id \"{id}\"",
            id = server::api::MODEL_ID,
        );
        let serve = axum::serve(listener, router(Arc::new(app)));
        let mut term =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
        tokio::select! {
            r = serve => r.unwrap(),
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        }
    });
    // Dropping the runtime drops every connection: running requests are cancelled, the job channel
    // closes, and the engine thread frees the card before the process ends.
    drop(rt);
    worker.join().unwrap();
}
