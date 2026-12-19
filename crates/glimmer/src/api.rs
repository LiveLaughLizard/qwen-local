//! HTTP runs on a separate thread. Only the main thread owns Vulkan objects.
use super::*;
use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response, Sse, sse::Event},
    routing::{get, post},
};
use std::{
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::mpsc;

const NAME: &str = "Muse-Glimmer-1.5-30B";
type Job = (Request, mpsc::Sender<Value>, bool);
#[derive(Clone)]
struct App {
    chat: Arc<Chat>,
    ctx: u32,
    tx: mpsc::Sender<Job>,
}

fn parse(app: &App, v: &Value) -> Result<Request> {
    if !v["response_format"].is_null() && v["response_format"]["type"] != "text" {
        return Err("only text response_format is supported".into());
    }
    if !v["stop"].is_null() && v["stop"] != json!([]) {
        return Err("custom stop sequences are unsupported".into());
    }
    let defs = tools::definitions(v)?;
    let ids = app.chat.prompt_with_tools(&v["messages"], &defs)?;
    let max = v
        .get("max_completion_tokens")
        .or_else(|| v.get("max_tokens"))
        .unwrap_or(&json!(512))
        .as_u64()
        .ok_or("invalid max_tokens")?;
    let mut req = Request::new(ids, max as usize, app.ctx)?;
    req.tools = defs;
    req.include_usage = v["stream_options"]["include_usage"] == true;
    let temp = v["temperature"].as_f64().unwrap_or(0.);
    let p = v["top_p"].as_f64().unwrap_or(0.95);
    let k = v["top_k"].as_i64().unwrap_or(64);
    if !(0.0..=2.0).contains(&temp) || !(0. < p && p <= 1.) || !(1..=64).contains(&k) {
        return Err("invalid sampling parameters".into());
    }
    req.params.temp = temp as f32;
    req.params.top_p = p as f32;
    req.params.top_k = k as i32;
    req.seed = v["seed"]
        .as_u64()
        .unwrap_or(SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos() as u64)
        as u32;
    Ok(req)
}

async fn chat(State(app): State<App>, Json(v): Json<Value>) -> Response {
    let req = match parse(&app, &v) {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error":{"message":e.to_string()}})),
            )
                .into_response();
        }
    };
    let stream = v["stream"] == true;
    let (tx, mut rx) = mpsc::channel(16);
    if app.tx.try_send((req, tx, stream)).is_err() {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    if !stream {
        return match rx.recv().await {
            Some(v) if v.get("error").is_none() => Json(v).into_response(),
            Some(v) => (StatusCode::INTERNAL_SERVER_ERROR, Json(v)).into_response(),
            None => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        };
    }
    let events = futures_util::stream::unfold(Some(rx), |state| async move {
        let mut rx = state?;
        let (s, next) = match rx.recv().await {
            Some(v) => (v.to_string(), Some(rx)),
            None => ("[DONE]".to_string(), None),
        };
        Some((
            Ok::<_, std::convert::Infallible>(Event::default().data(s)),
            next,
        ))
    });
    Sse::new(events)
        .keep_alive(axum::response::sse::KeepAlive::default())
        .into_response()
}

fn respond(
    d: &mut decode::Decoder,
    c: &Chat,
    history: &mut Vec<u32>,
    req: Request,
    tx: &mpsc::Sender<Value>,
    stream: bool,
) -> Result<()> {
    let time = SystemTime::now().duration_since(UNIX_EPOCH)?;
    let id = format!("chatcmpl-{}", time.as_nanos());
    let created = time.as_secs();
    let n = req.ids.len();
    let mut text = String::new();
    let chunk = |delta: Value, finish: Value| json!({"id":id,"created":created,"model":NAME,"object":"chat.completion.chunk","choices":[{"index":0,"delta":delta,"finish_reason":finish}]});
    if stream {
        tx.blocking_send(chunk(json!({"role":"assistant"}), Value::Null))?
    }
    let include_usage = req.include_usage;
    let cached = reusable(history, &req.ids);
    let (count, reason, mut call) = generate(
        d,
        c,
        history,
        req,
        || tx.is_closed(),
        |s| {
            if stream {
                tx.blocking_send(chunk(json!({"content":s}), Value::Null))?
            } else {
                text.push_str(s)
            }
            Ok(())
        },
    )?;
    let usage = json!({"prompt_tokens":n,"completion_tokens":count,"total_tokens":n+count,"prompt_tokens_details":{"cached_tokens":cached}});
    let mut message = json!({"role":"assistant","content":text});
    if let Some(ref mut call) = call {
        call["id"] = json!(format!("call_{}", time.as_nanos()));
        if stream {
            call["index"] = json!(0);
            tx.blocking_send(chunk(json!({"tool_calls":[call]}), Value::Null))?;
        } else {
            if text.is_empty() {
                message["content"] = Value::Null;
            }
            message["tool_calls"] = json!([call]);
        }
    }
    if stream {
        tx.blocking_send(chunk(json!({}), json!(reason)))?;
        if include_usage {
            tx.blocking_send(json!({"id":id,"created":created,"model":NAME,"object":"chat.completion.chunk","choices":[],"usage":usage}))?;
        }
    } else {
        tx.blocking_send(
            json!({"id":id,"created":created,"model":NAME,"object":"chat.completion",
            "choices":[{"index":0,"message":message,"finish_reason":reason}],"usage":usage}),
        )?;
    }
    Ok(())
}

pub fn serve(c: Chat, m: &Model, ctx: u32) -> Result<()> {
    let addr = format!(
        "{}:{}",
        std::env::var("HOST").unwrap_or_else(|_| "127.0.0.1".into()),
        std::env::var("PORT").unwrap_or_else(|_| "8090".into())
    );
    let listener = std::net::TcpListener::bind(&addr)?;
    listener.set_nonblocking(true)?;
    let c = Arc::new(c);
    let (tx, mut rx) = mpsc::channel(2);
    let models = move || async move {
        Json(
            json!({"object":"list","data":[{"id":NAME,"object":"model","owned_by":"local","context_length":ctx}]}),
        )
    };
    let app = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        // Long text prompts can exceed Axum's default 2 MiB JSON limit.
        .layer(axum::extract::DefaultBodyLimit::max(16 << 20))
        .with_state(App {
            chat: c.clone(),
            ctx,
            tx,
        });
    let gpu = Gpu::new()?;
    let mut d = decode::Decoder::new(&gpu, m, ctx)?;
    let http = std::thread::spawn(move || -> std::io::Result<()> {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(async {
                let listener = tokio::net::TcpListener::from_std(listener)?;
                eprintln!("Listening on {addr}");
                axum::serve(listener, app).await
            })
    });
    let mut history = Vec::new();
    while let Some((req, tx, stream)) = rx.blocking_recv() {
        if let Err(e) = respond(&mut d, &c, &mut history, req, &tx, stream) {
            history.clear();
            let _ = tx.blocking_send(json!({"error":{"message":e.to_string()}}));
        }
    }
    http.join().map_err(|_| "HTTP thread panicked")??;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires AMD_ENGINE_MODEL, CPU only"]
    fn mage_request_and_history() -> Result<()> {
        let m = Model::open(std::env::var("AMD_ENGINE_MODEL")?)?;
        let (tx, _) = mpsc::channel(1);
        let app = App {
            chat: Arc::new(Chat::new(&m)?),
            ctx: 524288,
            tx,
        };
        let mut v = json!({
            "messages":[{"role":"system","content":"You are Mage."},{"role":"user","content":"tell me what's good"}],
            "stream":true,"stream_options":{"include_usage":true},
            "tools":[{"type":"function","function":{"name":"read","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]
        });
        let req = parse(&app, &v)?;
        let decode = |req: &Request| String::from_utf8(app.chat.tok.decode(&req.ids)).unwrap();
        assert!(req.include_usage);
        let text = decode(&req);
        assert!(text.contains("Read a file"));
        assert!(text.ends_with("<|start|>assistant"));
        v["messages"].as_array_mut().unwrap().extend([
            json!({"role":"assistant","content":null,"tool_calls":[{"id":"call_123","type":"function","function":{"name":"read","arguments":r#"{"path":"note.txt"}"#}}]}),
            json!({"role":"tool","tool_call_id":"call_123","content":"sample result"})
        ]);
        let text = decode(&parse(&app, &v)?);
        assert!(text.contains(r#"<atem:parameter name="path">note.txt</atem:parameter>"#));
        assert!(text.contains("<|start|>tool read<|message|>"));
        assert!(text.contains("sample result"));
        v["tools"] = json!([]);
        assert!(decode(&parse(&app, &v)?).ends_with(" to=user<|message|>"));
        Ok(())
    }
}
