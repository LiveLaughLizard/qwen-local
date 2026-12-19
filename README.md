# Muse Glimmer 1.5 on the Radeon RX 7900 XT

This branch runs **Muse Glimmer 1.5 30B** on the **20 GiB Radeon RX 7900 XT** with Rust and native Vulkan compute shaders. The default Cargo target is `glimmer`. The earlier Qwen crates, research and benchmark notes remain for reference. Their performance numbers apply only to Qwen.

## Run on NixOS

With an idle GPU, start a local server using temporary storage:

```sh
nix-shell --run 'make serve-temp'
```

This downloads the [Unsloth UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/main/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf) into `/dev/shm`, verifies SHA-256 and serves until Ctrl+C. It requires at least 15.11 GiB free in shared memory. The 14.61 GiB file competes with applications for RAM and may cause swapping. Normal shutdown removes it. Every temporary launch downloads it again.

For a persistent installation, use a filesystem with at least 16 GiB free after building:

```sh
nix-shell
make build
make fetch
make info
make chat PROMPT="What is the capital of France?"
make serve
```

The default path is `~/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`. Set `AMD_ENGINE_MODEL` to a full file path to use a different location. The engine checks the architecture, dimensions, attention pattern, all 731 tensor layouts and the tokenizer. Other quantizations and multimodal projectors are unsupported.

## Chat API

The server listens on loopback and has no authentication. Use `HOST`, `PORT` and `CTX` to override the defaults of `127.0.0.1`, `8090` and `32768`.

```sh
curl -N http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Muse-Glimmer-1.5-30B","messages":[{"role":"user","content":"Write a haiku about rain."}],"stream":true,"max_tokens":80}'
```

`GET /v1/models` lists the model. Chat accepts string content and supports streaming, temperature, top_k (1–64), top_p, seed and max_tokens. Generation is greedy by default. The embedded template uses low reasoning effort and the engine selects the direct user response channel. Tool calls, separate reasoning channels, images and video are unsupported.

## Implementation and verification

- The decoder in `crates/glimmer/src/decode.rs` reuses the engine's GGUF, Q4_K matvec, upload and Vulkan command recorder. The CPU decodes one embedding row per token. The 52 dense blocks run on the GPU with Q/K normalization, gated attention, pre/post RMS norms and SwiGLU.
- Each group of four layers has three local attention layers with interleaved RoPE and a 2,048-token ring, followed by one global layer without RoPE. Keys and values use FP16. The engine checks available VRAM and reserves 1 GiB of headroom.
- The default 32K allocation used 13.89 GiB of GPU weights and 494 MiB of KV cache on the development card. Only short prompts have been exercised. The configured limit is 131,072 tokens. Long-context correctness and numerical parity with a reference implementation remain unverified.
- Prompt processing runs one token at a time. The single-request server reuses matching prefixes while all local keys are still available. A cold prompt can take several seconds.
- Run `make test` for CPU tests and `make info` for a CPU-only model check. With a local model and an idle GPU, `make smoke` checks model listing, ordinary chat and streaming chat. Save open work before testing experimental GPU kernels. A driver reset can close desktop applications.
