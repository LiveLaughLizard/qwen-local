# Muse Glimmer 1.5 on the Radeon RX 7900 XT

This branch runs **Muse Glimmer 1.5 30B** on the **20 GiB Radeon RX 7900 XT** with Rust and native Vulkan compute shaders. The default Cargo target is `glimmer`. The earlier Qwen crates, research and benchmark notes remain for reference. Their performance numbers apply only to Qwen.

## Run on NixOS

```sh
nix-shell
make serve-500k
```

This builds Glimmer and starts the API on `127.0.0.1:8090` with 524,288 tokens of context. Stop it with Ctrl+C.

The server reuses `~/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`. If missing, it downloads the [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/main/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf) and verifies SHA-256. With less than 15.11 GiB of disk space available, it uses `/dev/shm` for that session. This consumes 14.61 GiB of shared memory and requires a fresh download on the next launch. To reuse an existing file elsewhere, run `make serve-500k MODEL=/path/to/model.gguf`.

## Context

The limit includes the rendered template, conversation and generated tokens. The API reports the active limit in `GET /v1/models`, accepts JSON bodies up to 16 MiB and clamps generation to the remaining tokens.


| Configured context | Global cache | Total KV memory |
|---|---|---:|
| 32,768 (default) | FP16 | 494 MiB |
| 131,072 | FP16 | 1,742 MiB |
| 262,144 | Q8_0 | 1,846 MiB |
| 524,288 | Q8_0 | 3,614 MiB |

On the RX 7900 XT, the 524,288-token configuration allocated 17.433 GiB of device buffers including 13.89 GiB of weights and 12 MiB of scratch space. Vulkan reported 1.419 GiB of remaining budget during this run. Available memory varies with desktop use.

Above 131,072 tokens the 13 global layers store signed 8-bit keys and values with a half-precision scale per 32 elements. The scales are grouped at the start of each 544-byte token record. Attention splits the history into 4,096-token tiles and combines the partial softmax results in FP32. The 39 local layers keep FP16 rings with three extra slots so a four-token batch can write its keys and values before the first query reads its window.

Prompt processing uses batches of four and skips the vocabulary projection on full batches. The server can reuse the prior request's in-memory prefix when the local rings still contain the required keys. Restarting the process discards the cache. A fresh 512K prompt can take hours to ingest. The context setting allocates capacity immediately.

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
- Each group of four layers has three local attention layers with interleaved RoPE and a 2,048-token ring, followed by one global layer without RoPE. The engine checks available VRAM and reserves 1 GiB of headroom.
- The engine places each layer's KV in a separate allocation of at most 272 MiB. Run `make info CTX=524288` to inspect the plan without allocating VRAM.
- With a local GGUF and an idle card, `make test-512k` checks tokenization, the Q8_0 writer and split attention against a calculated result, compares batched and scalar logits through the final position using zero-filled prior history, and runs a short real chat. This checks addressing and capacity. Full-length natural-text retrieval and accuracy relative to FP16 remain unmeasured.
- Run `make test` for CPU tests and `make info` for a CPU-only model check. With a local model and an idle GPU, `make smoke` checks model listing, ordinary chat and streaming chat. Save open work before testing experimental GPU kernels. A driver reset can close desktop applications.
