# Muse Glimmer 1.5 on the Radeon RX 7900 XT

This branch runs **Muse Glimmer 1.5 30B** on the **20 GiB Radeon RX 7900 XT** with Rust and native Vulkan compute shaders. The default Cargo target is `glimmer`. The earlier Qwen crates, research and benchmark notes remain for reference. Their performance numbers apply only to Qwen.

## Run on NixOS

```sh
nix-shell
make serve-500k
```

This builds Glimmer and starts the API on `127.0.0.1:8090` with 524,288 tokens of context. Stop it with Ctrl+C.

The server reuses `~/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`. If missing, it downloads the [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/main/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf) and verifies SHA-256. With less than 15.11 GiB of disk space available, it uses `/dev/shm` for that session. This consumes 14.61 GiB of shared memory and requires a fresh download on the next launch. To reuse an existing file elsewhere, run `make serve-500k MODEL=/path/to/model.gguf`.

## Faster generation with DFlash2

See [RX 7900 XT speed measurements](bench/GLIMMER-SPEED.md) for draft settings, workload differences and a repeatable local benchmark.

Run `make serve-fast` for a separate Vulkan llama.cpp server with a 131,072-token context. Stop any existing model server first. The native `make serve-500k` target remains available for longer sessions. Both use the same model ID and loopback port. Switching servers discards the prompt cache.

The fast target uses the same main GGUF, adds the [Glimmer 1.5 Q4_K_M assistant](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/main/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf) (1.75 GiB, downloaded and checked on first use), and uses seven DFlash2 proposals per round for new text. It sets greedy sampling and low reasoning effort by default. Speed depends on how many proposals the main model accepts. Reasoning tokens count toward the generation rate and output limit.

Use `make serve-fast-256k` for 262,144 tokens with DFlash2. It reduces the prompt batch to 128 and the draft microbatch to 32. This slows prompt processing and left about 745 MiB of VRAM free during a short test on the XT. Stop other GPU workloads first. The test verified allocation and short replies only.

The default fast server processes prompts in batches of up to 1,024 tokens, keeps the draft microbatch at 128 and enables GPU sampling. This uses more VRAM than the original 128-token prompt batch. The local build also checks for a matching 32-token sequence earlier in the prompt or conversation. When it finds one with enough following text, it proposes up to 127 tokens from that span. The main model verifies them before sending them to the client. It can also infer a repeated short replacement from earlier changes. After a single small edit it can resume copying with six matching tokens if the preceding text also matches. This helps when returning a whole file with sparse changes or renaming a field in many places.

Build the patched server once for prompt reuse, faster file edits and minimal effort. The build reads commit `b344b48b1fd6c54eaaf976d1743f7f0459e5d196` from `~/llama.cpp-qwen4`. Set `LLAMA_SRC` to use another local llama.cpp checkout containing that commit. The build exports a clean copy under `target/glimmer-fast` and leaves your checkout untouched.

```sh
nix-shell
make build-fast
make serve-fast
```

Run `make build-fast` again after changing patches. The launcher prefers this build, then `~/workspace/glimmer-bench/build/bin/llama-server`, then `llama-server` on PATH. Set `LLAMA_SERVER` to override the selection. External builds need Vulkan, Glimmer and draft-dflash2 support and use their own checkpoint defaults.

### Faster first replies in Mage

The fast launcher keeps recently used conversation states in the server’s RAM cache. Switching back to a chat can save seconds when conversations share most of their project instructions. Saved states can be evicted and disappear on restart. Run `python3 tools/glimmer/test-switch.py` to check reuse with two synthetic chats. Add `--rewind` to simulate a repeated tool request with a large shared prefix. The server also saves longer states when the next request is at least 1,024 tokens shorter, which may evict other chats sooner.

After building and starting the local fast server, use Mage’s `/effort` picker and select **minimal**, or use `-e minimal` on the Mage command line. On the OpenAI chat endpoint, send `"reasoning_effort": "minimal"`. This opts into an experimental reasoning strength of 2. The regular **low** setting uses 8 and remains the default. More difficult work may benefit from a higher setting. Glimmer has no native off mode, so the local build maps `none` and `off` to low.

To verify the effort settings without running inference, use `python3 tools/glimmer/test-effort.py`. To compare visible output with total generation, run `python3 tools/glimmer-speed.py --visible --complete 8192 --effort minimal`. To measure first visible text and check short answers, run `python3 tools/glimmer-speed.py --stream --effort minimal --checks --python-checks` on an idle server. This replaces the cached conversation. For a simulated tool exchange, use `python3 tools/glimmer/test-tools.py --effort minimal`. It supplies synthetic file contents and never executes the tool. Run `python3 tools/glimmer/test-write.py --plain` to compare simulated writes with and without Mage’s line numbers. The model sees the original read result. The server uses a copy without line numbers to propose longer spans for verification. For requests like `rename old_name to new_name`, it also tries a second copy with repeated identifiers replaced. Both copies are speculative. The model still verifies each output token. Run `python3 tools/glimmer/test-write.py --edits` to check the exact tool arguments.

## Native server context

The limit includes the rendered template, conversation and generated tokens. The API reports the active limit in `GET /v1/models`, accepts JSON bodies up to 16 MiB and clamps generation to the remaining tokens.


| Configured context | Global cache | Total KV memory |
|---|---|---:|
| 32,768 (default) | FP16 | 513 MiB |
| 131,072 | FP16 | 1,761 MiB |
| 262,144 | Q8_0 | 1,865 MiB |
| 524,288 | Q8_0 | 3,633 MiB |

On the RX 7900 XT, the 524,288-token configuration requires about 17.52 GiB of device buffers including 13.89 GiB of weights and 80 MiB of scratch space. Available memory varies with desktop use.

Above 131,072 tokens the 13 global layers store signed 8-bit keys and values with a half-precision scale per 32 elements. The scales are grouped at the start of each 544-byte token record. Attention splits the history into 4,096-token tiles and combines the partial softmax results in FP32. The 39 local layers keep FP16 rings with 511 extra slots to support batched writes and reuse shared prefixes when a client rewrites up to 512 trailing tokens.

Prompt processing uses Vulkan cooperative matrices with FP16 inputs and FP32 accumulation. It batches up to 128 tokens through 64K, 32 through 256K and 16 through 512K to bound attention scratch space. The four-token and single-token paths handle short tails. Only the last prompt token needs a vocabulary projection. The server can reuse the prior request's in-memory prefix when the local rings still contain the required keys. Restarting the process discards the cache. A fresh 512K prompt can take hours to ingest. The context setting allocates capacity immediately.

## Native chat API

The server listens on loopback and has no authentication. Use `HOST`, `PORT` and `CTX` to override the defaults of `127.0.0.1`, `8090` and `32768`.

```sh
curl -N http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Muse-Glimmer-1.5-30B","messages":[{"role":"user","content":"Write a haiku about rain."}],"stream":true,"max_tokens":80}'
```

`GET /v1/models` lists the model. Chat accepts string content and supports streaming, temperature, top_k (1–64), top_p, seed and max_tokens. Generation is greedy by default. The embedded template uses low reasoning effort. With OpenAI function tools, Glimmer can answer directly or return one function call per completion. The client executes the tool and sends its result back with the matching `tool_call_id`. Streaming supports `stream_options.include_usage`. The server accepts `tool_choice` values `auto` and `none`. Forced tools, custom stop sequences, structured output, images and video are unsupported.

## Native implementation and verification

- The decoder in `crates/glimmer/src/decode.rs` reuses the engine's GGUF, Q4_K matvec, upload and Vulkan command recorder. The CPU decodes one embedding row per token. The 52 dense blocks run on the GPU with Q/K normalization, gated attention, pre/post RMS norms and SwiGLU.
- Each group of four layers has three local attention layers with interleaved RoPE and a 2,048-token ring, followed by one global layer without RoPE. The engine checks available VRAM and reserves 1 GiB of headroom.
- The engine places each layer's KV in a separate allocation of at most 272 MiB. Run `make info CTX=524288` to inspect the plan without allocating VRAM.
- With a local GGUF and an idle card, `make test-512k` checks tokenization, the Q8_0 writer and split attention against a calculated result, compares batched and scalar logits through the final position using zero-filled prior history, and runs a short real chat. This checks addressing and capacity. Full-length natural-text retrieval and accuracy relative to FP16 remain unmeasured.
- To measure output speed on an idle GPU, set `AMD_ENGINE_MODEL` and run `cargo test --release -p glimmer decode_speed -- --ignored --nocapture`. This measures 40 greedy predictions after warmup with a synthetic zero-filled history at position 15,540 and a 524,288-token cache.
- With the server stopped, run `cargo test --release -p glimmer prefill_parity -- --ignored --nocapture` with `AMD_ENGINE_MODEL` set to measure prompt processing and compare next-token distributions against four-token decoding. The comparison covers 12 positions on three short prompts.
- Run `make test` for CPU tests and `make info` for a CPU-only model check. With a local model and an idle GPU, `make smoke` checks model listing, ordinary chat and streaming chat. Save open work before testing experimental GPU kernels. A driver reset can close desktop applications.

### Mage

Use the OpenAI-compatible provider with base URL `http://127.0.0.1:8090/v1` and model ID `Muse-Glimmer-1.5-30B`. Mage includes tool descriptions on ordinary chat requests. The server logs prompt length, cached tokens, prompt processing speed and decode steps per second. Decode timing excludes the first prediction, which comes from prompt processing. It includes internal reasoning and tool-call tokens. With the read and list tools enabled, a cold 5,214-token Mage prompt took 17.3 seconds to process on the development machine. Three follow-up prompts each took under a second to process using cached history. These times exclude output generation. More tools or competing GPU workloads can increase latency. Glimmer uses the GGUF template for tool schemas, assistant calls and tool results, and streams the function name and JSON arguments after the call is complete. Tool permissions and execution remain with Mage.

For an offline check of Mage request rendering and tool-result replay, set `AMD_ENGINE_MODEL` to the local GGUF and run `cargo test --release -p glimmer mage_request_and_history -- --ignored`.
