# Muse Glimmer 1.5 on the Radeon RX 7900 XT
#   make build            Build the native Vulkan engine
#   make build-fast       Build the Vulkan DFlash2 server with prompt checkpoints
#   make fetch            Download and verify the GGUF (14.61 GiB)
#   make info             Check the model and chat template without using the GPU
#   make chat PROMPT=...  Generate one answer
#   make serve            Start the chat API on 127.0.0.1:8090
#   make serve-500k       Start with 524288 tokens, downloading the GGUF if needed
#   make serve-fast       Use llama.cpp with DFlash2 and a 128K context
#   make serve-fast-256k  Use DFlash2 with smaller batches and a 256K context
#   make test             Run CPU tests
#   make smoke            Run GPU chat and streaming tests on an idle card
#   make test-512k        Compare 512K GPU attention and batched decoding with references

MODEL ?= $(HOME)/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
export AMD_ENGINE_MODEL ?= $(MODEL)
export CTX ?= 32768
export HOST ?= 127.0.0.1
export PORT ?= 8090
export PROMPT ?= What is 2 + 2?
export MAX_TOKENS ?= 128
BIN := target/release/glimmer

.PHONY: build-fast serve-fast serve-fast-256k help build fetch info chat serve serve-temp smoke test test-512k serve-500k serve-512k
help:
	@sed -n '1,13s/^# //p' Makefile

build:
	cargo build --locked --release -p glimmer

fetch:
	bash tools/glimmer-model.sh fetch

info: build
	$(BIN) info

chat: build
	$(BIN) chat "$$PROMPT" "$$MAX_TOKENS"

build-fast:
	bash tools/glimmer/build.sh

serve-fast:
	@exec bash tools/glimmer-fast.sh

serve-fast-256k:
	@exec bash tools/glimmer-fast.sh 256k

serve-512k: serve-500k

serve-500k: build
	@exec env CTX=524288 bash tools/glimmer-model.sh serve

serve: build
	exec $(BIN) serve

serve-temp: build
	bash tools/glimmer-model.sh serve-temp

test:
	cargo test --locked -p glimmer -p tokenizer -p template --lib --bins

smoke: build
	bash tools/glimmer-smoke.sh

test-512k:
	cargo test --locked --release -p glimmer decode::tests -- --ignored --nocapture --test-threads=1
