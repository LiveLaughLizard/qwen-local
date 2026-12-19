# Muse Glimmer 1.5 on the Radeon RX 7900 XT
#   make build            Build the native Vulkan engine
#   make fetch            Download and verify the GGUF (14.61 GiB)
#   make info             Check the model and chat template without using the GPU
#   make chat PROMPT=...  Generate one answer
#   make serve            Start the chat API on 127.0.0.1:8090
#   make serve-temp       Download into /dev/shm for this session only
#   make test             Run CPU tests
#   make smoke            Run GPU chat and streaming tests on an idle card

MODEL ?= $(HOME)/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
export AMD_ENGINE_MODEL ?= $(MODEL)
export CTX ?= 32768
export HOST ?= 127.0.0.1
export PORT ?= 8090
export PROMPT ?= What is 2 + 2?
export MAX_TOKENS ?= 128
BIN := target/release/glimmer

.PHONY: help build fetch info chat serve serve-temp smoke test
help:
	@sed -n '1,9s/^# //p' Makefile

build:
	cargo build --locked --release -p glimmer

fetch:
	bash tools/glimmer-model.sh fetch

info: build
	$(BIN) info

chat: build
	$(BIN) chat "$$PROMPT" "$$MAX_TOKENS"

serve: build
	exec $(BIN) serve

serve-temp: build
	bash tools/glimmer-model.sh serve-temp

test:
	cargo test --locked -p glimmer -p tokenizer -p template --lib --bins

smoke: build
	bash tools/glimmer-smoke.sh
