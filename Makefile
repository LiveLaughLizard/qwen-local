# Start the server (run inside `nix-shell`, which provides make, Rust and the Vulkan loader):
#
#   make serve-256k     262144 context: K/V history ~3 GiB in host RAM
#   make serve-512k     524288 context: K/V history ~6 GiB in host RAM
#   make serve-128k     131072 context: everything on the card
#   make build          build the server and CLI
#
# Overrides: make serve-256k PORT=8091 MODEL=/path/to/shard-00001.gguf HOST=127.0.0.1
# The server has no authentication and listens on all interfaces: HOST=127.0.0.1 keeps it local. Stop it with Ctrl+C.

PORT  ?= 8090
HOST  ?= 0.0.0.0
MODEL ?=
SERVER := target/release/amd-engine-server
# the model path, when given (the server defaults to ~/models/qwen4-gsq/…IQ3_XXS-abliterated-00001-of-00002.gguf;
# the original is …GSQ-RCO-IQ3_XXS-00001-of-00002.gguf in the same folder)
RUN_ENV := $(if $(MODEL),AMD_ENGINE_MODEL=$(MODEL),)

.PHONY: help build serve serve-128k serve-256k serve-512k check-env

help:
	@sed -n '1,10p' Makefile | sed 's/^# \{0,1\}//'

build:
	cargo build --release -p server -p cli

# warns (does not stop) when the n-gram table cannot be locked in RAM or the card is not idle
check-env:
	@if [ "$$(ulimit -l)" != "unlimited" ]; then \
	  echo "warning: ulimit -l is $$(ulimit -l) KiB: the 10.7 GiB n-gram table cannot be locked in RAM;"; \
	  echo "         decode can fall to ~70 tok/s under memory pressure (log out and in after the PAM change)"; \
	fi
	@used=$$(cat /sys/class/drm/card1/device/mem_info_vram_used 2>/dev/null || echo 0); \
	if [ "$$used" -gt 3000000000 ]; then \
	  echo "warning: $$((used / 1048576)) MiB of VRAM already in use: is another server running?"; \
	fi

serve: serve-256k

serve-128k: build check-env
	exec env $(RUN_ENV) $(SERVER) --host $(HOST) --port $(PORT) --ctx 131072

serve-256k: build check-env
	exec env $(RUN_ENV) $(SERVER) --host $(HOST) --port $(PORT) --ctx 262144

serve-512k: build check-env
	exec env $(RUN_ENV) $(SERVER) --host $(HOST) --port $(PORT) --ctx 524288
