#!/usr/bin/env bash
# Separate llama.cpp backend for Glimmer's DFlash2 assistant.
set -euo pipefail
server=${LLAMA_SERVER:-"$HOME/workspace/glimmer-bench/build/bin/llama-server"}
if [[ ! -x $server ]]; then
    server=$(command -v llama-server || true)
fi
if [[ -z $server ]]; then
    echo 'Set LLAMA_SERVER to a Vulkan llama-server with Glimmer 1.5 and draft-dflash2 support. See README.md.' >&2
    exit 1
fi
if [[ ! -f $AMD_ENGINE_MODEL ]]; then bash tools/glimmer-model.sh fetch; fi
file=dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
draft="$HOME/models/$file"
sha=06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9
if [[ ! -f $draft ]]; then
    mkdir -p "$HOME/models"
    tmp=$(mktemp "$draft.XXXXXX")
    trap 'rm -f "$tmp"' EXIT
    curl -fL --retry 3 "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/$file" -o "$tmp"
    echo "$sha  $tmp" | sha256sum --check -
    mv "$tmp" "$draft"
fi
# Keep draft workspace small while the target ingests large Mage prompts.
exec "$server" -m "$AMD_ENGINE_MODEL" -md "$draft" --alias Muse-Glimmer-1.5-30B \
    --host "$HOST" --port "$PORT" --no-webui --no-warmup \
    -c 131072 -np 1 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 1024 -ub 1024 \
    --spec-draft-n-ubatch 128 \
    --spec-type draft-dflash2 --spec-draft-n-max 7 --spec-draft-p-min 0 \
    --spec-draft-ngl 99 -ctkd q8_0 -ctvd q8_0 --reasoning-effort low --temp 0 --backend-sampling
