#!/usr/bin/env bash
# Separate llama.cpp backend for Glimmer's DFlash2 assistant.
set -euo pipefail
case ${1:-128k} in
    128k) batches=(-c 131072 -b 1024 -ub 1024 --spec-draft-n-ubatch 128) ;;
    256k) batches=(-c 262144 -b 128 -ub 128 --spec-draft-n-ubatch 32) ;;
    *) echo "Expected 128k or 256k" >&2; exit 2 ;;
esac
options=()
spec=draft-dflash2
if [[ -n ${LLAMA_SERVER:-} ]]; then
    server=$LLAMA_SERVER
elif [[ -x target/glimmer-fast/bin/llama-server ]]; then
    server=target/glimmer-fast/bin/llama-server
    # llama.cpp requires distance > min-step. Space full batches by 2,048 tokens.
    # With one slot, consider the RAM cache when switching between Mage
    # conversations that share most of their instructions and tool schemas.
    options=(--checkpoint-min-step 2047 --slot-prompt-similarity 0.90)
    # On long matches, let the target verify a copied span in one batch.
    # Fall back to seven DFlash2 proposals for new text.
    spec=ngram-simple,draft-dflash2
    options+=(--spec-ngram-simple-size-n 32 --spec-ngram-simple-size-m 127)
elif [[ -x $HOME/workspace/glimmer-bench/build/bin/llama-server ]]; then
    server="$HOME/workspace/glimmer-bench/build/bin/llama-server"
else
    server=llama-server
fi
if ! command -v "$server" >/dev/null; then
    echo "Cannot find $server. Run make build-fast or set LLAMA_SERVER. See README.md." >&2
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
exec "$server" "${options[@]}" -m "$AMD_ENGINE_MODEL" -md "$draft" --alias Muse-Glimmer-1.5-30B \
    --host "$HOST" --port "$PORT" --no-webui --no-warmup \
    "${batches[@]}" -np 1 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
    --spec-type "$spec" --spec-draft-n-max 7 --spec-draft-p-min 0 \
    --spec-draft-ngl 99 -ctkd q8_0 -ctvd q8_0 --reasoning-effort low --temp 0 --backend-sampling
