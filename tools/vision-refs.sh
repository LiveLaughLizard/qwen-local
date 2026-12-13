#!/usr/bin/env bash
# Writes data/vision: synthetic RGB images and llama.cpp's embeddings for them (vision parity test).
# Needs ~/llama.cpp-qwen4/build-cpu/bin/amd-vision-ref (tools/amd-ref/vision-ref.cpp in that tree, CPU build).
# CPU only; the 2000x1500 reference takes ~6 minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
M=${MODEL:-$HOME/models/qwen4-gsq/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf}
P=${MMPROJ:-$HOME/models/qwen4-gsq/mmproj-Qwen4-35B-A3B-BF16.gguf}
REF=$HOME/llama.cpp-qwen4/build-cpu/bin/amd-vision-ref
mkdir -p data/vision
head -c $((128 * 96 * 3)) /dev/urandom > data/vision/noise-128x96.rgb
cargo run --release -q -p vision --example gen_images data/vision
# a photo: the newspaper of llama.cpp's mtmd tests, decoded as the server decodes it
WH=$(cargo run --release -q -p vision --example to_rgb "$HOME/llama.cpp-qwen4/tools/mtmd/test-1.jpeg" data/vision/test1-640x488.rgb)
[ "$WH" = "640 488" ] || { echo "test-1.jpeg decoded to $WH"; exit 1; }
for s in 128x96:noise 1000x700:grad 2000x1500:grad 333x517:grad 640x488:test1; do
  wh=${s%:*}; kind=${s#*:}; w=${wh%x*}; h=${wh#*x}
  "$REF" "$M" "$P" "data/vision/$kind-$wh.rgb" "$w" "$h" "data/vision/$kind-$wh.ref" 2>&1 | grep wrote
done
