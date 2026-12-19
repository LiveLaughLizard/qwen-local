#!/usr/bin/env bash
# Export only committed files from the reference tree. The local checkout,
# including changes to its build system, stays untouched.
set -euo pipefail
ref=${LLAMA_SRC:-"$HOME/llama.cpp-qwen4"}
rev=b344b48b1fd6c54eaaf976d1743f7f0459e5d196
root="$PWD/target/glimmer-fast"
patches=("$PWD"/tools/glimmer/*.patch)
git -C "$ref" cat-file -e "$rev^{commit}" || {
    echo "Set LLAMA_SRC to a llama.cpp checkout containing $rev" >&2
    exit 1
}
id=$(cat "${patches[@]}" | git hash-object --stdin)
work="$root/$rev-$id"
mkdir -p "$work"
if [[ ! -d $work/src ]]; then
    tmp=$(mktemp -d "$work/export.XXXXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT
    git -C "$ref" archive "$rev" | tar -xf - -C "$tmp"
    for change in "${patches[@]}"; do
        patch --batch --fuzz=0 -d "$tmp" -p1 < "$change"
    done
    mv -T "$tmp" "$work/src"
    trap - EXIT
fi
cmake -S "$work/src" -B "$work/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_COMMIT="${rev:0:10}-${id:0:8}" -DLLAMA_BUILD_NUMBER="$(git -C "$ref" rev-list --count "$rev")" \
    -DGGML_VULKAN=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build "$work/build" --target llama-server --parallel "${JOBS:-8}"
ln -sfn "$work/build/bin" "$root/bin"
