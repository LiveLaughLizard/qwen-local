#!/usr/bin/env bash
set -euo pipefail
file=Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
url="https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/$file?download=true"
sha=638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa
size=15686273120
verify() {
    local sum
    sum=$(sha256sum < "$1")
    [[ ${sum%% *} == "$sha" ]] || { echo "Glimmer SHA-256 mismatch" >&2; exit 1; }
}
case "${1:-}" in
    serve)
        dest=${AMD_ENGINE_MODEL:?Missing model path}
        if [[ ! -f $dest ]]; then
            if [[ $dest != "$HOME/models/$file" ]]; then
                echo "Model not found: $dest" >&2
                exit 1
            fi
            mkdir -p -- "$HOME/models"
            free=$(df -B1 --output=avail -- "$HOME/models" | tail -1)
            if (( free < size + 536870912 )); then
                echo "Insufficient disk space. Downloading Glimmer to /dev/shm for this session." >&2
                exec bash "$0" serve-temp
            fi
            bash "$0" fetch
        fi
        exec target/release/glimmer serve
        ;;
    fetch)
        dest=${AMD_ENGINE_MODEL:?Set AMD_ENGINE_MODEL or run make fetch}
        if [[ -f $dest ]]; then verify "$dest"; exit 0; fi
        dir=$(dirname -- "$dest")
        mkdir -p -- "$dir"
        ;;
    serve-temp) dir=/dev/shm ;;
    *) echo 'Expected fetch, serve or serve-temp' >&2; exit 2 ;;
esac
free=$(df -B1 --output=avail -- "$dir" | tail -1)
if (( free < size + 536870912 )); then
    echo "Need at least 15.11 GiB available in $dir for Glimmer and 512 MiB headroom" >&2
    exit 1
fi
tmp=$(mktemp -- "$dir/glimmer.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
curl --fail --location --show-error --retry 2 --max-filesize "$size" -o "$tmp" "$url"
verify "$tmp"
if [[ $1 == fetch ]]; then
    ln -T -- "$tmp" "$dest"
    echo "Verified $dest"
else
    AMD_ENGINE_MODEL="$tmp" target/release/glimmer serve
fi
