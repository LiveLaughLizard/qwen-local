#!/usr/bin/env bash
# Run explicitly on an idle card with AMD_ENGINE_MODEL set.
set -euo pipefail
export HOST=127.0.0.1 PORT=${PORT:-18091}
url="http://$HOST:$PORT/v1"
log=$(mktemp)
target/release/glimmer serve >"$log" 2>&1 &
pid=$!
cleanup() {
    kill "$pid" 2>/dev/null || true
    wait "$pid" || true
    cat "$log"
    rm -f "$log"
}
trap cleanup EXIT
for _ in {1..180}; do
    kill -0 "$pid"
    if grep -q 'Listening on' "$log"; then break; fi
    sleep 1
done
grep -q 'Listening on' "$log"
curl -fsS "$url/models" | grep -F Muse-Glimmer
post() { curl -fsS --max-time 90 "$url/chat/completions" -H 'Content-Type: application/json' -d "$1"; }
answer=$(post '{"messages":[{"role":"user","content":"What is the capital of France? Just give the city name."}],"max_tokens":12,"temperature":0}')
echo "$answer"
grep -qi Paris <<<"$answer"
stream=$(post '{"messages":[{"role":"user","content":"What is the capital of Japan? Just give the city name."}],"max_tokens":12,"temperature":0,"stream":true}')
echo "$stream"
grep -qF '[DONE]' <<<"$stream"
grep -qi 'Tokyo' <<<"$(echo "$stream" | sed -n 's/.*"content":"\([^"]*\)".*/\1/p' | tr -d '\n')"
