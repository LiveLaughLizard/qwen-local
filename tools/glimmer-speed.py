"""Measure one local Glimmer llama-server. Outputs one JSON record per case."""
import argparse
import json
import sys
import time
import urllib.request


PYTHON = "Output Python code only. Write iterative binary search and tests for it."
CASES = [
    ("warmup", "Give only the capital city of France.", 96),
    ("python", PYTHON, 192),
    (
        "prose",
        "Explain why a database index speeds up some queries and slows down writes. "
        "Give a detailed example.",
        192,
    ),
    (
        "rust",
        "Write a Rust function for an LRU cache and include unit tests. "
        "Use only the standard library.",
        256,
    ),
    (
        "edit",
        "Return only the updated TypeScript code. Rename the field 'elapsed' "
        "to 'elapsedMs' everywhere.\n"
        + "\n".join(f"const row{i} = {{ id: {i}, elapsed: {i * 37} }};" for i in range(25)),
        192,
    ),
]
CHECKS = [
    ("In Python what does list(range(7,0,-2)) print?", "[7,5,3,1]"),
    ("In Python what is the decimal result of (0xF0 ^ 0x55) & 0x3F?", "37"),
    ("What is the output of Python print('abracadabra'[1::3])?", "bcaa"),
    ("In JavaScript what does console.log([1,2,3].reduce((a,b)=>2*a+b,0)) print?", "11"),
    ("In Python what does print(sum(x*x for x in range(10) if x%3==1)) output?", "66"),
    ("In Python what does print(-11//3, -11%3) output?", "-4 1"),
]


def query(port, msg, limit, timeout=180):
    body = dict(
        model="Muse-Glimmer-1.5-30B",
        messages=[dict(role="user", content=msg)],
        temperature=0,
        seed=42,
        max_tokens=limit,
        cache_prompt=False,
    )
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.load(response)
    elapsed = time.monotonic() - start
    choice = result["choices"][0]
    visible = choice["message"].get("content") or ""
    if "timings" not in result:
        raise SystemExit("Expected llama.cpp server timings. Use make serve-fast.")
    return visible, dict(
        elapsed=round(elapsed, 3),
        finish=choice["finish_reason"],
        user_chars=len(visible),
        **result["timings"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--long", action="store_true", help="include a 15K padded prompt")
    parser.add_argument(
        "--padding",
        type=int,
        action="append",
        default=[],
        metavar="N",
        help="append a cold Python prompt with N filler tokens (repeatable)",
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--checks", action="store_true", help="run six exact-answer checks")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if any(n < 1 or n > 130000 for n in args.padding):
        parser.error("--padding must be between 1 and 130000 for the 128K server")
    cases = CASES.copy()
    for size in args.padding + ([15360] if args.long else []):
        label = "padded" if size == 15360 else f"padded-{size}"
        cases.append((label, "Ignore this padding." + " hello" * size + "\n" + PYTHON, 192))

    steps = 0
    decode_ms = 0.0
    for run in range(args.repeat):
        for name, msg, limit in cases:
            _, stats = query(args.port, msg, limit, timeout=1200 if name.startswith("padded") else 180)
            print(json.dumps(dict(case=name, run=run, **stats)), flush=True)
            if name.startswith("padded"):
                print(
                    f"{stats['prompt_n']} prompt tokens in {stats['prompt_ms'] / 1000:.2f}s "
                    f"({stats['prompt_per_second']:.1f} tok/s), "
                    f"decode {stats['predicted_per_second']:.1f} tok/s",
                    file=sys.stderr,
                )
            if name in ("python", "prose", "rust", "edit"):
                steps += stats["predicted_n"] - 1
                decode_ms += stats["predicted_ms"]
    if decode_ms:
        print(f"Four-task decode rate {1000 * steps / decode_ms:.1f} tok/s", file=sys.stderr)
    if args.checks:
        for i, (msg, answer) in enumerate(CHECKS):
            text, stats = query(args.port, msg + " Reply only with the result, without markdown.", 256)
            passed = text.replace(" ", "").strip() == answer.replace(" ", "")
            print(json.dumps(dict(case=f"check{i}", passed=passed, **stats)), flush=True)


if __name__ == "__main__":
    main()
