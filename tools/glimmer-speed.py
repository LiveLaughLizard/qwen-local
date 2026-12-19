"""Measure one local Glimmer llama-server. Outputs one JSON record per case."""
import argparse
import json
import math
from pathlib import Path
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
PYTHON_CHECKS = [
    ('"minimum viable"[::-3]', "ea mi"),
    ("divmod(-71, 9)", "(-8, 1)"),
    ('len(set("abracadabra") ^ set("barometer"))', "6"),
    ("sum(a*b for a,b in zip([3,-8,4],[2,5,-7]))", "-62"),
    ("sum(i**2 for i in range(12) if i%4 != 1)", "399"),
    ("sorted([11,23,18,5,14],key=lambda n:n%6)", "[18, 14, 11, 23, 5]"),
    ("[i*j for i in range(2,5) for j in range(i) if (i+j)%2==0]", "[0, 3, 0, 8]"),
    ("((0x5A | 0x34) << 1) & 0xCE", "204"),
    ("sum(1 for x in range(25) if x%3==0 or x%5==0)", "12"),
    ('"aaaaabaaaab".count("aa")', "4"),
    ("list(range(19, -7, -5))[1::2]", "[14, 4, -6]"),
    ("bool([] or [0]) and (2**3**2 % 100)", "12"),
]


def read_stream(response, start):
    first = None
    parts = []
    finish = None
    timings = {}
    for line in response:
        if not line.startswith(b"data: "):
            continue
        if line.strip() == b"data: [DONE]":
            break
        chunk = json.loads(line[6:])
        if "error" in chunk:
            raise RuntimeError(chunk["error"])
        timings = chunk.get("timings") or timings
        for choice in chunk.get("choices", []):
            content = choice.get("delta", {}).get("content") or ""
            if first is None and content.strip():
                first = round(time.monotonic() - start, 3)
            parts.append(content)
            finish = choice.get("finish_reason") or finish
    if finish is None:
        raise RuntimeError("Stream closed without a finish reason")
    return "".join(parts), finish, timings, first


def edit_cases():
    """Two sparse edits and three repeated renames with known full answers."""
    rows = [
        f'  {{ id: {i}, path: "/api/v{i % 4 + 1}/items/{i * 37}", retries: {i % 5 + 1} }},'
        for i in range(56)
    ]

    def render(lines):
        return "export const routes = [\n" + "\n".join(lines) + "\n];"

    for name, changes in [
        ("single", {27: 9}),
        ("several", {5: 7, 21: 8, 36: 9, 47: 10}),
    ]:
        expected = rows.copy()
        edits = []
        for i, value in changes.items():
            expected[i] = rows[i].replace(f"retries: {i % 5 + 1}", f"retries: {value}")
            edits.append(f"For id {i}, set retries to {value}.")
        prompt = (
            "Return the entire updated TypeScript file verbatim with these changes. "
            + " ".join(edits)
            + " Preserve whitespace and all other values. Output code only, with no markdown fences.\n\n"
            + render(rows)
        )
        yield name, prompt, render(expected)

    source = "\n".join(f"const row{i} = {{ id: {i}, elapsed: {i * 37} }};" for i in range(75))
    for label, field in [("suffix", "elapsedMs"), ("replace", "duration"), ("multi", "requestLatencyMs")]:
        prompt = (
            f"Return only the updated TypeScript code. Rename the field 'elapsed' to '{field}' "
            f"everywhere. No markdown fences.\n{source}"
        )
        yield label, prompt, source.replace("elapsed", field)


def count_visible(port, content):
    """Count the displayed answer separately from the model's internal generation."""
    if not content:
        return 0
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/tokenize",
        data=json.dumps(dict(content=content, add_special=False, parse_special=False)).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return len(json.load(response)["tokens"])


def query(port, msg, limit, timeout=180, *, stream=False, visible_rate=False, effort=None, budget=None, strength=None,
          temperature=0, seed=42):
    body = dict(
        model="Muse-Glimmer-1.5-30B",
        messages=[dict(role="user", content=msg)],
        temperature=temperature,
        seed=seed,
        max_tokens=limit,
        cache_prompt=False,
    )
    if strength is not None:
        body["messages"].insert(0, dict(role="system", content=f"Reasoning strength: {strength}."))
    if effort is not None:
        body["reasoning_effort"] = effort
    if budget is not None:
        body["reasoning_budget_tokens"] = budget
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if stream:
            visible, finish, timings, first = read_stream(response, start)
        else:
            result = json.load(response)
            choice = result["choices"][0]
            visible = choice["message"].get("content") or ""
            finish = choice["finish_reason"]
            timings = result.get("timings")
    elapsed = time.monotonic() - start
    if not timings:
        raise SystemExit("Expected llama.cpp server timings. Use make serve-fast.")
    display = {}
    if visible_rate:
        tokens = count_visible(port, visible)
        display = dict(visible_tokens=tokens, visible_per_second=round(tokens / elapsed, 2))
    return visible, dict(
        elapsed=round(elapsed, 3),
        finish=finish,
        user_chars=len(visible),
        **({"first_visible_s": first} if stream else {}),
        **display,
        **timings,
    )


def repo_edits():
    root = Path(__file__).resolve().parents[1]
    for path, old, new in [
        ("tools/glimmer/test-tools.py", "codename", "project_name"),
        ("tools/glimmer/test-edits.cpp", "successes", "matches"),
        ("tools/glimmer-reuse.py", "suffix", "tail_text"),
    ]:
        source = (root / path).read_text(encoding="utf-8")
        if old not in source:
            raise ValueError(f"Missing {old!r} in {path}")
        prompt = (
            f"Rewrite this file exactly, replacing every occurrence of {old} with {new}. "
            "Preserve indentation, comments and all other text. Only output the complete "
            "edited file. Do not wrap it in markdown.\n\n" + source
        )
        yield path, prompt, source.replace(old, new).strip()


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
    parser.add_argument("--complete", nargs="?", type=int, const=2048, metavar="N",
                        help="allow up to N tokens per measured answer (default 2048) and report end-to-end time")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stream", action="store_true", help="measure first visible text")
    parser.add_argument("--visible", action="store_true",
                        help="re-tokenize visible text and report end-to-end rates, including the initial wait")
    effort = parser.add_mutually_exclusive_group()
    effort.add_argument("--effort", choices=["none", "off", "minimal", "low", "medium", "high", "xhigh"])
    effort.add_argument("--strength", type=int, choices=[1, 2, 4, 8], help="experimental system instruction")
    parser.add_argument("--budget", type=int, help="request a reasoning token budget")
    parser.add_argument("--checks", action="store_true", help="run six exact-answer checks")
    parser.add_argument("--python-checks", action="store_true", help="run 12 Python output checks")
    parser.add_argument("--edits", action="store_true", help="also check five full-file edits")
    parser.add_argument("--repo-edits", action="store_true", help="also check renames in three local test files")
    args = parser.parse_args()
    options = dict(stream=args.stream or args.visible, visible_rate=args.visible,
                   effort=args.effort, budget=args.budget, strength=args.strength,
                   temperature=args.temperature, seed=args.seed)
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    if args.budget is not None and args.budget < 0:
        parser.error("--budget must be nonnegative")
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.complete is not None and not 1 <= args.complete <= 130000:
        parser.error("--complete must be between 1 and 130000 for the 128K server")
    if any(n < 1 or n > 130000 for n in args.padding):
        parser.error("--padding must be between 1 and 130000 for the 128K server")
    cases = CASES.copy()
    for size in args.padding + ([15360] if args.long else []):
        label = "padded" if size == 15360 else f"padded-{size}"
        cases.append((label, "Ignore this padding." + " hello" * size + "\n" + PYTHON, 192))

    steps = 0
    rounds = 0
    decode_ms = 0.0
    completed = 0
    visible_tokens = 0
    wall = 0.0
    for run in range(args.repeat):
        for name, msg, limit in cases:
            measured = name in ("python", "prose", "rust", "edit")
            if args.complete and measured:
                limit = args.complete
            timeout = 1200 if name.startswith("padded") else 180
            _, stats = query(args.port, msg, limit, timeout=timeout, **options)
            print(json.dumps(dict(case=name, run=run, **stats)), flush=True)
            if name.startswith("padded"):
                print(
                    f"{stats['prompt_n']} prompt tokens in {stats['prompt_ms'] / 1000:.2f}s "
                    f"({stats['prompt_per_second']:.1f} tok/s), "
                    f"decode {stats['predicted_per_second']:.1f} tok/s",
                    file=sys.stderr,
                )
            if measured:
                visible_tokens += stats.get("visible_tokens", 0)
                completed += int(stats["finish"] == "stop" and stats["user_chars"] > 0)
                wall += stats["elapsed"]
                steps += stats["predicted_n"] - 1
                # Each verification emits one target token plus any accepted proposals.
                # Clipping at a token limit can affect the last round.
                rounds += stats["predicted_n"] - 1 - stats.get("draft_n_accepted", 0)
                decode_ms += stats["predicted_ms"]
    if decode_ms:
        print(f"Four-task decode rate {1000 * steps / decode_ms:.1f} tok/s", file=sys.stderr)
        if args.visible and wall:
            print(f"Four-task visible rate {visible_tokens / wall:.1f} tok/s over {wall:.2f}s end to end",
                  file=sys.stderr)
        if rounds > 0:
            print(f"Estimated {steps / rounds:.2f} tokens/round at {decode_ms / rounds:.2f} ms/round",
                  file=sys.stderr)
        if args.complete:
            print(f"{completed}/{4 * args.repeat} answers stopped with text in {wall:.2f}s total",
                  file=sys.stderr)
    checks = [(f"check{i}", msg, answer, 256) for i, (msg, answer) in enumerate(CHECKS)] if args.checks else []
    if args.python_checks:
        checks.extend(
            (f"check-python-{i}", f"In Python 3, what does print({expr}) output?", answer, 512)
            for i, (expr, answer) in enumerate(PYTHON_CHECKS)
        )
    failures = 0
    for enabled, cases_fn, limit in [(args.edits, edit_cases, 2048), (args.repo_edits, repo_edits, 3072)]:
        if not enabled:
            continue
        count = 0
        ms = 0.0
        for label, prompt, expected in cases_fn():
            text, stats = query(args.port, prompt, limit, **options)
            passed = stats["finish"] == "stop" and text.strip() == expected
            failures += int(not passed)
            count += stats["predicted_n"] - 1
            ms += stats["predicted_ms"]
            print(json.dumps(dict(case=label, passed=passed, **stats)), flush=True)
        if ms:
            print(f"{cases_fn.__name__} decode rate {1000 * count / ms:.1f} tok/s", file=sys.stderr)
    for label, msg, answer, limit in checks:
        text, stats = query(args.port, msg + " Reply only with the result, without markdown.", limit, **options)
        passed = text.strip().replace(", ", ",") == answer.replace(", ", ",")
        failures += int(not passed)
        print(json.dumps(dict(case=label, passed=passed, **stats)), flush=True)
    if failures:
        raise SystemExit(f"{failures} exact-answer checks failed")


if __name__ == "__main__":
    main()
