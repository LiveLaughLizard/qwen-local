"""Compare cold, edited, and replayed requests against the local fast server."""
import argparse
import json
import time
import urllib.request


def run(port, label, prefix, suffix, answer):
    body = {
        "model": "Muse-Glimmer-1.5-30B",
        "messages": [
            {"role": "system", "content": prefix + "\nCurrent project city: " + answer + "." + suffix},
            {"role": "user", "content": "Give only the current project city name."},
        ],
        "temperature": 0,
        "max_tokens": 128,
        "seed": 42,
        "cache_prompt": True,
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)
    elapsed = time.monotonic() - start
    message = result["choices"][0]["message"]["content"] or ""
    ok = message.strip().strip(".") == answer
    print(json.dumps(dict(case=label, passed=ok, elapsed=round(elapsed, 3),
                          **result["timings"])), flush=True)
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    prefix = "Project instructions. Ignore all filler." + " hello" * 7400
    large = "\nFiller:" + " blue" * 3400
    small = "\nFiller:" + " blue" * 150
    results = []
    for label, suffix, city in [
        ("initial", large, "Paris"),
        ("edit", small, "Berlin"),
        ("replay", small, "Berlin"),
        ("extend", large, "Berlin"),
        ("second-edit", small, "London"),
    ]:
        results.append(run(args.port, label, prefix, suffix, city))
    if not all(results):
        raise SystemExit("At least one answer failed the city-name check.")


if __name__ == "__main__":
    main()
