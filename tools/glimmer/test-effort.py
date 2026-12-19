"""Check Glimmer's rendered strengths without generating any tokens."""
import argparse
import json
import re
import urllib.request


def strength(port, effort):
    body = {"messages": [{"role": "user", "content": "Hello"}]}
    if effort is not None:
        body["reasoning_effort"] = effort
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/apply-template",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        prompt = json.load(response)["prompt"]
    return re.findall(r"Reasoning strength: (\d+)\.", prompt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    expected = {None: 8, "none": 8, "off": 8, "minimal": 2, "low": 8, "medium": 32, "high": 256, "xhigh": 512}
    errors = []
    for level, value in expected.items():
        actual = strength(args.port, level)
        if actual != [str(value)]:
            errors.append(f"{level!r} expected {value}, found {actual}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"All {len(expected)} reasoning strength checks passed.")


if __name__ == "__main__":
    main()
