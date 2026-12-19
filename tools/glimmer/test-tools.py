"""Time a simulated code agent reading a file. Never execute model output."""
import argparse
import json
import time
import urllib.request


READ = {
    "type": "function",
    "function": {
        "name": "read",
        "description": "Read a file in the project",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


def query(args, messages, label, *, tools=None, limit=512):
    body = dict(
        model="Muse-Glimmer-1.5-30B",
        messages=messages,
        tools=tools if tools is not None else [READ],
        temperature=0,
        seed=42,
        max_tokens=limit,
        cache_prompt=True,
        reasoning_effort=args.effort,
        stream=True,
        stream_options={"include_usage": True},
    )
    request = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    first = None
    text = name = arguments = call_id = ""
    timings = {}
    finish = None
    with urllib.request.urlopen(request, timeout=240) as response:
        for line in response:
            if not line.startswith(b"data: {"):
                continue
            chunk = json.loads(line[6:])
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            timings = chunk.get("timings") or timings
            for choice in chunk.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta", {})
                text += delta.get("content") or ""
                for call in delta.get("tool_calls", []):
                    if call.get("index", 0):
                        raise RuntimeError("Unexpected additional call")
                    call_id += call.get("id") or ""
                    function = call.get("function", {})
                    name += function.get("name") or ""
                    arguments += function.get("arguments") or ""
                if first is None and (text.strip() or name):
                    first = round(time.monotonic() - start, 3)
    elapsed = round(time.monotonic() - start, 3)
    print(json.dumps(dict(case=label, effort=args.effort, first_s=first, elapsed=elapsed,
                          finish=finish, **timings)), flush=True)
    if not finish or not timings:
        raise RuntimeError("Incomplete response")
    return text, call_id, name, arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--effort", choices=["minimal", "low"], default="low")
    parser.add_argument("--rows", type=int, default=0, help="synthetic project index entries")
    args = parser.parse_args()
    if not 0 <= args.rows <= 2000:
        parser.error("--rows must be between 0 and 2000")
    system = "You are a coding assistant. Use the requested tool and wait for its result."
    if args.rows:
        system += "\nProject index:\n" + "\n".join(
            f"src/units/unit_{i:04}.rs exports fn compute_{i:04}(input: usize) -> usize"
            for i in range(args.rows)
        )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "Use read to check README.md. Return only the project codename."},
    ]
    _, call_id, name, arguments = query(args, messages, "read")
    if not call_id or name != "read" or json.loads(arguments) != {"path": "README.md"}:
        raise SystemExit("Expected one read call for README.md")
    call = dict(id=call_id, type="function", function=dict(name=name, arguments=arguments))
    messages.append(dict(role="assistant", content="", tool_calls=[call]))
    for codename in ("Linden", "Jasper"):
        result = dict(role="tool", tool_call_id=call_id, content=f"Project codename: {codename}.")
        text, _, name, _ = query(args, messages + [result], codename)
        if name or text.strip().rstrip(".") != codename:
            raise SystemExit("Unexpected answer to synthetic tool result")


if __name__ == "__main__":
    main()
