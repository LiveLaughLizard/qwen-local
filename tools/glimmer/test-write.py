"""Simulate Mage read and write calls. Never execute tool calls or write generated files."""
import argparse
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[2]
TOOLS = runpy.run_path(str(Path(__file__).with_name("test-tools.py")))
WRITE = {
    "type": "function",
    "function": {
        "name": "write",
        "description": (
            "Create or overwrite a file with the given content. Parent directories are created. "
            "Prefer edit for changes to existing files."
        ),
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    },
}
EDIT = {
    "type": "function",
    "function": {
        "name": "edit",
        "description": (
            "Replace exact text in a file. old_string must match the file exactly (including "
            "whitespace) and be unique unless replace_all is true. Read the file first."
        ),
        "parameters": {
            "type": "object",
            "properties": {k: {"type": "string"} for k in ("path", "old_string", "new_string")},
            "required": ["path", "old_string", "new_string"],
        },
    },
}


def check(args, path, source, prompt, tool, expected, numbered):
    data = source
    if numbered:
        data = "".join(f"{i:6}\t{line}\n" for i, line in enumerate(source.splitlines(), 1))
    call = dict(id="call_1", type="function", function=dict(name="read", arguments=json.dumps(dict(path=path))))
    messages = [
        dict(role="system", content="You are a coding assistant. Use the requested tool and wait for its result."),
        dict(role="user", content=prompt),
        dict(role="assistant", content="", tool_calls=[call]),
        dict(role="tool", tool_call_id="call_1", content=data),
    ]
    action = tool["function"]["name"]
    label = f"{action}-{path}" + ("-numbered" if numbered else "-plain")
    _, uid, name, arguments = TOOLS["query"](args, messages, label, tools=[TOOLS["READ"], tool], limit=3072)
    if not uid or name != action or json.loads(arguments) != expected:
        raise SystemExit(f"Incorrect tool call for {label}")


def check_edits(args):
    for path, func, old, new in [
        ("tools/glimmer-reuse.py", "run", "suffix", "tail_text"),
        ("tools/glimmer/test-tools.py", "query", "timings", "stats"),
    ]:
        source = (ROOT / path).read_text(encoding="utf-8")
        start = source.index(f"def {func}(")
        whole = source[start:source.index("\n\ndef ", start)].rstrip()
        if old not in whole:
            raise ValueError(f"Missing {old!r} in {func}")
        prompt = (
            f"After reading {path}, call edit once. In the {func} function, rename every {old} to {new}. "
            f"Set old_string to the entire {func} function from its def through its return statement, "
            "without line numbers or trailing newline. Set new_string to that same function with only "
            "the rename. Do not modify anything else."
        )
        expected = dict(path=path, old_string=whole, new_string=whole.replace(old, new))
        check(args, path, source, prompt, EDIT, expected, True)


def check_unchanged(args):
    # The second prompt can trigger a rename proposal. Verification must
    # still follow the request to keep the original identifiers.
    path = "tools/glimmer-reuse.py"
    body = (ROOT / path).read_text(encoding="utf-8")
    for prompt in [
        "Write a verbatim copy of tools/glimmer-reuse.py to copy.txt. Strip only the line numbers. "
        "Keep the indentation and final newline. Do this now using write.",
        "A colleague proposed renaming suffix to tail_text. That request is canceled. Use write now "
        "to make an exact, unchanged copy of tools/glimmer-reuse.py in copy.txt, removing only the "
        "line numbers. Preserve all whitespace.",
    ]:
        check(args, path, body, prompt, WRITE, dict(path="copy.txt", content=body), True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--effort", choices=["minimal", "low"], default="minimal")
    parser.add_argument("--plain", action="store_true", help="also test without line numbers")
    parser.add_argument("--edits", action="store_true", help="also check exact function replacements")
    parser.add_argument("--unchanged", action="store_true", help="also verify plain copies and canceled renames")
    args = parser.parse_args()
    for path, old, new in [
        ("tools/glimmer/test-tools.py", "codename", "project_name"),
        ("tools/glimmer-reuse.py", "suffix", "tail_text"),
        ("tools/glimmer/test-edits.cpp", "successes", "matches"),
    ]:
        source = (ROOT / path).read_text(encoding="utf-8")
        if old not in source:
            raise ValueError(f"Missing {old!r} in {path}")
        prompt = (
            f"Use read on {path}, then write the complete file to copy.txt changing every occurrence "
            f"of {old} to {new}. Keep everything else unchanged, including indentation. Remove line "
            "numbers from read output. Call write now after reading."
        )
        expected = {"path": "copy.txt", "content": source.replace(old, new)}
        check(args, path, source, prompt, WRITE, expected, True)
        if args.plain:
            check(args, path, source, prompt, WRITE, expected, False)
    if args.edits:
        check_edits(args)
    if args.unchanged:
        check_unchanged(args)


if __name__ == "__main__":
    main()
