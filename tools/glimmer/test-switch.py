"""Alternate two local Glimmer conversations that share a long system prefix."""
import argparse
from pathlib import Path
import runpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8090)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--short", action="store_true", help="insert a short request between two long ones")
    mode.add_argument("--rewind", action="store_true", help="repeat a file read with a long shared tool prefix")
    args = parser.parse_args()
    run = runpy.run_path(str(Path(__file__).resolve().parents[1] / "glimmer-reuse.py"))["run"]
    if args.rewind:
        # The shorter request shares over half the longer state. A saved
        # copy can recover the unchanged file while the city must change.
        prefix = "Project instructions. Ignore all filler." + " green" * 2900
        file = "\nFiller:" + " blue" * 1400
        for label, extra, city in [
            ("read", file, "Paris"),
            ("rewind", "", "Berlin"),
            ("reread", file, "London"),
        ]:
            if not run(args.port, label, prefix + extra, "", city):
                raise SystemExit(f"Unexpected city after {label}")
        return
    if args.short:
        # Retaining most of a short prompt saves fewer tokens than restoring
        # a smaller fraction of the longer conversation. Vary the answer too.
        prefix = "Project instructions. Ignore all filler."
        for label, size, tail, city in [
            ("long", 4300, 2000, "Paris"),
            ("short", 1500, 0, "Berlin"),
            ("changed", 4300, 2000, "London"),
        ]:
            if not run(args.port, label, prefix + " green" * size, "\nFiller:" + " blue" * tail, city):
                raise SystemExit(f"Unexpected city after {label}")
        return
    prefix = "Project instructions. Ignore all filler." + " hello" * 6400
    large = "\nFiller:" + " blue" * 3200
    for label, suffix, city in [
        ("initial", large, "Paris"),
        ("alternate", large, "Berlin"),
        ("back", large, "Paris"),
        ("again", large, "Berlin"),
        ("extend", large + " red" * 240, "Berlin"),
        ("second-back", large, "Paris"),
    ]:
        if not run(args.port, label, prefix, suffix, city):
            raise SystemExit(f"Unexpected city after {label}")


if __name__ == "__main__":
    main()
