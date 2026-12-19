"""Alternate two local Glimmer conversations that share a long system prefix."""
import argparse
from pathlib import Path
import runpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    run = runpy.run_path(str(Path(__file__).resolve().parents[1] / "glimmer-reuse.py"))["run"]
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
