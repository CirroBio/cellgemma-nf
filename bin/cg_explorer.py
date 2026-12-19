#!/usr/bin/env python3
"""Copy the Explorer site into the run's output directory.

The site template lives in the pipeline repo rather than in the container image, so it
versions with the pipeline and a fix to it does not need an image rebuild. Its data files
were already written next to it by the aggregate step.

Cirro's Web Viewer picks the ``index.html`` at the dataset root, so that one file goes to
the root and everything else goes under ``explorer/``.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

# Development fixtures; the run has its own data.
SKIP = {"example-data", "README.md"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True, help="assets/explorer in the pipeline repo")
    parser.add_argument("--out-dir", default=".")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    template = Path(args.template)
    outdir = Path(args.out_dir)
    index = template / "index.html"
    if not index.is_file():
        raise SystemExit(f"{template} has no index.html, so there is no Explorer to copy.")

    target = outdir / "explorer"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(index, outdir / "index.html")

    copied = 1
    for item in template.iterdir():
        if item.name in SKIP or item.name == "index.html":
            continue
        destination = target / item.name
        if item.is_dir():
            shutil.copytree(item, destination, dirs_exist_ok=True)
            copied += sum(1 for _ in destination.rglob("*") if _.is_file())
        else:
            shutil.copy2(item, destination)
            copied += 1

    data = target / "data"
    if not (data / "summary.js").is_file():
        raise SystemExit(
            f"{data}/summary.js is missing, so the Explorer would open empty. The aggregate "
            "step writes it; check that it ran against this output directory."
        )

    print(f"Copied the Explorer ({copied} files) into {outdir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
