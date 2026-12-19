#!/usr/bin/env python3
"""Resolve the control profiles a predict run will use, and check they fit the decoder.

A control profile is normalized to one decoder's library depth and aligned to its gene
list. Using it with a different decoder does not fail: it produces a ``Source:`` sentence
describing a cell at the wrong depth, and predictions that look entirely reasonable. So the
match is checked here, once, before anything else happens.

Writes:
    controls/resolved/<id>.json   the profiles this run will use
    controls/controls_used.csv    what they are and where they came from
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cellgemma_cirro import decoders
from cellgemma_cirro.tables import write_table
from cellgemma_kit.constants import DECODERS
from cellgemma_kit.controls import ControlProfile, bundled_control
from cellgemma_kit.hub import AssetStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-source", choices=["bundled", "profiles"], default="bundled")
    parser.add_argument("--bundled-cells", default="0", help="Comma-separated indices 0-99")
    parser.add_argument("--control-profiles", nargs="*", default=[], help="Profile JSON paths")
    parser.add_argument("--decoder")
    parser.add_argument("--custom-decoder")
    parser.add_argument("--library-depth", type=int)
    parser.add_argument("--pseudobulk-k", type=int)
    parser.add_argument("--out-dir", default=".")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out = Path(args.out_dir) / "controls" / "resolved"
    out.mkdir(parents=True, exist_ok=True)

    info = decoders.resolve(args.decoder, args.custom_decoder, args.library_depth, args.pseudobulk_k)
    store = AssetStore.from_env()
    rows, profiles = [], []

    if args.control_source == "bundled":
        if info.custom:
            raise SystemExit(
                "Bundled control cells exist only for the published tahoe and k562 decoders. "
                "With a custom decoder, build control profiles from your own cells first and "
                "set control_source to 'profiles'."
            )
        if not info.bundled_controls:
            available = [n for n, d in DECODERS.items() if d.bundled_controls]
            raise SystemExit(
                f"The {info.name} decoder has no bundled control cells (only "
                f"{', '.join(available)} do). Build control profiles from your own cells and "
                "set control_source to 'profiles'."
            )
        indices = [int(v) for v in args.bundled_cells.split(",") if v.strip()]
        if not indices:
            raise SystemExit("Choose at least one bundled control cell.")
        for idx in indices:
            profile = bundled_control(store, info.name, idx)
            profiles.append(profile)
            rows.append({
                "control_id": profile.cell_id,
                "decoder": profile.decoder,
                "origin": "bundled",
                "cell_index": idx,
                "cell_line": profile.metadata.get("cell_line"),
                "n_genes": len(profile.genes),
                "has_training_sentence": profile.source_sentence is not None,
            })
    else:
        paths = [Path(p) for p in args.control_profiles if str(p).strip()]
        if not paths:
            raise SystemExit(
                "control_source is 'profiles' but no profile was found. Pick a Build Control "
                "Profiles run - the dataset itself, or its controls/profiles folder."
            )
        for path in paths:
            # The decoder name is read straight out of the file. Loading the profile first
            # would reach for the other decoder's gene list, and a missing-asset traceback
            # hides the thing that is actually wrong.
            declared = json.loads(path.read_text(encoding="utf-8")).get("decoder")
            if declared != info.name:
                raise SystemExit(
                    f"{path.name} was built for the {declared!r} decoder but this run "
                    f"uses {info.name!r}. A profile is normalized to its decoder's library "
                    "depth and gene list, so it cannot be reused across decoders. Rebuild the "
                    "profiles for this decoder, or change the decoder."
                )
            profile = ControlProfile.load(path, store)
            profiles.append(profile)
            rows.append({
                "control_id": profile.cell_id,
                "decoder": profile.decoder,
                "origin": str(path.name),
                "cell_index": None,
                "cell_line": profile.metadata.get("group"),
                "n_genes": len(profile.genes),
                "has_training_sentence": profile.source_sentence is not None,
            })

    seen = set()
    for profile in profiles:
        if profile.cell_id in seen:
            raise SystemExit(
                f"Two control profiles share the id {profile.cell_id!r}. Ids become part of "
                "every prediction id, so they must be unique."
            )
        seen.add(profile.cell_id)
        profile.save(out / f"{profile.cell_id}.json")

    write_table(rows, Path(args.out_dir) / "controls" / "controls_used",
                description="Control profiles used by this run")
    print(f"Resolved {len(profiles)} control profile(s) for decoder {info.name}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
