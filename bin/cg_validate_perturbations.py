#!/usr/bin/env python3
"""Resolve and check a perturbation table before any GPU time is spent.

Everything that can be known from the table alone is decided here: that exactly one input
was given and it is not empty, that ids are usable as filenames and URL fragments, that
every gene has a knowledge-graph sentence, that SMILES parse, and that the perturbation
types suit the chosen decoder. A screen of 20,000 rows with one bad gene symbol should fail
in this task, in seconds, and not after an hour of generation.

Writes:
    inputs/perturbations.csv   resolved rows, with the exact prompt text for each
    inputs/rejected.csv        rows that cannot be run, with the reason
    inputs/validation.json     counts, warnings and the decoder that was resolved
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from cellgemma_cirro import decoders
from cellgemma_kit.backends.local import MockBackend
from cellgemma_kit.chem import canonical_smiles, pubchem_smiles
from cellgemma_kit.hub import AssetStore
from cellgemma_kit.pipeline import CellGemma
from cellgemma_kit.screen import read_perturbation_csv

# Ids become filenames and Explorer URL fragments, so no separators, spaces or dots-only.
ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

# PubChem asks for no more than 5 requests a second.
PUBCHEM_INTERVAL = 0.25


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--perturbations", help="Structured-input table written by Cirro")
    parser.add_argument("--perturbations-file", help="CSV or TSV picked from a dataset")
    parser.add_argument("--decoder")
    parser.add_argument("--custom-decoder")
    parser.add_argument("--library-depth", type=int)
    parser.add_argument("--pseudobulk-k", type=int)
    parser.add_argument("--resolve-smiles-online", action="store_true")
    parser.add_argument("--readout-genes", default="",
                        help="Comma-separated readout genes, checked against the decoder here "
                             "so a typo costs seconds rather than the whole generation step")
    parser.add_argument("--refuse-training-overlap", action="store_true",
                        help="Evaluate mode: stop if the decoder was fitted on these conditions")
    parser.add_argument("--expand-singles", action="store_true",
                        help="Add the single-component perturbations behind every combination")
    parser.add_argument("--out-dir", default=".")
    return parser.parse_args()


def pick_input(args: argparse.Namespace) -> Path:
    """Exactly one of the two inputs must carry rows."""
    given = []
    for label, value in (("perturbations", args.perturbations),
                         ("perturbations_file", args.perturbations_file)):
        if not value:
            continue
        path = Path(value)
        # Cirro writes an unfilled structured input as an empty file, or omits it. Neither
        # is a usable table, and "the file exists" is not enough of a check.
        if not path.is_file() or path.stat().st_size == 0:
            continue
        given.append((label, path))

    if len(given) == 1:
        return given[0][1]
    if not given:
        raise SystemExit(
            "No perturbations were given. Fill in the perturbations table, or pick a CSV with "
            "the perturbations_file parameter. Exactly one of the two is required."
        )
    raise SystemExit(
        "Both the perturbations table and perturbations_file were given "
        f"({', '.join(label for label, _ in given)}). Use exactly one, so there is no "
        "question which list was run."
    )


def check_ids(rows: list[dict[str, str]]) -> None:
    seen: dict[str, int] = {}
    problems = []
    for i, row in enumerate(rows, start=2):  # row 1 is the header
        pid = (row.get("id") or "").strip()
        if not pid:
            problems.append(f"line {i}: id is empty")
        elif not ID_PATTERN.match(pid):
            problems.append(
                f"line {i}: id {pid!r} must be 1-64 characters of letters, digits, dot, "
                "underscore or hyphen (it is used as a filename and a link)"
            )
        elif pid in seen:
            problems.append(f"line {i}: id {pid!r} repeats line {seen[pid]}")
        else:
            seen[pid] = i
    if problems:
        raise SystemExit(
            "The perturbation table has unusable ids:\n  " + "\n  ".join(problems[:20])
            + (f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else "")
        )


def resolve_smiles(row: dict[str, str], online: bool) -> tuple[dict[str, str], str | None]:
    """Canonicalize the SMILES of a drug row, looking it up only if allowed to."""
    if (row.get("type") or "").strip().lower() != "drug":
        return row, None
    smiles = (row.get("smiles") or "").strip()
    name = (row.get("name") or "").strip()
    if not smiles:
        if not online:
            return row, (
                f"{name or row.get('id')}: no SMILES. Add one, or enable "
                "resolve_smiles_online to look it up in PubChem (this sends the compound "
                "name to NIH)."
            )
        try:
            time.sleep(PUBCHEM_INTERVAL)
            row = {**row, "smiles": str(pubchem_smiles(name)["smiles"])}
        except Exception as exc:  # network, no match, malformed response
            return row, f"{name}: PubChem lookup failed ({exc})"
        return row, None

    canonical = []
    for part in smiles.split(";"):
        part = part.strip()
        if not part:
            continue
        try:
            canonical.append(canonical_smiles(part))
        except ValueError as exc:
            return row, f"{name or row.get('id')}: {exc}"
    return {**row, "smiles": ";".join(canonical)}, None


def single_components(row: dict[str, str]) -> list[dict[str, str]]:
    """The single-perturbation rows a combination row implies.

    A combination is only interpretable next to its parts: "is this pair more than the sum
    of its singles" needs the singles in the same run, scored the same way.
    """
    kind = (row.get("type") or "").strip().lower()
    pid = row["id"]
    if kind == "drug":
        names = [p.strip() for p in (row.get("name") or "").split(";") if p.strip()]
        smiles = [p.strip() for p in (row.get("smiles") or "").split(";") if p.strip()]
        concs = [p.strip() for p in (row.get("concentration") or "").split(";") if p.strip()]
        if len(names) < 2 or not (len(names) == len(smiles) == len(concs)):
            return []
        return [
            {**row, "id": f"{pid}__single{i + 1}", "name": n, "smiles": s, "concentration": c}
            for i, (n, s, c) in enumerate(zip(names, smiles, concs))
        ]
    if kind in {"knockdown", "activation", "cytokine"}:
        genes = [g.strip() for g in re.split(r"[;+]", row.get("genes") or row.get("name") or "") if g.strip()]
        if len(genes) < 2:
            return []
        return [{**row, "id": f"{pid}__single{i + 1}", "genes": g, "name": g}
                for i, g in enumerate(genes)]
    return []


def refuse_training_overlap(rows: list[dict[str, str]], info) -> None:
    """Stop an evaluation that would score a decoder against its own training conditions.

    The decoder has already seen those effect sizes, so the accuracy it reports on them is
    flattered by its own fit, and nothing further down the run would say so. Conditions are
    matched by their label, so a decoder trained on a dataset that spells them differently
    will not be caught - the check removes the obvious mistake, not every one.
    """
    trained_on = decoders.training_conditions(info)
    if not trained_on:
        return
    overlap = sorted({r.get("label", "") for r in rows} & trained_on)
    if not overlap:
        return
    shown = ", ".join(overlap[:8]) + (" and more" if len(overlap) > 8 else "")
    raise SystemExit(
        f"The {info.name} decoder was trained on {len(overlap)} of the conditions this run "
        f"would evaluate ({shown}). Scoring a decoder on its own training data reports a "
        "number it did not earn. Either drop those rows from the perturbation table, or "
        "re-train holding them out and evaluate on the held-out ones."
    )


def check_readout_genes(readout_genes: str, info, store) -> None:
    """Refuse an unknown readout gene here rather than in DECODE_SCORE.

    cg_decode_score makes the same check, but it runs downstream of GENERATE: a transposed
    symbol there is caught only after the whole GPU bill has been spent. This task already
    has the decoder resolved, so the check is free.
    """
    readouts = [g.strip().upper() for g in readout_genes.split(",") if g.strip()]
    if not readouts:
        return
    genes = set(store.decoder(info).genes)
    unknown = [g for g in readouts if g not in genes]
    if unknown:
        raise SystemExit(
            f"Readout gene(s) {', '.join(unknown)} are not in the {info.name} decoder's gene "
            f"list, so no score could be computed for them. Fix the spelling, or pick a "
            f"decoder that covers them, before spending GPU time."
        )


def main() -> int:
    args = parse_args()
    out = Path(args.out_dir) / "inputs"
    out.mkdir(parents=True, exist_ok=True)

    info = decoders.resolve(args.decoder, args.custom_decoder, args.library_depth, args.pseudobulk_k)
    store = AssetStore.from_env()
    cg = CellGemma(MockBackend(), store)

    check_readout_genes(args.readout_genes, info, store)

    rows = read_perturbation_csv(pick_input(args))
    check_ids(rows)
    if args.refuse_training_overlap:
        refuse_training_overlap(rows, info)

    if args.expand_singles:
        extra = []
        existing = {r["id"] for r in rows}
        for row in rows:
            for single in single_components(row):
                if single["id"] not in existing:
                    extra.append(single)
                    existing.add(single["id"])
        rows = rows + extra

    resolved, rejected, warnings = [], [], []
    for row in rows:
        row, problem = resolve_smiles(row, args.resolve_smiles_online)
        if problem:
            rejected.append({**row, "reason": problem})
            continue
        try:
            pert = cg.from_spec(row)
        except (ValueError, KeyError) as exc:
            rejected.append({**row, "reason": str(exc).strip("'")})
            continue
        resolved.append(
            {
                "id": pert.id,
                "type": pert.kind,
                "label": pert.label,
                "name": row.get("name", ""),
                "smiles_canonical": row.get("smiles", ""),
                "concentration": row.get("concentration", ""),
                "unit": row.get("unit", ""),
                "genes": row.get("genes", ""),
                "text": pert.text,
                "n_components": len(single_components(row)) or 1,
            }
        )

    if not resolved:
        raise SystemExit(
            f"None of the {len(rows)} rows could be used. First reason: "
            f"{rejected[0]['reason'] if rejected else 'unknown'}"
        )

    warnings.extend(decoders.check_type_compatibility({r["type"] for r in resolved}, info))
    if rejected:
        warnings.append(f"{len(rejected)} of {len(rows)} rows were rejected; see inputs/rejected.csv")

    import pandas as pd

    pd.DataFrame(resolved).to_csv(out / "perturbations.csv", index=False)
    # Written only when something was rejected. An empty rejected.csv in the results reads
    # as "something went wrong here"; the count is in validation.json either way.
    if rejected:
        pd.DataFrame(rejected).to_csv(out / "rejected.csv", index=False)
    (out / "validation.json").write_text(
        json.dumps(
            {
                "n_input_rows": len(rows),
                "n_resolved": len(resolved),
                "n_rejected": len(rejected),
                "types": sorted({r["type"] for r in resolved}),
                "decoder": info.name,
                "decoder_custom": info.custom,
                "decoder_sha256": info.sha256,
                "library_depth": info.library_depth,
                "pseudobulk_k": info.pseudobulk_k,
                "smiles_resolved_online": bool(args.resolve_smiles_online),
                "warnings": warnings,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    print(f"Resolved {len(resolved)} perturbations for decoder {info.name}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
