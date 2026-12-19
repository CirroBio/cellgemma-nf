#!/usr/bin/env python3
"""Run the ExpressionDecoder over one shard's generations and score the result.

CPU work, deliberately separate from generation: the raw text is the record of truth, so
re-running this after a parser or scoring change costs nothing but CPU minutes.

The decoder turns a ranked list of signed genes into expression values. It is the step that
makes the output comparable to a real experiment, and the one that must include the report's
non-negative exponential bounding - without it a strong downregulation produces negative
expression. That arithmetic lives in ``cellgemma_kit.decoder`` and is checked against the
PyTorch reference by the unit tests.

Writes, per shard:
    scored/part-NNNN.summary.jsonl     one line per prediction
    scored/part-NNNN.genes.jsonl       top genes per direction, plus readouts
    scored/part-NNNN.residuals.jsonl   every called gene, long form
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

from cellgemma_cirro import decoders, scoring
from cellgemma_kit.backends.base import SamplingConfig
from cellgemma_kit.controls import ControlProfile
from cellgemma_kit.decoder import ParsedOutput, reconstruct
from cellgemma_kit.hub import AssetStore
from cellgemma_kit.pipeline import Perturbation, Prediction, PredictionSet
from cellgemma_kit.prompts import mean_shift_baseline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", required=True, help="raw/generations/part-NNNN.jsonl.gz")
    parser.add_argument("--controls-dir", required=True)
    parser.add_argument("--perturbations", required=True, help="inputs/perturbations.csv")
    parser.add_argument("--decoder")
    parser.add_argument("--custom-decoder")
    parser.add_argument("--library-depth", type=int)
    parser.add_argument("--pseudobulk-k", type=int)
    parser.add_argument("--readout-genes", default="")
    parser.add_argument("--top-genes", type=int, default=100)
    parser.add_argument("--out-dir", default=".")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    info = decoders.resolve(args.decoder, args.custom_decoder, args.library_depth, args.pseudobulk_k)
    store = AssetStore.from_env()
    assets = store.decoder(info)
    genes = assets.genes

    readouts = [g.strip().upper() for g in args.readout_genes.split(",") if g.strip()]
    unknown = [g for g in readouts if g not in set(genes)]
    if unknown:
        raise SystemExit(
            f"Readout gene(s) {', '.join(unknown)} are not in the {info.name} decoder's gene "
            f"list ({len(genes)} genes), so no score can be computed for them."
        )

    import csv

    with open(args.perturbations, newline="", encoding="utf-8") as fh:
        specs = {row["id"]: row for row in csv.DictReader(fh)}

    controls = {}
    baselines = {}
    for path in sorted(Path(args.controls_dir).glob("*.json")):
        profile = ControlProfile.load(path, store)
        controls[profile.cell_id] = profile
        baselines[profile.cell_id] = mean_shift_baseline(
            profile.expression, genes, assets.mean_deltas
        )[0]

    grouped: dict[str, list[dict]] = defaultdict(list)
    for line in gzip.open(args.generations, "rt", encoding="utf-8"):
        if line.strip():
            record = json.loads(line)
            grouped[record["prediction_id"]].append(record)

    outdir = Path(args.out_dir) / "scored"
    outdir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.generations).name.replace(".jsonl.gz", "")

    summary_fh = open(outdir / f"{stem}.summary.jsonl", "w", encoding="utf-8")
    genes_fh = open(outdir / f"{stem}.genes.jsonl", "w", encoding="utf-8")
    residual_fh = open(outdir / f"{stem}.residuals.jsonl", "w", encoding="utf-8")

    n_predictions = 0
    try:
        for prediction_id, records in grouped.items():
            records.sort(key=lambda r: r["replicate"])
            first = records[0]
            control = controls.get(first["control_id"])
            if control is None:
                raise SystemExit(
                    f"{prediction_id} refers to control {first['control_id']!r}, which is not "
                    f"in {args.controls_dir}."
                )
            baseline = baselines[first["control_id"]]
            spec = specs.get(first["perturbation_id"], {})

            predictions = []
            for record in records:
                parsed = ParsedOutput(
                    up=list(record["up"]),
                    down=list(record["down"]),
                    n_tokens=record.get("n_tokens") or 0,
                    n_unknown=record.get("n_unknown_genes", 0),
                )
                recon = reconstruct(parsed, genes, control.expression, baseline, assets.weights)
                predictions.append(
                    Prediction(
                        replicate=record["replicate"],
                        text=record["text"],
                        parsed=parsed,
                        reconstruction=recon,
                        completion_tokens=record.get("n_tokens"),
                        finish_reason=record.get("finish_reason"),
                        seed=record.get("seed"),
                    )
                )

            result = PredictionSet(
                perturbation=Perturbation(
                    id=first["perturbation_id"],
                    kind=spec.get("type", "raw"),
                    text=spec.get("text", ""),
                    label=spec.get("label") or first["perturbation_id"],
                    spec=dict(spec),
                ),
                decoder=info.name,
                control_id=first["control_id"],
                genes=genes,
                predictions=predictions,
                sampling=SamplingConfig(),
                provenance={"prompt_sha256": first["prompt_sha256"]},
            )

            row = scoring.summary_row(result, readouts)
            row["flags"] = "; ".join(scoring.quality_flags(result))
            summary_fh.write(json.dumps(row) + "\n")
            for entry in scoring.gene_rows(result, args.top_genes, readouts):
                genes_fh.write(json.dumps(entry) + "\n")
            for entry in scoring.residual_rows(result):
                residual_fh.write(json.dumps(entry) + "\n")
            n_predictions += 1
    finally:
        summary_fh.close()
        genes_fh.close()
        residual_fh.close()

    print(f"Decoded and scored {n_predictions} predictions from {Path(args.generations).name}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
