#!/usr/bin/env python3
"""Train an ExpressionDecoder on a user's own perturbation screen. CPU only.

The backbone is never run here, so this needs no GPU. How long it does take is not known:
every attempt on a real screen so far was killed by its time budget rather than finishing.
What comes out is the exact three-file layout a predict run's ``custom_decoder`` parameter
consumes, so a trained decoder drops straight into the next run.

Read the warning in ``cellgemma_cirro.training`` before using the result: a decoder fixes
the units, not the biology.

Writes:
    decoder/{config.json, model.safetensors, mean_delta_global.json}
    decoder/gene_list.txt, decoder/README.md
    training_qc.csv, holdout_fidelity.{csv,png}, provenance.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from cellgemma_cirro import RESEARCH_USE_NOTICE, counts as counts_io, genes as genes_mod, training
from cellgemma_cirro.manifest import Manifest
from cellgemma_cirro.tables import write_table
from cellgemma_kit.hub import AssetStore
from cellgemma_kit.preprocess import check_raw_counts

_STARTED = time.monotonic()


def phase(what: str) -> None:
    """Report where the time is going.

    This step prints nothing until it finishes, which on 2026-12-13 made a correct long
    run, a queued retry and a wedged process indistinguishable from outside: two runs on
    Norman 2019 were killed by their eight hour budget and which stage consumed it is still
    unknown. Every stage below announces itself before it starts and reports its size after.
    """
    print(f"[{time.monotonic() - _STARTED:8.1f}s] {what}", flush=True)


# Below this overlap with the gene symbols CellGemma knows, the backbone cannot write most
# of this gene set, so the decoder would be scaling a list that can never mention them.
MIN_BACKBONE_OVERLAP = 0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help=".h5ad with raw counts")
    parser.add_argument("--perturbation-column", required=True)
    parser.add_argument("--control-value", required=True)
    parser.add_argument("--symbol-column")
    parser.add_argument("--counts-layer")
    parser.add_argument("--library-depth", type=int,
                        help="Default: the data's own median pseudobulk library size")
    parser.add_argument("--pseudobulk-k", type=int, default=3)
    parser.add_argument("--deg-threshold", type=float, default=training.DEG_THRESHOLD)
    parser.add_argument("--holdout-perturbations", default="",
                        help="Comma-separated conditions kept out of training")
    parser.add_argument("--alpha", type=float, default=training.ALPHA)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default="custom", help="Name recorded in the decoder README")
    parser.add_argument("--out-dir", default=".")
    return parser.parse_args()


def backbone_genes(store: AssetStore) -> set[str]:
    """Gene symbols CellGemma can write, approximated by the union of its decoders."""
    union: set[str] = set()
    for name in store.available_decoders():
        union.update(store.decoder(name).genes)
    return union


def main() -> int:
    args = parse_args()
    outdir = Path(args.out_dir)
    decoder_dir = outdir / "decoder"
    decoder_dir.mkdir(parents=True, exist_ok=True)
    store = AssetStore.from_env()

    phase(f"reading {Path(args.input).name}")
    data = counts_io.read_counts(args.input, layer=args.counts_layer)
    check_raw_counts(data.X)
    phase(f"read {data.n_obs:,} cells x {data.n_vars:,} genes")

    if args.perturbation_column not in data.obs.columns:
        raise SystemExit(
            f"obs has no column {args.perturbation_column!r}. Columns: "
            f"{', '.join(map(str, data.obs.columns))}"
        )
    labels = data.obs[args.perturbation_column].astype(str).to_numpy()
    conditions = sorted(set(labels))
    if args.control_value not in conditions:
        raise SystemExit(
            f"The control value {args.control_value!r} does not appear in "
            f"obs[{args.perturbation_column!r}]. Values present: {', '.join(conditions[:20])}"
        )
    n_perturbed = len(conditions) - 1
    if n_perturbed < training.MIN_CONDITIONS:
        raise SystemExit(
            f"Only {n_perturbed} perturbed conditions. Below about "
            f"{training.MIN_CONDITIONS} the decoder fits the few perturbations it saw rather "
            "than the relationship between rank and effect size."
        )

    symbols, _ = genes_mod.choose_symbols(data.var, data.var_names, args.symbol_column)
    genes_mod.check_not_mouse(symbols)
    upper = genes_mod.upper_symbols(symbols)
    gene_list = sorted(set(upper))

    manifest = Manifest(
        "train-decoder", outdir,
        input=Path(args.input).name,
        n_cells=int(data.n_obs),
        n_conditions=len(conditions),
        pseudobulk_k=args.pseudobulk_k,
    )
    known = backbone_genes(store)
    overlap = len(set(gene_list) & known) / len(gene_list) if gene_list else 0.0
    if overlap < MIN_BACKBONE_OVERLAP:
        manifest.warn(
            f"Only {overlap:.0%} of this gene set is in CellGemma's own vocabulary. The "
            "backbone cannot name the rest, so no decoder can give them values."
        )

    holdout = {v.strip() for v in args.holdout_perturbations.split(",") if v.strip()}
    unknown = holdout - set(conditions)
    if unknown:
        raise SystemExit(f"Holdout conditions not present in the data: {', '.join(sorted(unknown))}")

    phase(f"pseudobulking {len(conditions)} conditions at k={args.pseudobulk_k} "
          f"(clusters each condition, so cost follows its cell count)")
    pseudobulks = training.build_pseudobulks(
        data.X, upper, labels, gene_list,
        pseudobulk_k=args.pseudobulk_k, library_depth=args.library_depth, seed=args.seed,
    )
    for condition, n_cells in pseudobulks.dropped.items():
        manifest.warn(f"Condition {condition!r} had {n_cells} cells and was dropped.")

    phase(f"pseudobulked {len(pseudobulks.by_condition)} conditions, "
          f"{sum(len(b) for b in pseudobulks.by_condition.values()):,} pseudobulks")

    mean_delta = training.global_mean_delta(pseudobulks, args.control_value)

    train_set = training.Pseudobulks(
        {c: b for c, b in pseudobulks.by_condition.items() if c not in holdout},
        pseudobulks.genes, pseudobulks.library_depth, pseudobulks.pseudobulk_k, {},
    )
    phase("selecting called genes and building training rows")
    features, baselines, targets, stats = training.build_instances(
        train_set, args.control_value, mean_delta,
        deg_threshold=args.deg_threshold, seed=args.seed,
    )
    phase(f"built {stats['n_instances']:,} training rows "
          f"({features.nbytes / 1e9:.2f} GB)")

    phase(f"fitting for {training.EPOCHS} epoch(s)")
    weights, losses = training.train(
        features, baselines, targets, alpha=args.alpha, seed=args.seed
    )
    phase("fitted; writing the decoder")

    from safetensors.numpy import save_file

    save_file({k: np.ascontiguousarray(v) for k, v in weights.items()},
              str(decoder_dir / "model.safetensors"))
    (decoder_dir / "config.json").write_text(
        json.dumps(training.decoder_config(), indent=2), encoding="utf-8"
    )
    (decoder_dir / "mean_delta_global.json").write_text(
        json.dumps({g: round(float(v), 6) for g, v in zip(gene_list, mean_delta)}),
        encoding="utf-8",
    )
    (decoder_dir / "gene_list.txt").write_text("\n".join(gene_list) + "\n", encoding="utf-8")
    # Travels with the decoder so Evaluate can refuse to score it on its own training
    # conditions. Nothing else records this, and the resulting number would look earned.
    #
    # library_depth and pseudobulk_k are here because every later run needs them and the
    # decoder is useless without them: control profiles are normalized to that depth, and a
    # wrong value corrupts every prompt. They used to be reported only in README.md, which
    # meant reading prose to fill in two form fields.
    (decoder_dir / "training_manifest.json").write_text(
        json.dumps(
            {
                "trained_on": sorted(set(train_set.by_condition) - {args.control_value}),
                "held_out": sorted(holdout),
                "control_value": args.control_value,
                "perturbation_column": args.perturbation_column,
                "library_depth": int(pseudobulks.library_depth),
                "pseudobulk_k": int(pseudobulks.pseudobulk_k),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # The in-sample fit belongs in training_qc, not in a file called holdout_fidelity.
    # Writing it under that name with split="train" was the default path, so the output
    # that is meant to say whether the decoder generalizes usually said the opposite.
    train_scores = training.fidelity(weights, features, baselines, targets)
    train_scores["split"] = "train"
    rows = []
    if holdout:
        rows.append(train_scores)
        holdout_set = training.Pseudobulks(
            {c: b for c, b in pseudobulks.by_condition.items()
             if c in holdout or c == args.control_value},
            pseudobulks.genes, pseudobulks.library_depth, pseudobulks.pseudobulk_k, {},
        )
        h_features, h_baselines, h_targets, _ = training.build_instances(
            holdout_set, args.control_value, mean_delta,
            deg_threshold=args.deg_threshold, seed=args.seed,
        )
        held = training.fidelity(weights, h_features, h_baselines, h_targets)
        held["split"] = "holdout"
        rows.append(held)
        plot_fidelity(outdir, weights, h_features, h_baselines, h_targets, manifest)

    if rows:
        manifest.add(write_table(rows, outdir / "holdout_fidelity",
                                 description="Reconstruction accuracy on train and holdout"))
    else:
        manifest.warn(
            "No holdout perturbations were given, so no holdout fidelity was measured. "
            "The decoder's ability to generalize is untested; name a few perturbations in "
            "Held-Out Perturbations to measure it."
        )
    manifest.add(write_table(stats["per_condition"], outdir / "training_qc",
                             description="Per-condition pseudobulks and selected genes"))
    for name in ("config.json", "model.safetensors", "mean_delta_global.json", "gene_list.txt",
                 "training_manifest.json"):
        manifest.add_file(decoder_dir / name, f"Trained decoder: {name}")

    write_decoder_readme(decoder_dir, args, pseudobulks, gene_list, rows, overlap)
    manifest.add_file(decoder_dir / "README.md", "What this decoder is and is not")
    manifest.write(provenance={
        "library_depth": pseudobulks.library_depth,
        "pseudobulk_k": pseudobulks.pseudobulk_k,
        "deg_threshold": args.deg_threshold,
        "alpha": args.alpha,
        "epochs": training.EPOCHS,
        "batch_size": training.BATCH_SIZE,
        "learning_rate": training.LEARNING_RATE,
        "n_training_instances": stats["n_instances"],
        "final_loss": round(float(np.mean(losses[-10:])), 6) if losses else None,
        "seed": args.seed,
        "assets": store.provenance(),
    })

    print(
        f"Trained a decoder on {stats['n_instances']} gene-level instances from "
        f"{len(train_set.by_condition) - 1} perturbed conditions. "
        f"Library depth {pseudobulks.library_depth:.0f}, k={pseudobulks.pseudobulk_k}."
    )
    print("Use it with custom_decoder, library_depth and pseudobulk_k in a predict run.")
    return 0


def plot_fidelity(outdir, weights, features, baselines, targets, manifest) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from cellgemma_kit.decoder import decoder_forward

    predicted = decoder_forward(weights, features, baselines)
    figure, axes = plt.subplots(figsize=(5, 5))
    sample = np.random.default_rng(0).choice(
        len(targets), size=min(20000, len(targets)), replace=False
    )
    axes.scatter(targets[sample], predicted[sample], s=3, alpha=0.3)
    limit = float(max(np.abs(targets[sample]).max(), np.abs(predicted[sample]).max()))
    axes.plot([-limit, limit], [-limit, limit], color="#888888", linewidth=0.8)
    axes.set_xlabel("Observed residual")
    axes.set_ylabel("Predicted residual")
    axes.set_title("Held-out reconstruction")
    figure.tight_layout()
    path = outdir / "holdout_fidelity.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    manifest.add_file(path, "Observed against predicted residual on the holdout")


def write_decoder_readme(decoder_dir, args, pseudobulks, gene_list, rows, overlap) -> None:
    holdout = next((r for r in rows if r["split"] == "holdout"), None)
    (decoder_dir / "README.md").write_text(
        f"""# Trained ExpressionDecoder: {args.name}

{RESEARCH_USE_NOTICE}

Trained on `{Path(args.input).name}`, condition column `{args.perturbation_column}`,
control `{args.control_value}`.

## Use it

In a CellGemma predict run, set `custom_decoder` to this directory and give:

- `library_depth` = **{pseudobulks.library_depth:.0f}**
- `pseudobulk_k` = **{pseudobulks.pseudobulk_k}**

Control profiles must be built for this same decoder, with the same two values. A profile
built for a published decoder cannot be reused here: it is normalized to a different depth.

## What it does, and what it does not

This decoder converts CellGemma's ranked list of signed genes into expression values on
**this dataset's** sequencing depth and gene set. It does not change what the model
predicts. If CellGemma has not seen biology like yours, you now get correctly scaled
numbers over a possibly wrong ranking - which is harder to notice than an obviously wrong
answer.

- Genes: {len(gene_list)}
- Overlap with CellGemma's own gene vocabulary: {overlap:.0%}
- Held-out reconstruction, on the perturbation effect: {"Pearson " + str(holdout['pearson_delta']) if holdout else "not measured (no holdout given)"}
- Held-out reconstruction, on absolute expression: {"Pearson " + str(holdout['pearson_expression']) + ", R2 " + str(holdout['r2_expression']) if holdout else "not measured (no holdout given)"}

**Judge the decoder on the first number.** The second pair is computed on absolute
expression, where the baseline is shared between the observed and predicted vectors and
dominates the variance: a decoder that predicts no change at all scores around Pearson
0.96 and R2 0.93 on it. Only `pearson_delta` is measured on the part the decoder
actually predicts, and it is NaN when the decoder predicts a constant.
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
