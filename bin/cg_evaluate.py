#!/usr/bin/env python3
"""Score CellGemma's predictions against the user's own observed perturbation data.

This is the only mode that gives a defensible accuracy number on a user's own system.
Everything else the pipeline produces is a prediction with no ground truth attached; here
the same perturbations are predicted and measured, and the two are compared.

The comparison that matters is **against the mean-shift baseline**, not against zero. Every
prediction from one decoder carries that decoder's dataset-wide mean shift, and that shift
alone already correlates with observed log-fold changes - in the technical report's splits
it reaches Pearson 0.26 to 0.53 on its own. A raw correlation therefore looks impressive
while saying nothing about whether the model learned anything about *this* perturbation.
So the headline number is the residual correlation, and the mean-shift baseline is reported
beside every number it could be confused with.

Writes:
    evaluation/observed_pseudobulk.h5ad
    evaluation/per_perturbation_metrics.{parquet,csv}
    evaluation/gene_scatter.parquet
    evaluation/summary.json
    figures/evaluation_*.png
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cellgemma_cirro import counts as counts_io, decoders, genes as genes_mod, training
from cellgemma_cirro.manifest import Manifest
from cellgemma_cirro.tables import write_table
from cellgemma_kit.controls import ControlProfile
from cellgemma_kit.hub import AssetStore
from cellgemma_kit.preprocess import check_raw_counts
from cellgemma_kit.prompts import mean_shift_baseline

TOP_K = (50, 100, 200)
# Genes the control never expresses carry no information about the perturbation and would
# inflate every correlation, since both observed and predicted sit near zero there.
MIN_CONTROL_EXPRESSION = 0.0
# Matches MIN_CELLS_FAIL in cg_build_profiles.py: no minimum has been published, and an
# observed arm is as noisy at low cell counts as a control profile is.
MIN_CELLS_ARM = 50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="h5ad with control and perturbed cells")
    parser.add_argument("--perturbation-column", required=True)
    parser.add_argument("--control-value", required=True)
    parser.add_argument("--perturbation-map", required=True,
                        help="CSV mapping obs labels to perturbation ids")
    parser.add_argument("--predictions-dir", required=True, help="scored/ from the predict step")
    parser.add_argument("--controls-dir", required=True, help="controls/resolved")
    parser.add_argument("--decoder")
    parser.add_argument("--custom-decoder")
    parser.add_argument("--library-depth", type=int)
    parser.add_argument("--pseudobulk-k", type=int,
                        help="Cells per pseudobulk; defaults to the decoder's own k")
    parser.add_argument("--symbol-column")
    parser.add_argument("--counts-layer")
    parser.add_argument("--min-cells", type=int, default=MIN_CELLS_ARM)
    parser.add_argument("--out-dir", default=".")
    return parser.parse_args()


def read_label_map(path: str) -> dict[str, str]:
    """obs label -> perturbation id, from the structured input the user filled in."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = [{k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
                for row in csv.DictReader(fh)]
    mapping = {}
    for row in rows:
        label = row.get("label") or row.get("obs_value") or row.get("condition")
        pid = row.get("id") or row.get("perturbation_id")
        if label and pid:
            mapping[label] = pid
    if not mapping:
        raise SystemExit(
            f"{path} has no usable rows. It needs a column naming the obs value (label, "
            "obs_value or condition) and one naming the perturbation (id)."
        )
    return mapping


def load_predicted_residuals(scored_dir: Path, genes: list[str]) -> dict[str, np.ndarray]:
    """Dense residual vector per prediction, rebuilt from the long-form scored output."""
    index = {g: i for i, g in enumerate(genes)}
    out: dict[str, np.ndarray] = {}
    for path in sorted(scored_dir.glob("*.residuals.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            vector = out.setdefault(record["prediction_id"], np.zeros(len(genes), np.float32))
            position = index.get(record["gene"])
            if position is not None:
                vector[position] = record["residual_mean"]
    if not out:
        raise SystemExit(f"No scored residuals in {scored_dir}.")
    return out


def pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 3 or not np.any(a) or not np.any(b):
        return None
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def top_overlap(observed: np.ndarray, predicted: np.ndarray, k: int, sign: int) -> float:
    """Fraction of the observed top-k that the prediction also puts in its top-k."""
    values_o = observed * sign
    values_p = predicted * sign
    best_o = set(np.argsort(-values_o)[:k][values_o[np.argsort(-values_o)[:k]] > 0].tolist())
    best_p = set(np.argsort(-values_p)[:k][values_p[np.argsort(-values_p)[:k]] > 0].tolist())
    if not best_o:
        return 0.0
    return round(len(best_o & best_p) / len(best_o), 4)


def main() -> int:
    args = parse_args()
    outdir = Path(args.out_dir)
    evaluation = outdir / "evaluation"
    evaluation.mkdir(parents=True, exist_ok=True)

    info = decoders.resolve(args.decoder, args.custom_decoder, args.library_depth, args.pseudobulk_k)
    # The observed arms have to be pseudobulked the way the decoder's training data was, or
    # the baseline expression it reads is drawn from a different kind of sample than it was
    # fitted on. A built-in decoder carries that k, so an unset flag follows it.
    pseudobulk_k = args.pseudobulk_k or info.pseudobulk_k
    store = AssetStore.from_env()
    assets = store.decoder(info)
    genes = assets.genes

    data = counts_io.read_counts(args.input, layer=args.counts_layer)
    check_raw_counts(data.X)
    symbols, report = genes_mod.prepare(
        data.var, data.var_names, genes, info.name, args.symbol_column
    )

    labels = data.obs[args.perturbation_column].astype(str).to_numpy()
    observed = training.build_pseudobulks(
        data.X, symbols, labels, genes,
        pseudobulk_k=pseudobulk_k,
        library_depth=info.library_depth,
    )
    if args.control_value not in observed.by_condition:
        raise SystemExit(
            f"The control value {args.control_value!r} did not survive pseudobulking. "
            f"Conditions kept: {', '.join(sorted(observed.by_condition))}"
        )
    control_mean = observed.by_condition[args.control_value].mean(axis=0)
    mean_delta = np.array([assets.mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)

    label_map = read_label_map(args.perturbation_map)
    predicted = load_predicted_residuals(Path(args.predictions_dir), genes)
    profiles = {
        p.cell_id: p
        for p in (ControlProfile.load(f, store)
                  for f in sorted(Path(args.controls_dir).glob("*.json")))
    }

    # Cells per arm, counted before pseudobulking: build_pseudobulks keeps only the
    # pseudobulk matrices, and its own floor (MIN_PSEUDOBULKS * k) sits far below the one
    # the form offers. An arm under either floor is named, not silently narrowed away.
    cells_per_condition = dict(zip(*np.unique(labels, return_counts=True)))

    expressed = control_mean > MIN_CONTROL_EXPRESSION
    rows, scatter = [], []
    too_few = []
    # Two different things, kept apart because only one of them is a problem. An observed
    # condition the map does not name is the normal case: mapping a subset of the arms is
    # how most of these runs are set up. A condition the map does name but that has no
    # prediction is a gap in the predict step's output, and the names are what diagnose it.
    # obs labels arrive as numpy scalars, whose repr is np.str_('AHR'); str() first.
    unmapped, unpredicted = [], []

    for condition, block in observed.by_condition.items():
        if condition == args.control_value:
            continue
        n_cells = int(cells_per_condition.get(condition, 0))
        if n_cells < args.min_cells:
            too_few.append((str(condition), n_cells))
            continue
        perturbation_id = label_map.get(condition)
        if perturbation_id is None:
            unmapped.append(str(condition))
            continue
        matches = [pid for pid in predicted if pid.startswith(f"{perturbation_id}__")]
        if not matches:
            unpredicted.append(str(condition))
            continue

        observed_lfc = block.mean(axis=0) - control_mean
        observed_residual = observed_lfc - mean_delta

        for prediction_id in matches:
            control_id = prediction_id.split("__")[1]
            profile = profiles.get(control_id)
            if profile is None:
                # Falling back to the observed control mean would score the prediction
                # against a baseline it was not generated from, and the resulting number
                # would look perfectly ordinary. cg_decode_score refuses the same thing.
                raise SystemExit(
                    f"Prediction {prediction_id!r} was generated against control "
                    f"{control_id!r}, which is not in --controls-dir. Point it at the "
                    "control profiles the predict run used."
                )
            control_vector = profile.expression
            baseline, _ = mean_shift_baseline(control_vector, genes, assets.mean_deltas)
            predicted_residual = predicted[prediction_id]
            predicted_lfc = (baseline - control_vector) + predicted_residual

            o_res = observed_residual[expressed]
            p_res = predicted_residual[expressed]
            o_lfc = observed_lfc[expressed]
            p_lfc = predicted_lfc[expressed]
            shift = mean_delta[expressed]

            baseline_pearson = pearson(o_lfc, shift)
            lfc_pearson = pearson(o_lfc - o_lfc.mean(), p_lfc - p_lfc.mean())
            called = predicted_residual != 0
            sign_agreement = (
                round(float(np.mean(np.sign(observed_residual[called]) == np.sign(predicted_residual[called]))), 4)
                if called.any() else None
            )

            row = {
                "prediction_id": prediction_id,
                "perturbation_id": perturbation_id,
                "observed_condition": condition,
                "control_id": control_id,
                "n_observed_pseudobulks": int(len(block)),
                "n_genes_called": int(called.sum()),
                "pearson_delta_residual": pearson(o_res, p_res),
                "pearson_lfc_centered": lfc_pearson,
                "spearman_residual": spearman(o_res, p_res),
                "baseline_pearson_lfc": baseline_pearson,
                "delta_vs_baseline": (
                    None if lfc_pearson is None or baseline_pearson is None
                    else round(lfc_pearson - baseline_pearson, 4)
                ),
                "sign_agreement_called": sign_agreement,
            }
            for k in TOP_K:
                row[f"top{k}_overlap_up"] = top_overlap(observed_residual, predicted_residual, k, 1)
                row[f"top{k}_overlap_down"] = top_overlap(observed_residual, predicted_residual, k, -1)
            rows.append(row)

            strongest = np.argsort(-np.abs(observed_residual))[:200]
            scatter.extend(
                {
                    "prediction_id": prediction_id,
                    "gene": genes[i],
                    "observed_residual": round(float(observed_residual[i]), 6),
                    "predicted_residual": round(float(predicted_residual[i]), 6),
                    "observed_lfc": round(float(observed_lfc[i]), 6),
                }
                for i in strongest
            )

    if not rows:
        raise SystemExit(
            "No observed condition could be matched to a prediction. Check that the "
            "perturbation map's labels match the values in "
            f"obs[{args.perturbation_column!r}] and that the predict step ran."
        )

    manifest = Manifest(
        "evaluate", outdir,
        decoder=info.name,
        n_conditions_scored=len(rows),
        n_unmatched=len(unmapped) + len(unpredicted),
        gene_coverage=report["decoder_gene_coverage"],
    )
    if unmapped:
        # The common reason to read this warning is one mistyped label, so it has to read
        # properly at n=1, not only at the n=234 a deliberate subset produces.
        noun = "condition" if len(unmapped) == 1 else "conditions"
        manifest.warn(
            f"{len(unmapped)} observed {noun} not named in the perturbation map, so not "
            f"scored: {name_list(unmapped)}."
        )
    for condition, n_cells in observed.dropped.items():
        manifest.warn(
            f"Observed condition {condition!r} had {n_cells} cells, too few to pseudobulk "
            f"at k={pseudobulk_k}, and was dropped before scoring."
        )
    if too_few:
        noun = "arm" if len(too_few) == 1 else "arms"
        manifest.warn(
            f"{len(too_few)} observed {noun} below the {args.min_cells}-cell minimum, so "
            f"not scored: {name_list([f'{c} ({n} cells)' for c, n in too_few])}."
        )
    if unpredicted:
        noun = "condition" if len(unpredicted) == 1 else "conditions"
        manifest.warn(
            f"{len(unpredicted)} observed {noun} named in the perturbation map but with no "
            f"prediction to score against: {name_list(unpredicted)}. Check the predict "
            "step's output."
        )

    manifest.add(write_table(rows, evaluation / "per_perturbation_metrics",
                             sort_by=["prediction_id"], index_column="prediction_id",
                             description="Accuracy per perturbation, against the mean-shift baseline"))
    manifest.add(write_table(scatter, evaluation / "gene_scatter",
                             sort_by=["prediction_id", "gene"], index_column="prediction_id",
                             csv_copy=False,
                             description="Observed against predicted residual, strongest genes"))
    write_observed_h5ad(evaluation / "observed_pseudobulk.h5ad", observed, genes, info)
    manifest.add_file(evaluation / "observed_pseudobulk.h5ad", "Observed pseudobulk profiles")

    summary = summarize(rows)
    summary["min_cells"] = args.min_cells
    summary["n_arms_below_min_cells"] = len(too_few)
    summary["n_arms_dropped_in_pseudobulking"] = len(observed.dropped)
    (evaluation / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest.add_file(evaluation / "summary.json", "Run-level accuracy summary")
    make_figures(outdir / "figures", rows, scatter, manifest)
    manifest.write(provenance={"assets": store.provenance(), "gene_qc": report})

    print(
        f"Scored {len(rows)} prediction(s) against observed data. "
        f"Median centred LFC Pearson {summary['median_pearson_lfc_centered']} against a "
        f"mean-shift baseline of {summary['median_baseline_pearson_lfc']} "
        f"(delta {summary['median_delta_vs_baseline']})."
    )
    return 0


NAMES_SHOWN = 10


def name_list(names: list[str]) -> str:
    """Condition names for a warning, capped so one bad run cannot bury the others.

    A run that maps a handful of arms out of hundreds leaves hundreds unmapped, and naming
    every one of them is how a warning that matters gets lost.
    """
    shown = ", ".join(sorted(names)[:NAMES_SHOWN])
    if len(names) > NAMES_SHOWN:
        return f"{shown} and {len(names) - NAMES_SHOWN} more"
    return shown


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    from scipy.stats import spearmanr

    if a.size < 3:
        return None
    value = spearmanr(a, b).statistic
    return None if np.isnan(value) else round(float(value), 4)


def summarize(rows: list[dict]) -> dict:
    def median(key: str):
        values = [r[key] for r in rows if r.get(key) is not None]
        return round(float(np.median(values)), 4) if values else None

    return {
        "n_predictions": len(rows),
        "median_pearson_delta_residual": median("pearson_delta_residual"),
        "median_pearson_lfc_centered": median("pearson_lfc_centered"),
        "median_baseline_pearson_lfc": median("baseline_pearson_lfc"),
        "median_delta_vs_baseline": median("delta_vs_baseline"),
        "median_top50_overlap_up": median("top50_overlap_up"),
        "median_top50_overlap_down": median("top50_overlap_down"),
        "median_sign_agreement_called": median("sign_agreement_called"),
        "interpretation": (
            "median_delta_vs_baseline is the headline: how much better the model does than "
            "predicting the decoder's dataset-wide mean shift for every perturbation. A value "
            "at or below zero means the model added nothing for this data."
        ),
    }


def write_observed_h5ad(path: Path, observed, genes, info) -> None:
    import anndata as ad
    import pandas as pd

    names, matrix = [], []
    for condition, block in observed.by_condition.items():
        for i, row in enumerate(block):
            names.append(f"{condition}__pb{i:03d}")
            matrix.append(row)
    obs = pd.DataFrame(
        {"condition": [n.rsplit("__pb", 1)[0] for n in names]},
        index=pd.Index(names, name="pseudobulk"),
    )
    adata = ad.AnnData(
        X=np.vstack(matrix).astype(np.float32),
        obs=obs,
        var=pd.DataFrame(index=pd.Index(genes, name="gene")),
    )
    adata.uns["library_depth"] = observed.library_depth
    adata.uns["pseudobulk_k"] = observed.pseudobulk_k
    adata.uns["decoder"] = info.name
    adata.write_h5ad(path, compression="gzip")


def make_figures(figures_dir: Path, rows, scatter, manifest) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)

    # One pass over rows, so point i is the same perturbation on both axes. Filtering the
    # two columns separately and pairing by position mislabels every point after the first
    # row that is None in one column only, and raises outright when the lengths differ.
    pairs = [(r["baseline_pearson_lfc"], r["pearson_lfc_centered"]) for r in rows
             if r["baseline_pearson_lfc"] is not None and r["pearson_lfc_centered"] is not None]
    if pairs:
        base = [b for b, _ in pairs]
        model = [m for _, m in pairs]
        figure, axes = plt.subplots(figsize=(5, 5))
        axes.scatter(base, model, s=14, alpha=0.7)
        limit = max(max(model), max(base), 0.1)
        axes.plot([0, limit], [0, limit], color="#888888", linewidth=0.8)
        axes.set_xlabel("Mean-shift baseline Pearson")
        axes.set_ylabel("CellGemma Pearson")
        axes.set_title("Above the line is better than the baseline")
        figure.tight_layout()
        path = figures_dir / "evaluation_vs_baseline.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        manifest.add_file(path, "Model accuracy against the mean-shift baseline")

    if scatter:
        observed = [s["observed_residual"] for s in scatter]
        predicted = [s["predicted_residual"] for s in scatter]
        figure, axes = plt.subplots(figsize=(5, 5))
        axes.scatter(observed, predicted, s=3, alpha=0.25)
        axes.axhline(0, color="#888888", linewidth=0.6)
        axes.axvline(0, color="#888888", linewidth=0.6)
        axes.set_xlabel("Observed residual")
        axes.set_ylabel("Predicted residual")
        axes.set_title("Strongest observed genes")
        figure.tight_layout()
        path = figures_dir / "evaluation_gene_scatter.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        manifest.add_file(path, "Observed against predicted residual")


if __name__ == "__main__":
    raise SystemExit(main())
