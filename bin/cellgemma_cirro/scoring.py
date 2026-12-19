"""Turn the replicates of one prediction into the rows the output tables are built from.

The quantities and their names come from the toolkit, which follows the technical report's
GPNMB screen, so that a number in a Cirro output means the same thing as the number in the
paper. Two of those choices are worth restating because they are easy to get backwards:

* **Rank on the residual, not on total log-fold change.** Every perturbation scored with
  one decoder carries that decoder's dataset-wide mean shift, so total LFC is dominated by
  a term shared by the whole run. Four mechanistically distinct drugs in the field guide
  had a top-50 Jaccard of 0.03 but a total-LFC Pearson of 0.48-0.81. Total LFC is the
  absolute predicted state; the residual is what separates perturbations.
* **A gene the model never called has a residual of exactly zero**, not a small number.
  That is what ``baseline_only`` marks, and why such rows are excluded from z-scoring: a
  prediction of "no change" is not evidence of a small change.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cellgemma_kit.pipeline import PredictionSet
from cellgemma_kit.screen import readout_t


def summary_row(result: PredictionSet, readout_genes: list[str]) -> dict[str, Any]:
    """One row per prediction: identity, quality, and a wide block per readout gene."""
    truncated = sum(p.finish_reason == "length" for p in result.predictions)
    lengths = [p.parsed.n_genes for p in result.predictions]
    row: dict[str, Any] = {
        "prediction_id": prediction_id(result),
        "perturbation_id": result.perturbation.id,
        "label": result.perturbation.label,
        "type": result.perturbation.kind,
        "control_id": result.control_id,
        "decoder": result.decoder,
        "n_replicates": result.n,
        "median_list_length": float(np.median(lengths)),
        "mean_genes_called": round(float(np.mean(lengths)), 1),
        "frac_truncated": round(truncated / result.n, 3),
        "jaccard_top50": result.replicate_overlap(50),
        "n_unknown_tokens": int(sum(p.parsed.n_unknown for p in result.predictions)),
    }
    for gene in readout_genes:
        stats = result.readout(gene)
        row.update(
            {
                f"{gene}_mean_lfc": round(stats["mean_lfc"], 6),
                f"{gene}_mean_residual": round(stats["mean_residual"], 6),
                f"{gene}_sd_lfc": round(stats["sd_lfc"], 6) if stats["sd_lfc"] is not None else None,
                f"{gene}_t": readout_t(stats["mean_lfc"], stats["sd_lfc"], result.n),
                f"{gene}_frac_up": stats["frac_called_up"],
                f"{gene}_frac_down": stats["frac_called_down"],
                f"{gene}_baseline_only": stats["baseline_only"],
            }
        )
    return row


def prediction_id(result: PredictionSet) -> str:
    """``{perturbation}__{control}__{decoder}``: unique within a run, stable across runs."""
    return f"{result.perturbation.id}__{result.control_id}__{result.decoder}"


def gene_rows(result: PredictionSet, top: int, readout_genes: list[str]) -> list[dict[str, Any]]:
    """Top genes per direction, plus every readout gene whether or not it ranked.

    Readouts are always included: a screen asking "which compound raises GPNMB" needs a row
    for GPNMB even in the runs where nothing moved it, otherwise those perturbations vanish
    from the table rather than showing as no effect.
    """
    pid = prediction_id(result)
    rows = []
    for entry in result.gene_table(top):
        rows.append(
            {
                "prediction_id": pid,
                "gene": entry["gene"],
                "direction": entry["direction"],
                "consensus_rank": entry["mean_rank"],
                "call_freq": entry["frequency"],
                "residual_mean": entry["mean_residual"],
                "residual_sd": entry["sd_lfc"],
                "lfc_mean": entry["mean_lfc"],
                "is_readout": entry["gene"] in readout_genes,
                "baseline_only": False,
            }
        )
    present = {r["gene"] for r in rows}
    index = {g: i for i, g in enumerate(result.genes)}
    for gene in readout_genes:
        if gene in present or gene not in index:
            continue
        stats = result.readout(gene)
        rows.append(
            {
                "prediction_id": pid,
                "gene": gene,
                "direction": "none",
                "consensus_rank": None,
                "call_freq": 0.0,
                "residual_mean": round(stats["mean_residual"], 6),
                "residual_sd": None,
                "lfc_mean": round(stats["mean_lfc"], 6),
                "is_readout": True,
                "baseline_only": stats["baseline_only"],
            }
        )
    return rows


def residual_rows(result: PredictionSet, min_abs: float = 0.0) -> list[dict[str, Any]]:
    """Every gene the model actually called, in long form.

    This is the browser-readable form of the prediction matrix. Residuals are exactly zero
    for uncalled genes, so dropping them loses nothing and takes the row count from
    20,000 x 20,000 genes to roughly 20,000 x 3,000 called ones.
    """
    pid = prediction_id(result)
    residual, sd, lfc = result.mean_residual, result.std_lfc, result.mean_lfc
    called = np.flatnonzero(residual != 0.0)
    if min_abs > 0:
        called = called[np.abs(residual[called]) >= min_abs]

    frequency = call_frequency(result)
    genes = result.genes
    return [
        {
            "prediction_id": pid,
            "gene": genes[i],
            "residual_mean": round(float(residual[i]), 6),
            "residual_sd": None if result.n < 2 else round(float(sd[i]), 6),
            "call_freq": round(float(frequency[i]), 3),
            "lfc_mean": round(float(lfc[i]), 6),
        }
        for i in called
    ]


def call_frequency(result: PredictionSet) -> np.ndarray:
    """Signed fraction of replicates that called each gene: +1 always up, -1 always down.

    A gene called up in two replicates and down in one scores +1/3. Near-zero values mark
    genes the model is not consistent about, which is exactly what a reader wants to see
    next to a confident-looking mean.
    """
    index = {g: i for i, g in enumerate(result.genes)}
    counts = np.zeros(len(result.genes), dtype=np.float32)
    for prediction in result.predictions:
        for gene in set(prediction.up):
            counts[index[gene]] += 1
        for gene in set(prediction.down):
            counts[index[gene]] -= 1
    return counts / result.n


def quality_flags(result: PredictionSet, min_genes: int = 1) -> list[str]:
    """Problems worth surfacing next to a prediction rather than burying in a log."""
    flags = []
    empty = sum(1 for p in result.predictions if p.parsed.n_genes < min_genes)
    if empty:
        flags.append(f"{empty} of {result.n} replicates produced no valid genes")
    if result.n > 1 and (result.replicate_overlap(50) or 0) < 0.1:
        flags.append("replicates disagree: top-50 Jaccard below 0.1")
    unknown = sum(p.parsed.n_unknown for p in result.predictions)
    total = sum(p.parsed.n_genes for p in result.predictions) + unknown
    if total and unknown / total > 0.1:
        flags.append(
            f"{unknown / total:.0%} of called genes are outside the {result.decoder} gene list"
        )
    return flags
