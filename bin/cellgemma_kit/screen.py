"""Reading screen definitions and scoring readout genes across a screen.

Modified from upstream cellgemma-mlx. The upstream module also ran screens serially on a
laptop and managed its own resume through append-only JSONL; Nextflow does both of those
here, so that machinery is gone. What is kept is the part that defines the numbers:
reading a perturbation table, and turning per-perturbation readout statistics into the
screen-wide z-scores the technical report's GPNMB screen used.

One deliberate change to the upstream behaviour: z-scores are computed **within each
control profile** rather than pooled across the whole run. Pooling would mix the effect of
the perturbation with the identity of the control cell, so two cell lines in one run would
rank against each other rather than each against its own background.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

# Columns of a perturbation table. 'id' and 'type' are required; the rest depend on type.
PERTURBATION_COLUMNS = ("id", "type", "name", "smiles", "concentration", "unit", "genes", "text")


def read_perturbation_csv(path: str | Path) -> list[dict[str, str]]:
    """Read a screen definition CSV or TSV.

    Columns: id, type, name, smiles, concentration, unit, genes, text. Header names are
    lowercased and stripped; a UTF-8 BOM is tolerated, because spreadsheet exports carry one.
    """
    path = Path(path)
    delimiter = "\t" if path.suffix.lower() in (".tsv", ".tab") else ","
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = [
            {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            for row in csv.DictReader(fh, delimiter=delimiter)
        ]
    if not rows:
        raise ValueError(
            f"{path} has a header but no rows. An empty perturbation table cannot be run; "
            "check that the table you filled in was saved."
        )
    return rows


def readout_t(mean_lfc: float, sd_lfc: float | None, n_replicates: int) -> float | None:
    """Replicate-consistency statistic from the technical report's GPNMB screen.

    ``t = mean / max(sd / sqrt(M), 1e-3)`` on the predicted total log-fold change. With one
    replicate ``sd`` is undefined and this is None: dividing by the 1e-3 floor would
    manufacture a large statistic out of a single sample.
    """
    if sd_lfc is None or n_replicates < 2:
        return None
    return float(mean_lfc / max(sd_lfc / np.sqrt(n_replicates), 1e-3))


def add_readout_z(
    rows: list[dict[str, Any]],
    readout_genes: Sequence[str],
    *,
    group_key: str = "control_id",
) -> list[dict[str, Any]]:
    """Add ``{gene}_reference_z`` and ``{gene}_z`` to each row, in place.

    ``reference_z`` is the z-score of the t statistic over its group, kept for every row so
    the screen-wide distribution stays reproducible. ``z`` is the same value, blanked for
    rows where the gene was never called in any replicate: those sit at the mean-shift
    baseline, and ranking them against perturbations that moved the gene would read a
    prediction of "no change" as a result.
    """
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row.get(group_key)].append(row)

    for gene in readout_genes:
        t_key, z_key, ref_key = f"{gene}_t", f"{gene}_z", f"{gene}_reference_z"
        for group in groups.values():
            values = [r.get(t_key) for r in group]
            if any(v is None for v in values):
                for row in group:
                    row[ref_key] = row[z_key] = None
                continue
            t = np.asarray(values, dtype=np.float64)
            sd = float(t.std()) if np.ptp(t) else 0.0
            z = (t - t.mean()) / sd if sd > 0 else np.zeros_like(t)
            for row, zi in zip(group, z):
                row[ref_key] = round(float(zi), 4)
                row[z_key] = None if row.get(f"{gene}_baseline_only") else row[ref_key]
    return rows


def rank_by_readout(rows: list[dict[str, Any]], readout_genes: Sequence[str]) -> list[dict[str, Any]]:
    """Sort a screen by the primary readout's z, descending, blanks last."""
    if not readout_genes:
        return rows
    key = f"{readout_genes[0]}_z"
    return sorted(rows, key=lambda r: (r.get(key) is None, -(r.get(key) or 0.0)))
