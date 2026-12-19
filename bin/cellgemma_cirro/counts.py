"""Read raw single-cell counts from the file types Cirro's upstream pipelines produce.

Two shapes are supported: ``.h5ad`` (nf-core/scrnaseq, uploads, CELLxGENE exports) and the
10x ``.h5`` matrix (Cell Ranger gex / multi / flex). Nothing here normalizes or filters -
it hands back raw counts, the gene annotation and the cell annotation, and the caller does
the rest.

scanpy is deliberately not a dependency: the 10x reader is a few lines of h5py, and scanpy
would pull in a large chunk of the single-cell stack for one function.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# nf-core/scrnaseq writes both a raw (unfiltered, all barcodes) and a filtered matrix. The
# raw one is mostly empty droplets; a control profile built from it describes ambient RNA.
RAW_MATRIX_RE = re.compile(r"_raw(_matrix)?\.h5ad$|raw_feature_bc_matrix\.h5$", re.IGNORECASE)


@dataclass
class Counts:
    """Raw counts and their annotation. ``X`` is cells x genes."""

    X: Any
    var: Any
    var_names: list[str]
    obs: Any
    obs_names: list[str]
    source: str

    @property
    def n_obs(self) -> int:
        return self.X.shape[0]

    @property
    def n_vars(self) -> int:
        return self.X.shape[1]


def _refuse_raw_matrix(path: Path) -> None:
    if RAW_MATRIX_RE.search(path.name):
        raise ValueError(
            f"{path.name} is the unfiltered matrix: it holds every barcode, most of them empty "
            "droplets, so a control profile built from it describes ambient RNA rather than "
            "cells. Use the filtered matrix from the same run "
            "(for example *_filtered_matrix.h5ad or filtered_feature_bc_matrix.h5)."
        )


def read_counts(
    path: str | Path,
    *,
    layer: str | None = None,
    use_raw: bool = False,
    filter_column: str | None = None,
    filter_values: list[str] | None = None,
) -> Counts:
    """Read raw counts, optionally keeping only cells matching an obs filter.

    The filter is applied while the file is still on disk where the format allows it, so a
    multi-gigabyte screen does not have to be held in memory to pull out its control arm.
    """
    path = Path(path)
    _refuse_raw_matrix(path)
    if path.suffix.lower() == ".h5ad":
        return _read_h5ad(path, layer, use_raw, filter_column, filter_values)
    if path.suffix.lower() == ".h5":
        counts = _read_10x_h5(path)
        return _apply_filter(counts, filter_column, filter_values)
    raise ValueError(
        f"Cannot read {path.name}: expected a .h5ad or a 10x .h5 matrix. "
        "Convert other formats (.loom, .rds, .h5seurat) to .h5ad first."
    )


def _read_h5ad(
    path: Path,
    layer: str | None,
    use_raw: bool,
    filter_column: str | None,
    filter_values: list[str] | None,
) -> Counts:
    import anndata as ad

    backed_ok = layer is None and not use_raw and filter_column is not None
    adata = None
    if backed_ok:
        try:
            handle = ad.read_h5ad(path, backed="r")
            mask = _mask(handle.obs, filter_column, filter_values)
            adata = handle[mask].to_memory()
            handle.file.close()
        except (TypeError, ValueError, OSError, KeyError):
            adata = None  # fall back to a full read below
    if adata is None:
        adata = ad.read_h5ad(path)
        if filter_column is not None:
            adata = adata[_mask(adata.obs, filter_column, filter_values)].copy()

    if use_raw:
        if adata.raw is None:
            raise ValueError(f"{path.name} has no .raw, but use_raw was requested.")
        matrix, var, var_names = adata.raw.X, adata.raw.var, list(adata.raw.var_names)
    elif layer:
        if layer not in adata.layers:
            raise ValueError(
                f"{path.name} has no layer {layer!r}. Layers present: "
                f"{', '.join(adata.layers) or '(none)'}"
            )
        matrix, var, var_names = adata.layers[layer], adata.var, list(adata.var_names)
    else:
        matrix, var, var_names = adata.X, adata.var, list(adata.var_names)

    return Counts(matrix, var, var_names, adata.obs, list(adata.obs_names), str(path))


def _mask(obs: Any, column: str | None, values: list[str] | None) -> np.ndarray:
    if column is None:
        return np.ones(len(obs), dtype=bool)
    if column not in obs.columns:
        raise ValueError(
            f"obs has no column {column!r}. Columns: {', '.join(map(str, obs.columns))}"
        )
    if not values:
        raise ValueError(f"A filter on obs[{column!r}] needs at least one value to keep.")
    wanted = {str(v) for v in values}
    mask = obs[column].astype(str).isin(wanted).to_numpy()
    if not mask.any():
        present = sorted(set(obs[column].astype(str)))[:20]
        raise ValueError(
            f"No cells where obs[{column!r}] is in {sorted(wanted)}. "
            f"Values present: {', '.join(present)}"
        )
    return mask


def _apply_filter(counts: Counts, column: str | None, values: list[str] | None) -> Counts:
    if column is None:
        return counts
    mask = _mask(counts.obs, column, values)
    return Counts(
        counts.X[mask],
        counts.var,
        counts.var_names,
        counts.obs[mask],
        [n for n, keep in zip(counts.obs_names, mask) if keep],
        counts.source,
    )


def _read_10x_h5(path: Path) -> Counts:
    """Read a 10x CellRanger HDF5 matrix (v3 layout, with a v2 fallback)."""
    import h5py
    import pandas as pd
    import scipy.sparse as sp

    with h5py.File(path, "r") as fh:
        if "matrix" in fh:  # CellRanger 3.0+
            group = fh["matrix"]
            features = group["features"]
            names = [s.decode() for s in features["name"][:]]
            ids = [s.decode() for s in features["id"][:]]
            feature_type = (
                [s.decode() for s in features["feature_type"][:]]
                if "feature_type" in features
                else ["Gene Expression"] * len(names)
            )
        else:  # CellRanger 2.x: one group per genome
            genomes = [k for k in fh.keys() if isinstance(fh[k], h5py.Group)]
            if len(genomes) != 1:
                raise ValueError(
                    f"{path.name} holds {len(genomes)} genome groups; CellGemma needs a "
                    "single human genome."
                )
            group = fh[genomes[0]]
            names = [s.decode() for s in group["gene_names"][:]]
            ids = [s.decode() for s in group["genes"][:]]
            feature_type = ["Gene Expression"] * len(names)

        shape = tuple(int(v) for v in group["shape"][:])  # (genes, cells)
        matrix = sp.csc_matrix(
            (group["data"][:], group["indices"][:], group["indptr"][:]), shape=shape
        )
        barcodes = [s.decode() for s in group["barcodes"][:]]

    # Stored genes x cells; CellGemma works cells x genes.
    X = matrix.T.tocsr()
    var = pd.DataFrame({"gene_ids": ids, "gene_symbols": names, "feature_type": feature_type})

    gene_rows = np.array([t == "Gene Expression" for t in feature_type])
    if not gene_rows.all():
        # Multi / flex matrices also carry antibody or CRISPR guide features.
        X = X[:, gene_rows]
        var = var.loc[gene_rows].reset_index(drop=True)
        names = [n for n, keep in zip(names, gene_rows) if keep]

    obs = pd.DataFrame(index=barcodes)
    return Counts(X, var, list(names), obs, barcodes, str(path))
