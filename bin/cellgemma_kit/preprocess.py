"""Turn your own single-cell counts into CellGemma control profiles.

CellGemma expects the control ("Source:") profile to be processed exactly like its
training data (model card + technical report, Table M.4):

1. Start from **raw counts** of unperturbed control cells.
2. **Pseudobulk**: sum counts over groups of cells (the report used groups of k cells,
   k = 3 to 20 depending on the dataset).
3. **Subset** to the decoder's protein-coding gene list (uppercase HGNC symbols).
4. **Normalize** each profile to the dataset's target library size S.
5. Apply natural **log1p**.

We verified step 3 -> 4 ordering against the bundled control cells: their expm1 values
sum to exactly S over the decoder gene list (1,543 for Tahoe, 12,142 for K562).

The report built micro-pseudobulks with balanced k-means in PCA space, which is
``mode="kmeans"`` here. ``mode="micro"`` groups k cells at random instead, needing no
scikit-learn, and ``mode="pool"`` makes one profile per group; the difference matters
little for a control population, but decoder training uses k-means, where the residual
targets it fits do depend on each pseudobulk being homogeneous.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .constants import decoder_info
from .controls import ControlProfile
from .hub import AssetStore

try:  # scipy is optional; only needed for sparse matrices
    import scipy.sparse as _sp
except ImportError:  # pragma: no cover
    _sp = None


def _is_sparse(m: Any) -> bool:
    return _sp is not None and _sp.issparse(m)


def check_raw_counts(matrix: Any, n_check: int = 20000) -> None:
    """Raise if the matrix does not look like raw integer counts."""
    if _is_sparse(matrix):
        values = np.asarray(matrix.data[:n_check])
    else:
        arr = np.asarray(matrix)
        values = arr[arr != 0].ravel()[:n_check]
    if values.size == 0:
        raise ValueError("The selected cells have no non-zero counts.")
    if np.any(values < 0):
        raise ValueError("Negative values found: this is not a raw count matrix (scaled data?).")
    if np.any(np.abs(values - np.round(values)) > 1e-3):
        raise ValueError(
            "Values are not integers, so this looks like normalized or log-transformed data. "
            "CellGemma preprocessing needs raw counts: pass the counts layer "
            "(for example layer='counts') or adata.raw."
        )


def _collapse_columns(matrix: Any, symbols: Sequence[str], target_genes: Sequence[str]) -> tuple[Any, dict[str, Any]]:
    """Map (cells x input genes) onto (cells x target genes), summing duplicate symbols."""
    target_index = {g: i for i, g in enumerate(target_genes)}
    cols, rows = [], []
    for j, sym in enumerate(symbols):
        idx = target_index.get(str(sym).strip().upper())
        if idx is not None:
            cols.append(j)
            rows.append(idx)
    if not cols:
        raise ValueError(
            "None of the input genes match the decoder gene list. CellGemma needs uppercase "
            "HGNC symbols; if your var_names are Ensembl IDs, pass gene_symbol_column."
        )
    n_in, n_out = len(symbols), len(target_genes)
    data = np.ones(len(cols), dtype=np.float32)
    if _sp is not None:
        mapper = _sp.csr_matrix((data, (cols, rows)), shape=(n_in, n_out))
        mapped = matrix @ mapper
        if _sp.issparse(mapped):
            # Row-major, whatever the input was. Every caller slices this by rows -- one
            # group of cells at a time -- and scipy gives the product the left operand's
            # format, so a CSC input, which is what h5ad files carry, makes each slice scan
            # the whole matrix rather than the rows asked for. Measured on Norman 2019
            # (111,445 cells x 33,694 genes): 241 ms per three-cell slice as CSC, 98% of the
            # pseudobulking stage, and the reason three runs were killed by the eight hour
            # budget before reaching the training rows.
            mapped = mapped.tocsr()
    else:
        mapper = np.zeros((n_in, n_out), dtype=np.float32)
        mapper[cols, rows] = 1.0
        mapped = np.asarray(matrix) @ mapper
    qc = {
        "input_genes": n_in,
        "decoder_genes": n_out,
        "decoder_genes_matched": len(set(rows)),
        "decoder_gene_coverage": round(len(set(rows)) / n_out, 4),
    }
    return mapped, qc


def _row_sums(m: Any) -> np.ndarray:
    return np.asarray(m.sum(axis=1)).ravel()


def balanced_kmeans_groups(
    matrix: Any, k: int, *, seed: int = 0, n_pcs: int = 50
) -> list[np.ndarray]:
    """Group cells into pseudobulks of k by balanced k-means in PCA space.

    This is how the technical report (M.1.2) built micro-pseudobulks: cluster the cells,
    then take equal-sized groups so each pseudobulk is a coherent population rather than an
    arbitrary mixture. ``mode="micro"`` keeps the upstream random grouping, which is a
    documented approximation; decoder training should use this instead, because the
    residual targets it learns from depend on the pseudobulks being homogeneous.

    Cells are assigned to the M = floor(n_cells / k) cluster centroids in order of how
    strongly they prefer one, and each centroid takes at most k cells. Leftover cells
    (fewer than k) are dropped, as the report drops incomplete groups.
    """
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    dense = np.asarray(matrix.todense()) if _is_sparse(matrix) else np.asarray(matrix)
    n_cells = dense.shape[0]
    n_groups = n_cells // k
    if n_groups < 1:
        raise ValueError(f"Need at least k={k} cells for a pseudobulk, got {n_cells}.")
    if n_groups == 1:
        return [np.arange(k)]

    # log1p of CP10K, the usual input to PCA for single-cell counts.
    lib = dense.sum(axis=1, keepdims=True)
    normed = np.log1p(np.divide(dense, np.where(lib > 0, lib, 1)) * 1e4)
    comps = min(n_pcs, min(normed.shape) - 1)
    coords = PCA(n_components=comps, random_state=seed).fit_transform(normed)

    # One initialization, not ten. n_groups is n_cells/k, so each cluster holds about k
    # cells and the partition is nearly fixed by the geometry; restarting to pick the best
    # inertia costs ten times as much for almost nothing. Measured on 9,600 cells by 33,694
    # genes: 18.84 s at n_init=10 against 1.90 s at n_init=1, for inertia 0.5% worse.
    # This clustering is 85% of the pseudobulking stage, and that stage spent 7.2 hours of
    # the 8 hour budget on every attempt of the Norman 2019 run of 2026-12-14, which is why
    # no attempt ever reached the training rows.
    centroids = KMeans(n_clusters=n_groups, n_init=1, random_state=seed).fit(coords)
    distances = centroids.transform(coords)  # cells x groups
    # Strongest preference first: the gap between a cell's best and second-best cluster.
    ordered = np.sort(distances, axis=1)
    preference = ordered[:, 1] - ordered[:, 0]
    groups: list[list[int]] = [[] for _ in range(n_groups)]
    for cell in np.argsort(-preference):
        for g in np.argsort(distances[cell]):
            if len(groups[g]) < k:
                groups[g].append(int(cell))
                break
    return [np.array(sorted(g)) for g in groups if len(g) == k]


def profiles_from_counts(
    counts: Any,
    gene_symbols: Sequence[str],
    decoder: Any,
    *,
    mode: str = "pool",
    k: int | None = None,
    max_profiles: int | None = None,
    library_depth: float | None = None,
    seed: int = 0,
    store: AssetStore | None = None,
    id_prefix: str = "control",
    check_counts: bool = True,
) -> list[ControlProfile]:
    """Build control profiles from a raw count matrix (cells x genes).

    Args:
        counts: Dense array or scipy sparse matrix of raw counts for control cells only.
        gene_symbols: Gene symbol for each column.
        decoder: Decoder to match (sets gene list and default library depth).
        mode: ``"pool"`` = one profile from all cells; ``"micro"`` = random groups of k cells.
        k: Cells per micro-pseudobulk (default: the decoder's training k).
        max_profiles: Keep at most this many micro-pseudobulks.
        library_depth: Override the target library size S (required for l1000 / tisch).
        seed: Random seed for grouping cells.
    """
    info = decoder_info(decoder)
    store = store or AssetStore.from_env()
    genes = store.decoder(info).genes
    depth = library_depth or info.library_depth
    if depth is None:
        raise ValueError(
            f"Decoder {info.name!r} has no published single-cell library depth "
            f"({info.assay}). Pass library_depth=..., or build the profile yourself and use "
            "ControlProfile directly."
        )
    if check_counts:
        check_raw_counts(counts)

    mapped, qc = _collapse_columns(counts, gene_symbols, genes)
    raw_total = _row_sums(counts).sum()
    kept_total = _row_sums(mapped).sum()
    qc["fraction_counts_in_decoder_genes"] = round(float(kept_total / raw_total), 4) if raw_total else 0.0
    n_cells = mapped.shape[0]

    if mode == "pool":
        groups = [np.arange(n_cells)]
    elif mode in ("micro", "kmeans"):
        k = k or info.pseudobulk_k or 20
        if n_cells < k:
            raise ValueError(f"Need at least k={k} cells for micro-pseudobulks, got {n_cells}.")
        if mode == "kmeans":
            groups = balanced_kmeans_groups(mapped, k, seed=seed)
        else:
            perm = np.random.default_rng(seed).permutation(n_cells)
            groups = [perm[i * k:(i + 1) * k] for i in range(n_cells // k)]
        if max_profiles:
            groups = groups[:max_profiles]
    else:
        raise ValueError("mode must be 'pool', 'micro' or 'kmeans'")

    profiles = []
    for gi, idx in enumerate(groups):
        summed = np.asarray(mapped[idx].sum(axis=0)).ravel().astype(np.float64)
        lib = summed.sum()
        if lib <= 0:
            continue
        expr = np.log1p(summed / lib * depth).astype(np.float32)
        meta = dict(qc)
        meta.update(
            origin="cellgemma_kit.preprocess",
            mode=mode,
            n_cells=int(len(idx)),
            raw_library_size=float(lib),
            target_library_depth=float(depth),
            pseudobulk_k=int(k) if mode != "pool" else None,
            nonzero_genes=int(np.count_nonzero(expr)),
            decoder_sha256=info.sha256,
            seed=seed,
        )
        cell_id = id_prefix if mode == "pool" else f"{id_prefix}-pb{gi:03d}"
        profiles.append(ControlProfile(info.name, genes, expr, cell_id=cell_id, metadata=meta))
    if not profiles:
        raise ValueError("All pseudobulk groups had zero counts.")
    return profiles


def profiles_from_anndata(
    adata: Any,
    decoder: Any,
    *,
    control_key: str | None = None,
    control_values: Sequence[str] | str | None = None,
    layer: str | None = None,
    use_raw: bool = False,
    gene_symbol_column: str | None = None,
    **kwargs: Any,
) -> list[ControlProfile]:
    """Build control profiles from an AnnData object or ``.h5ad`` path.

    Example:
        >>> profiles = profiles_from_anndata(
        ...     "screen.h5ad", "tahoe",
        ...     control_key="treatment", control_values=["DMSO"],
        ...     layer="counts", mode="micro", max_profiles=10)
    """
    if isinstance(adata, (str, bytes)) or hasattr(adata, "__fspath__"):
        import anndata as ad

        adata = ad.read_h5ad(adata)

    mask = np.ones(adata.n_obs, dtype=bool)
    if control_key is not None:
        if control_values is None:
            raise ValueError("control_values is required when control_key is set.")
        if isinstance(control_values, str):
            control_values = [control_values]
        mask = adata.obs[control_key].astype(str).isin([str(v) for v in control_values]).to_numpy()
        if not mask.any():
            raise ValueError(f"No cells where obs[{control_key!r}] is in {list(control_values)}.")

    if use_raw:
        if adata.raw is None:
            raise ValueError("use_raw=True but adata.raw is empty.")
        matrix = adata.raw.X[mask]
        var = adata.raw.var
        var_names = adata.raw.var_names
    else:
        matrix = adata.layers[layer][mask] if layer else adata.X[mask]
        var = adata.var
        var_names = adata.var_names
    symbols = list(var[gene_symbol_column].astype(str)) if gene_symbol_column else list(var_names)
    profiles = profiles_from_counts(matrix, symbols, decoder, **kwargs)
    for p in profiles:
        p.metadata.update(control_key=control_key, control_values=list(control_values or []))
    return profiles
