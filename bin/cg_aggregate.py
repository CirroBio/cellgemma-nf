#!/usr/bin/env python3
"""Merge the scored shards into the run's outputs.

Three audiences, three shapes, from one pass over the shards:

* **The portal** gets CSV copies under the 50 MB preview limit.
* **A browser** gets parquet written for range reads, and the Explorer's own JS data files.
* **Python** gets ``predictions.h5ad`` with the full gene-by-prediction matrices.

Two scoring decisions are made here and are worth stating plainly. Readout z-scores are
computed **within each control profile**, because pooling them across controls would rank a
perturbation in one cell line against a perturbation in another and read the difference
between the cell lines as an effect. And predictions where the readout was never called are
given a blank ``z``: their residual is exactly zero by construction, and ranking "no change"
against real movement would put the quietest predictions in the middle of the table as
though they had been measured there.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cellgemma_cirro import CITATION, RESEARCH_USE_NOTICE, decoders
from cellgemma_cirro.manifest import Manifest
from cellgemma_cirro.tables import (
    APP_COMPRESSION,
    BULK_COMPRESSION,
    ROW_GROUP_SIZE,
    h5ad_obs,
    write_table,
)
from cellgemma_kit.hub import AssetStore
from cellgemma_kit.screen import add_readout_z, rank_by_readout

# Above this many predictions a run is a screen: per-prediction figures and dense
# per-replicate matrices stop being useful and start being a liability.
TARGETED_LIMIT = 50
MAX_PREDICTION_FIGURES = 100
REPLICATE_MATRIX_LIMIT = 10_000
HEATMAP_PREDICTIONS, HEATMAP_GENES = 200, 100
EXPLORER_SHARD = 100
NEIGHBOURS = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored-dir", required=True)
    parser.add_argument("--decoder")
    parser.add_argument("--custom-decoder")
    parser.add_argument("--library-depth", type=int)
    parser.add_argument("--pseudobulk-k", type=int)
    parser.add_argument("--readout-genes", default="")
    parser.add_argument("--output-detail", choices=["auto", "targeted", "screen"], default="auto")
    parser.add_argument("--provenance", help="JSON file of run provenance to embed")
    parser.add_argument("--out-dir", default=".")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    args = parse_args()
    outdir = Path(args.out_dir)
    tables_dir = outdir / "tables"
    scored = Path(args.scored_dir)
    readouts = [g.strip().upper() for g in args.readout_genes.split(",") if g.strip()]

    info = decoders.resolve(args.decoder, args.custom_decoder, args.library_depth, args.pseudobulk_k)
    store = AssetStore.from_env()
    genes = store.decoder(info).genes

    summary_files = sorted(scored.glob("*.summary.jsonl"))
    if not summary_files:
        raise SystemExit(f"No scored shards in {scored}.")
    summaries: list[dict] = []
    for path in summary_files:
        summaries.extend(read_jsonl(path))
    if not summaries:
        raise SystemExit("The scored shards are empty.")

    detail = args.output_detail
    if detail == "auto":
        detail = "targeted" if len(summaries) <= TARGETED_LIMIT else "screen"
    top_n = 100 if detail == "targeted" else 25

    manifest = Manifest(
        "predict",
        outdir,
        decoder=info.name,
        n_predictions=len(summaries),
        output_detail=detail,
        readout_genes=readouts,
        research_use_notice=RESEARCH_USE_NOTICE,
    )

    add_readout_z(summaries, readouts, group_key="control_id")
    ranked = rank_by_readout(summaries, readouts)

    manifest.add(write_table(
        ranked, tables_dir / "screen_ranking", sort_by=None,
        compression=APP_COMPRESSION, index_column="prediction_id",
        description="One row per prediction, sorted by the primary readout's z-score",
    ))
    manifest.add(write_table(
        readout_long(summaries, readouts), tables_dir / "readout_scores",
        sort_by=["prediction_id", "readout"], index_column="prediction_id",
        description="Readout gene statistics, long form",
    ))

    gene_rows = []
    for path in sorted(scored.glob("*.genes.jsonl")):
        gene_rows.extend(read_jsonl(path))
    gene_rows = [r for r in gene_rows if r["direction"] == "none" or _within_top(r, top_n)]
    manifest.add(write_table(
        gene_rows, tables_dir / "top_genes", sort_by=["prediction_id", "direction", "consensus_rank"],
        index_column="prediction_id", row_group_size=ROW_GROUP_SIZE,
        description=f"Top {top_n} genes per direction per prediction, plus every readout gene",
    ))

    residual_entry, obs_order, matrix = write_residuals(scored, tables_dir, genes)
    manifest.files.append(residual_entry)

    write_predictions_h5ad(
        outdir / "predictions" / "predictions.h5ad", summaries, obs_order, matrix, genes, info,
    )
    manifest.add_file(outdir / "predictions" / "predictions.h5ad",
                      "Residual mean per gene per prediction (sparse), with control vectors")

    heatmap = write_heatmap(matrix, obs_order, genes, tables_dir, manifest)
    embedding, neighbours = write_similarity(matrix, obs_order, tables_dir, manifest)

    figures_dir = outdir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    make_figures(figures_dir, ranked, readouts, heatmap, embedding, gene_rows, detail, manifest)

    write_explorer_data(
        outdir, summaries, ranked, gene_rows, readouts, heatmap, embedding, neighbours,
        info, detail, manifest,
    )

    if detail == "screen" and len(summaries) > REPLICATE_MATRIX_LIMIT:
        manifest.warn(
            f"{len(summaries)} predictions: per-replicate matrices were not written. "
            "Rebuild them from raw/generations if you need them."
        )

    provenance = json.loads(Path(args.provenance).read_text()) if args.provenance else {}
    provenance.setdefault("assets", store.provenance())
    provenance["research_use_only"] = True
    manifest.write(provenance=provenance)
    write_readme(outdir, info, detail, len(summaries), readouts)
    print(f"Aggregated {len(summaries)} predictions ({detail} output).")
    return 0


def _within_top(row: dict, top_n: int) -> bool:
    rank = row.get("consensus_rank")
    return rank is None or rank < top_n or row.get("is_readout")


def readout_long(summaries: list[dict], readouts: list[str]) -> list[dict]:
    rows = []
    for summary in summaries:
        for gene in readouts:
            rows.append({
                "prediction_id": summary["prediction_id"],
                "control_id": summary["control_id"],
                "readout": gene,
                "mean_lfc": summary.get(f"{gene}_mean_lfc"),
                "sd_lfc": summary.get(f"{gene}_sd_lfc"),
                "mean_residual": summary.get(f"{gene}_mean_residual"),
                "frac_up": summary.get(f"{gene}_frac_up"),
                "frac_down": summary.get(f"{gene}_frac_down"),
                "baseline_only": summary.get(f"{gene}_baseline_only"),
                "t": summary.get(f"{gene}_t"),
                "reference_z": summary.get(f"{gene}_reference_z"),
                "z": summary.get(f"{gene}_z"),
            })
    return rows or [{"prediction_id": s["prediction_id"], "control_id": s["control_id"],
                     "readout": None, "mean_lfc": None, "sd_lfc": None, "mean_residual": None,
                     "frac_up": None, "frac_down": None, "baseline_only": None, "t": None,
                     "reference_z": None, "z": None} for s in summaries[:1]]


def write_residuals(scored: Path, tables_dir: Path, genes: list[str]):
    """Write the long-form residual table as sorted parquet parts, and build the matrix.

    Each shard becomes one part, sorted by prediction_id inside itself, so a reader picks a
    part from the manifest's key ranges and then a row group inside it. A global sort would
    need the whole table in memory; at 20,000 predictions that is tens of gigabytes for no
    extra benefit.
    """
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    import scipy.sparse as sp

    part_dir = tables_dir / "residuals_long"
    part_dir.mkdir(parents=True, exist_ok=True)
    gene_index = {g: i for i, g in enumerate(genes)}

    obs_order: list[str] = []
    indptr, indices, data = [0], [], []
    parts, total_rows, total_bytes = [], 0, 0

    for path in sorted(scored.glob("*.residuals.jsonl")):
        rows = read_jsonl(path)
        if not rows:
            continue
        frame = pd.DataFrame(rows).sort_values("prediction_id", kind="stable")
        part_path = part_dir / path.name.replace(".residuals.jsonl", ".parquet")
        pq.write_table(
            pa.Table.from_pandas(frame, preserve_index=False), part_path,
            compression=APP_COMPRESSION, row_group_size=ROW_GROUP_SIZE, write_statistics=True,
        )
        total_rows += len(frame)
        total_bytes += part_path.stat().st_size
        parts.append({
            "path": str(part_path.relative_to(tables_dir.parent)),
            "rows": int(len(frame)),
            "bytes": part_path.stat().st_size,
            "min": str(frame["prediction_id"].iloc[0]),
            "max": str(frame["prediction_id"].iloc[-1]),
        })

        for prediction_id, group in frame.groupby("prediction_id", sort=True):
            obs_order.append(str(prediction_id))
            cols = [gene_index[g] for g in group["gene"] if g in gene_index]
            values = [v for g, v in zip(group["gene"], group["residual_mean"]) if g in gene_index]
            order = np.argsort(cols)
            indices.extend(np.asarray(cols)[order].tolist())
            data.extend(np.asarray(values, dtype=np.float32)[order].tolist())
            indptr.append(len(indices))

    matrix = sp.csr_matrix(
        (np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32),
         np.asarray(indptr, dtype=np.int64)),
        shape=(len(obs_order), len(genes)),
    )
    entry = {
        "path": str(part_dir.relative_to(tables_dir.parent)),
        "format": "parquet-dataset",
        "compression": APP_COMPRESSION,
        "rows": total_rows,
        "bytes": total_bytes,
        "index_column": "prediction_id",
        "parts": parts,
        "description": (
            "Every gene the model called, long form. Read one part and one row group per "
            "prediction instead of the whole prediction matrix."
        ),
    }
    return entry, obs_order, matrix


def write_predictions_h5ad(path: Path, summaries, obs_order, matrix, genes, info) -> None:
    import anndata as ad
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    by_id = {s["prediction_id"]: s for s in summaries}
    obs = pd.DataFrame([by_id[pid] for pid in obs_order]).set_index("prediction_id")
    adata = ad.AnnData(X=matrix, obs=h5ad_obs(obs),
                       var=pd.DataFrame(index=pd.Index(genes, name="gene")))
    adata.uns["decoder"] = info.name
    adata.uns["x_is"] = "mean residual across replicates; exactly 0 for genes never called"
    adata.uns["research_use_only"] = RESEARCH_USE_NOTICE
    adata.write_h5ad(path, compression="gzip")


def write_heatmap(matrix, obs_order, genes, tables_dir, manifest):
    """Top predictions by residual norm against the most variable residual genes."""
    if matrix.shape[0] == 0:
        return None
    norms = np.asarray(np.abs(matrix).sum(axis=1)).ravel()
    rows = np.argsort(-norms)[:HEATMAP_PREDICTIONS]
    block = matrix[rows].toarray()
    variance = block.var(axis=0)
    cols = np.argsort(-variance)[:HEATMAP_GENES]
    values = block[:, cols]

    long_rows = [
        {"prediction_id": obs_order[r], "gene": genes[c], "residual": round(float(values[i, j]), 6)}
        for i, r in enumerate(rows)
        for j, c in enumerate(cols)
    ]
    manifest.add(write_table(
        long_rows, tables_dir / "heatmap_long", sort_by=["prediction_id", "gene"],
        index_column="prediction_id", csv_copy=False, compression=BULK_COMPRESSION,
        description="Long-form heatmap data, for dashboards",
    ))
    return {
        "predictions": [obs_order[r] for r in rows],
        "genes": [genes[c] for c in cols],
        "values": values,
    }


def write_similarity(matrix, obs_order, tables_dir, manifest):
    """Embed residual signatures and find each prediction's nearest neighbours."""
    if matrix.shape[0] < 3:
        return None, {}
    from sklearn.decomposition import TruncatedSVD
    from sklearn.neighbors import NearestNeighbors

    components = min(50, matrix.shape[0] - 1, matrix.shape[1] - 1)
    embedding = TruncatedSVD(n_components=components, random_state=0).fit_transform(matrix)

    k = min(NEIGHBOURS + 1, len(obs_order))
    finder = NearestNeighbors(n_neighbors=k, metric="cosine").fit(embedding)
    distances, indices = finder.kneighbors(embedding)

    neighbours, rows = {}, []
    for i, prediction_id in enumerate(obs_order):
        entries = [
            (obs_order[j], round(float(1.0 - d), 4))
            for j, d in zip(indices[i][1:], distances[i][1:])
        ]
        neighbours[prediction_id] = entries
        rows.extend(
            {"prediction_id": prediction_id, "rank": rank, "neighbour_id": nid, "similarity": sim}
            for rank, (nid, sim) in enumerate(entries, start=1)
        )

    manifest.add(write_table(
        rows, tables_dir / "neighbors", sort_by=["prediction_id", "rank"],
        index_column="prediction_id", csv_copy=False,
        description="Nearest neighbours by cosine similarity of the residual signature",
    ))
    manifest.add(write_table(
        [{"prediction_id": pid, "pc1": round(float(embedding[i, 0]), 5),
          "pc2": round(float(embedding[i, 1]), 5)} for i, pid in enumerate(obs_order)],
        tables_dir / "similarity", index_column="prediction_id",
        description="Two-component embedding of residual signatures",
    ))
    return embedding, neighbours


def make_figures(figures_dir, ranked, readouts, heatmap, embedding, gene_rows, detail, manifest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if readouts:
        key = f"{readouts[0]}_z"
        values = [r[key] for r in ranked if r.get(key) is not None]
        if values:
            figure, axes = plt.subplots(figsize=(8, 4))
            axes.plot(range(len(values)), values, linewidth=1)
            axes.axhline(0, color="#888888", linewidth=0.8)
            axes.set_xlabel("Prediction, ranked")
            axes.set_ylabel(f"{readouts[0]} z-score")
            axes.set_title(f"{readouts[0]} readout across the run")
            figure.tight_layout()
            path = figures_dir / "readout_waterfall.png"
            figure.savefig(path, dpi=150)
            plt.close(figure)
            manifest.add_file(path, f"{readouts[0]} z-score for every prediction")

    if heatmap is not None and heatmap["values"].size:
        figure, axes = plt.subplots(figsize=(10, 8))
        limit = float(np.abs(heatmap["values"]).max()) or 1.0
        axes.imshow(heatmap["values"], aspect="auto", cmap="PuOr_r", vmin=-limit, vmax=limit)
        axes.set_xlabel(f"{len(heatmap['genes'])} most variable residual genes")
        axes.set_ylabel(f"{len(heatmap['predictions'])} strongest predictions")
        axes.set_title("Residual expression")
        figure.tight_layout()
        path = figures_dir / "screen_heatmap.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        manifest.add_file(path, "Residual heatmap")

    if embedding is not None:
        figure, axes = plt.subplots(figsize=(6, 6))
        axes.scatter(embedding[:, 0], embedding[:, 1], s=8, alpha=0.6)
        axes.set_xlabel("Component 1")
        axes.set_ylabel("Component 2")
        axes.set_title("Predictions by residual signature")
        figure.tight_layout()
        path = figures_dir / "similarity_map.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        manifest.add_file(path, "Embedding of residual signatures")

    if detail != "targeted":
        return
    by_prediction: dict[str, list[dict]] = {}
    for row in gene_rows:
        by_prediction.setdefault(row["prediction_id"], []).append(row)
    for prediction_id in list(by_prediction)[:MAX_PREDICTION_FIGURES]:
        rows = sorted(
            (r for r in by_prediction[prediction_id] if r["direction"] != "none"),
            key=lambda r: -abs(r["residual_mean"] or 0.0),
        )[:20]
        if not rows:
            continue
        figure, axes = plt.subplots(figsize=(6, max(2.5, 0.25 * len(rows))))
        values = [r["residual_mean"] or 0.0 for r in rows][::-1]
        labels = [r["gene"] for r in rows][::-1]
        axes.barh(range(len(values)), values,
                  color=["#7b3294" if v < 0 else "#008837" for v in values])
        axes.set_yticks(range(len(values)))
        axes.set_yticklabels(labels, fontsize=7)
        axes.axvline(0, color="#444444", linewidth=0.8)
        axes.set_xlabel("Mean residual")
        axes.set_title(prediction_id, fontsize=8)
        figure.tight_layout()
        figure.savefig(figures_dir / f"top_genes_{prediction_id}.svg")
        plt.close(figure)


def write_explorer_data(outdir, summaries, ranked, gene_rows, readouts, heatmap, embedding,
                        neighbours, info, detail, manifest) -> None:
    """Write the Explorer's JS data files.

    Loaded with <script> tags rather than fetch so the same folder also opens from file://
    after a download, where fetch would be blocked by the browser's origin rules.
    """
    data_dir = outdir / "explorer" / "data"
    (data_dir / "pert").mkdir(parents=True, exist_ok=True)

    def write_js(path: Path, assignment: str, payload) -> None:
        path.write_text(f"{assignment} = {json.dumps(payload, default=_plain)};\n",
                        encoding="utf-8")

    columns = [
        {"key": "prediction_id", "label": "Prediction", "type": "text"},
        {"key": "label", "label": "Perturbation", "type": "text"},
        {"key": "type", "label": "Type", "type": "text"},
        {"key": "control_id", "label": "Control", "type": "text"},
        {"key": "jaccard_top50", "label": "Replicate agreement", "type": "num", "digits": 2},
        {"key": "frac_truncated", "label": "Truncated", "type": "num", "digits": 2},
    ]
    for gene in readouts:
        columns.append({"key": f"{gene}_z", "label": f"{gene} z", "type": "num", "digits": 2})
        columns.append({"key": f"{gene}_mean_residual", "label": f"{gene} residual",
                        "type": "num", "digits": 3})

    write_js(data_dir / "table.js", "window.CG_TABLE", {
        "columns": columns,
        "rows": [[row.get(c["key"]) for c in columns] for row in ranked],
    })

    by_prediction: dict[str, dict] = {}
    gene_by_prediction: dict[str, list[dict]] = {}
    for row in gene_rows:
        gene_by_prediction.setdefault(row["prediction_id"], []).append(row)
    for summary in summaries:
        pid = summary["prediction_id"]
        rows = gene_by_prediction.get(pid, [])
        by_prediction[pid] = {
            "label": summary.get("label"),
            "type": summary.get("type"),
            "control_id": summary.get("control_id"),
            "n_replicates": summary.get("n_replicates"),
            "frac_truncated": summary.get("frac_truncated"),
            "jaccard_top50": summary.get("jaccard_top50"),
            "median_list_length": summary.get("median_list_length"),
            "up": _direction_rows(rows, "up"),
            "down": _direction_rows(rows, "down"),
            "readouts": [
                {
                    "gene": gene,
                    "mean_lfc": summary.get(f"{gene}_mean_lfc"),
                    "sd_lfc": summary.get(f"{gene}_sd_lfc"),
                    "mean_residual": summary.get(f"{gene}_mean_residual"),
                    "t": summary.get(f"{gene}_t"),
                    "z": summary.get(f"{gene}_z"),
                    "baseline_only": summary.get(f"{gene}_baseline_only"),
                    "frac_up": summary.get(f"{gene}_frac_up"),
                    "frac_down": summary.get(f"{gene}_frac_down"),
                }
                for gene in readouts
            ],
            "neighbors": [list(n) for n in (neighbours or {}).get(pid, [])],
            "inputs": {},
        }

    order = [row["prediction_id"] for row in ranked]
    for shard_index in range(0, len(order), EXPLORER_SHARD):
        chunk = order[shard_index:shard_index + EXPLORER_SHARD]
        payload = {pid: by_prediction[pid] for pid in chunk if pid in by_prediction}
        number = shard_index // EXPLORER_SHARD
        path = data_dir / "pert" / f"{number:04d}.js"
        path.write_text(
            f"window.CG_REGISTER({number}, {json.dumps(payload, default=_plain)});\n",
            encoding="utf-8",
        )

    if heatmap is not None:
        write_js(data_dir / "heatmap.js", "window.CG_HEATMAP", {
            "predictions": heatmap["predictions"],
            "genes": heatmap["genes"],
            "values": [[round(float(v), 4) for v in row] for row in heatmap["values"]],
        })

    write_js(data_dir / "summary.js", "window.CG_SUMMARY", {
        "schema_version": 1,
        "mode": "predict",
        "decoder": info.name,
        "decoder_description": info.description,
        "n_predictions": len(summaries),
        "n_controls": len({s["control_id"] for s in summaries}),
        "readout_genes": readouts,
        "output_detail": detail,
        "pages": ["overview", "table", "detail"]
                 + (["heatmap"] if heatmap is not None else []) + ["methods"],
        "research_use_notice": RESEARCH_USE_NOTICE,
        "warnings": manifest.warnings,
        "files": [{"path": f["path"], "bytes": f.get("bytes"),
                   "description": f.get("description", "")} for f in manifest.files],
    })
    manifest.add_file(data_dir / "summary.js", "Explorer run summary", fmt="js")


def _direction_rows(rows: list[dict], direction: str) -> list[list]:
    selected = sorted(
        (r for r in rows if r["direction"] == direction),
        key=lambda r: (r["consensus_rank"] if r["consensus_rank"] is not None else 1e9),
    )[:50]
    return [
        [r["gene"], r["consensus_rank"], r["call_freq"], r["residual_mean"], r["residual_sd"],
         r["lfc_mean"]]
        for r in selected
    ]


def _plain(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value)}")


def write_readme(outdir: Path, info, detail: str, n_predictions: int, readouts: list[str]) -> None:
    (outdir / "README.md").write_text(
        f"""# CellGemma predictions

{RESEARCH_USE_NOTICE}

{n_predictions} predictions, decoder `{info.name}` ({info.dataset}), {detail} output.

## Where to start

Open `index.html` through Visualize -> Web Viewer for the CellGemma Explorer. Everything it
shows is also in the tables below.

## Files

| Path | What it holds |
|---|---|
| `tables/screen_ranking.{{parquet,csv}}` | One row per prediction, sorted by the primary readout |
| `tables/top_genes.{{parquet,csv}}` | Top genes per direction, plus every readout gene |
| `tables/readout_scores.{{parquet,csv}}` | Readout statistics, long form |
| `tables/residuals_long/` | Every called gene, long form, as sorted parquet parts |
| `tables/neighbors.parquet`, `tables/similarity.parquet` | Nearest neighbours and the embedding |
| `predictions/predictions.h5ad` | Residual matrix, sparse, with the control vectors in `uns` |
| `raw/generations/` | The model's raw output: the record of truth for this run |
| `figures/` | Static figures |
| `_index.json` | Machine-readable index of every file, including parquet row groups |
| `provenance.json` | Model revision, container digests, sampling settings, seeds |

## Reading the numbers

**Rank on the residual, not on total log-fold change.** Every prediction made with one
decoder carries that decoder's dataset-wide mean shift, which dominates total LFC. The
residual is the part specific to the perturbation. Total LFC is the absolute predicted
state, and is the right quantity when you want "what does this cell look like afterwards".

**The replicate SD is model sampling variation, not biology.** Replicates are repeated
samples from the model at temperature 0.7 on the same prompt. A small SD means the model is
consistent, not that the effect is reproducible in cells.

**A blank `z` means the gene was never called.** Its residual is exactly zero by
construction. That is a prediction of no change, not a small measured change, so it is left
out of the ranking rather than placed in the middle of it.

**Predictions are pseudobulk.** They describe the average response of a population, not
cell-to-cell variation.

{"Readout genes: " + ", ".join(readouts) if readouts else "No readout genes were set, so the run has no ranking column."}

## Citation

{CITATION}
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
