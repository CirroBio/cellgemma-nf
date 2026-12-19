#!/usr/bin/env python3
"""Turn a user's unperturbed cells into CellGemma control profiles.

This is the cheap half of the work and it runs on CPU, so a user can check that their data
is usable - gene symbols found, coverage high enough, enough cells per group - before
paying for a GPU. A profile is tied to one decoder, because the decoder sets both the gene
list and the library depth the counts are normalized to.

Writes:
    controls/control_profiles.h5ad    all profiles, one row each
    controls/profiles/<id>.json       the input format a predict run takes
    controls/control_qc.csv           per profile: cells, depth, coverage, pass/fail
    controls/gene_mapping.csv         how the input's symbols mapped to the decoder's
    controls/profile_correlation.csv  profile-to-profile Pearson, to spot outliers
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from cellgemma_cirro import RESEARCH_USE_NOTICE, counts as counts_io
from cellgemma_cirro import decoders, genes as genes_mod
from cellgemma_cirro.manifest import Manifest
from cellgemma_cirro.tables import h5ad_obs, write_table
from cellgemma_kit.hub import AssetStore
from cellgemma_kit.preprocess import check_raw_counts, profiles_from_counts

# No minimum is published. These are the pipeline's own guardrails: below 50 cells a pooled
# profile's top-1,000 ranking is dominated by sampling noise in the tail.
MIN_CELLS_FAIL = 50
MIN_CELLS_WARN = 200


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help=".h5ad or 10x .h5 with raw counts")
    parser.add_argument("--decoders", default="", help="Comma-separated decoder names")
    parser.add_argument("--custom-decoder")
    parser.add_argument("--library-depth", type=int)
    parser.add_argument("--pseudobulk-k", type=int)
    parser.add_argument("--symbol-column")
    parser.add_argument("--counts-layer")
    parser.add_argument("--use-raw", action="store_true")
    parser.add_argument("--control-filter-column")
    parser.add_argument("--control-filter-values", default="")
    parser.add_argument("--group-by", default="", help="Comma-separated obs columns")
    parser.add_argument("--profile-mode", choices=["pool", "micro", "kmeans"], default="pool")
    parser.add_argument("--micro-k", type=int)
    parser.add_argument("--max-profiles", type=int, default=20)
    parser.add_argument("--min-cells", type=int, default=MIN_CELLS_FAIL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=".")
    return parser.parse_args()


def split_list(value: str) -> list[str]:
    return [v.strip() for v in (value or "").split(",") if v.strip()]


def group_cells(obs, group_by: list[str]) -> list[tuple[str, np.ndarray]]:
    """Split cell indices by the values of one or more obs columns."""
    if not group_by:
        return [("all", np.arange(len(obs)))]
    missing = [c for c in group_by if c not in obs.columns]
    if missing:
        raise SystemExit(
            f"group_by names columns that obs does not have: {', '.join(missing)}. "
            f"Columns present: {', '.join(map(str, obs.columns))}"
        )
    labels = obs[group_by].astype(str).agg("-".join, axis=1) if len(group_by) > 1 \
        else obs[group_by[0]].astype(str)
    out = []
    for value in sorted(set(labels)):
        out.append((str(value), np.flatnonzero((labels == value).to_numpy())))
    return out


def main() -> int:
    args = parse_args()
    outdir = Path(args.out_dir)
    controls_dir = outdir / "controls"
    (controls_dir / "profiles").mkdir(parents=True, exist_ok=True)

    names = split_list(args.decoders)
    if args.custom_decoder:
        infos = [decoders.resolve(None, args.custom_decoder, args.library_depth, args.pseudobulk_k)]
    elif names:
        infos = [decoders.resolve(name) for name in names]
    else:
        raise SystemExit("Choose at least one decoder, or give a custom decoder directory.")

    store = AssetStore.from_env()
    data = counts_io.read_counts(
        args.input,
        layer=args.counts_layer,
        use_raw=args.use_raw,
        filter_column=args.control_filter_column,
        filter_values=split_list(args.control_filter_values),
    )
    check_raw_counts(data.X)

    groups = group_cells(data.obs, split_list(args.group_by))
    manifest = Manifest(
        "profiles",
        outdir,
        input=Path(args.input).name,
        n_cells=int(data.n_obs),
        decoders=[i.name for i in infos],
        profile_mode=args.profile_mode,
    )

    qc_rows, mapping_rows, profiles, expressions = [], [], [], []
    for info in infos:
        decoder_genes = store.decoder(info).genes
        symbols, report = genes_mod.prepare(
            data.var, data.var_names, decoder_genes, info.name, args.symbol_column
        )
        if report["warning"]:
            manifest.warn(report["warning"])
        present = set(symbols)
        mapping_rows.extend(
            {"decoder": info.name, "gene": g, "present_in_input": g in present}
            for g in decoder_genes
        )

        for label, idx in groups:
            if len(idx) < args.min_cells:
                qc_rows.append({
                    "profile_id": f"{info.name}-{label}", "decoder": info.name, "group": label,
                    "n_cells": int(len(idx)), "pass": False,
                    "fail_reasons": f"only {len(idx)} cells, minimum is {args.min_cells}",
                    **{k: report[k] for k in ("decoder_genes_matched", "decoder_gene_coverage")},
                })
                manifest.warn(f"Group {label!r} has {len(idx)} cells and was skipped.")
                continue

            built = profiles_from_counts(
                data.X[idx],
                symbols,
                info,
                mode=args.profile_mode,
                k=args.micro_k,
                max_profiles=args.max_profiles,
                seed=args.seed,
                store=store,
                id_prefix=f"{info.name}-{label}",
                check_counts=False,  # already checked once for the whole matrix
            )
            for profile in built:
                profile.metadata.update(group=label, group_by=split_list(args.group_by))
                profile.save(controls_dir / "profiles" / f"{profile.cell_id}.json")
                profiles.append(profile)
                expressions.append(profile.expression)
                meta = profile.metadata
                qc_rows.append({
                    "profile_id": profile.cell_id,
                    "decoder": info.name,
                    "group": label,
                    "n_cells": meta["n_cells"],
                    "raw_library_size": meta["raw_library_size"],
                    "target_library_depth": meta["target_library_depth"],
                    "decoder_genes_matched": meta["decoder_genes_matched"],
                    "decoder_gene_coverage": meta["decoder_gene_coverage"],
                    "fraction_counts_in_decoder_genes": meta["fraction_counts_in_decoder_genes"],
                    "nonzero_genes": meta["nonzero_genes"],
                    "pass": True,
                    "fail_reasons": "",
                })
                if meta["n_cells"] < MIN_CELLS_WARN and args.profile_mode == "pool":
                    manifest.warn(
                        f"Profile {profile.cell_id} pools only {meta['n_cells']} cells; "
                        f"below {MIN_CELLS_WARN} the ranking of weakly expressed genes is noisy."
                    )

    if not profiles:
        raise SystemExit(
            "No control profile could be built. Every group was below the minimum cell count; "
            "lower min_cells, widen the control filter, or group by fewer columns."
        )

    write_anndata(profiles, expressions, controls_dir / "control_profiles.h5ad")
    manifest.add_file(controls_dir / "control_profiles.h5ad", "All control profiles, one row each")
    manifest.add(write_table(qc_rows, controls_dir / "control_qc",
                             description="Per-profile QC and pass/fail"))
    manifest.add(write_table(mapping_rows, controls_dir / "gene_mapping", csv_copy=True,
                             compression="zstd",
                             description="Which decoder genes were present in the input"))
    manifest.add(write_table(correlation_rows(profiles, expressions),
                             controls_dir / "profile_correlation",
                             description="Pearson correlation between profiles"))
    for profile in profiles:
        manifest.add_file(controls_dir / "profiles" / f"{profile.cell_id}.json",
                          f"Control profile for {profile.decoder}", fmt="json")

    write_explorer_data(outdir, qc_rows, infos, args, manifest)
    manifest.write(provenance={"assets": store.provenance(), "seed": args.seed})
    print(f"Built {len(profiles)} control profiles across {len(infos)} decoder(s).")
    return 0


def write_explorer_data(outdir: Path, qc_rows: list[dict], infos, args, manifest) -> None:
    """Data files for the Explorer, which the EXPLORER step copies the site next to."""
    data_dir = outdir / "explorer" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    columns = [
        {"key": "profile_id", "label": "Profile", "type": "text"},
        {"key": "decoder", "label": "Decoder", "type": "text"},
        {"key": "group", "label": "Group", "type": "text"},
        {"key": "n_cells", "label": "Cells", "type": "num", "digits": 0},
        {"key": "decoder_gene_coverage", "label": "Gene coverage", "type": "num", "digits": 3},
        {"key": "fraction_counts_in_decoder_genes", "label": "Counts kept", "type": "num", "digits": 3},
        {"key": "nonzero_genes", "label": "Non-zero genes", "type": "num", "digits": 0},
        {"key": "pass", "label": "Pass", "type": "text"},
        {"key": "fail_reasons", "label": "Reason", "type": "text"},
    ]
    (data_dir / "controls.js").write_text(
        "window.CG_CONTROLS = " + json.dumps({
            "columns": columns,
            "rows": [[row.get(c["key"]) for c in columns] for row in qc_rows],
        }) + ";\n",
        encoding="utf-8",
    )
    (data_dir / "summary.js").write_text(
        "window.CG_SUMMARY = " + json.dumps({
            "schema_version": 1,
            "mode": "profiles",
            "decoder": ", ".join(i.name for i in infos),
            "decoder_description": "; ".join(i.description for i in infos),
            "n_predictions": 0,
            "n_controls": sum(1 for row in qc_rows if row.get("pass")),
            "readout_genes": [],
            "output_detail": "targeted",
            "profile_mode": args.profile_mode,
            "pages": ["overview", "controls", "methods"],
            "research_use_notice": RESEARCH_USE_NOTICE,
            "warnings": manifest.warnings,
            "files": [{"path": f["path"], "bytes": f.get("bytes"),
                       "description": f.get("description", "")} for f in manifest.files],
        }) + ";\n",
        encoding="utf-8",
    )
    manifest.add_file(data_dir / "summary.js", "Explorer run summary", fmt="js")


def write_anndata(profiles, expressions, path: Path) -> None:
    import anndata as ad
    import pandas as pd

    by_decoder = {p.decoder for p in profiles}
    if len(by_decoder) > 1:
        # Gene lists differ between decoders, so one matrix cannot hold them all. Keep the
        # h5ad for the single-decoder case and let the per-profile JSON carry the rest.
        chosen = sorted(by_decoder)[0]
        keep = [i for i, p in enumerate(profiles) if p.decoder == chosen]
        profiles = [profiles[i] for i in keep]
        expressions = [expressions[i] for i in keep]

    obs = pd.DataFrame(
        [{"profile_id": p.cell_id, "decoder": p.decoder, **p.metadata} for p in profiles]
    ).set_index("profile_id")
    var = pd.DataFrame(index=pd.Index(profiles[0].genes, name="gene"))
    adata = ad.AnnData(X=np.vstack(expressions).astype(np.float32), obs=h5ad_obs(obs), var=var)
    adata.uns["normalization"] = "log1p of counts normalized to the decoder library depth"
    adata.write_h5ad(path, compression="gzip")


def correlation_rows(profiles, expressions) -> list[dict]:
    """Pearson between every pair of profiles sharing a decoder."""
    rows = []
    for (i, a), (j, b) in itertools.combinations(enumerate(profiles), 2):
        if a.decoder != b.decoder:
            continue
        r = float(np.corrcoef(expressions[i], expressions[j])[0, 1])
        rows.append({"decoder": a.decoder, "profile_a": a.cell_id, "profile_b": b.cell_id,
                     "pearson": round(r, 5)})
    return rows or [{"decoder": profiles[0].decoder, "profile_a": profiles[0].cell_id,
                     "profile_b": profiles[0].cell_id, "pearson": 1.0}]


if __name__ == "__main__":
    raise SystemExit(main())
