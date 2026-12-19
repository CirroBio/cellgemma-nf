"""Build a synthetic assets directory: random weights, three control cells, a tiny tokenizer.

Nothing here is CellGemma. The weights are random and the "genes" are GENE000..GENE299, so
no output of a run against these assets means anything biologically. What it does give is a
staged assets directory of the right shape, which is what the entry-point scripts and the
Nextflow modules need in order to be exercised without the real 15.6 GB model.

Used by ``tests/test_end_to_end.py``, and runnable to stage ``tests/data`` for
``nextflow run . -profile test``::

    python tests/fixtures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

N_GENES = 300
LIBRARY_DEPTH = 1543  # the published tahoe depth, so the decoder config is self-consistent
N_CONTROL_CELLS = 3
CONTROL_VALUE = "DMSO"  # the control arm of the synthetic counts
HIDDEN = 32
FEATURE_DIM = 13  # 12 decoder features plus the scalar baseline


def decoder_weights(seed: int = 0) -> dict[str, np.ndarray]:
    """One ExpressionDecoder's tensors, random. Saved under both BatchNorm key spellings."""
    rng = np.random.default_rng(seed)
    weights: dict[str, np.ndarray] = {}
    for prefix in ("bn0", "mlp.0"):
        weights[f"{prefix}.weight"] = rng.uniform(0.5, 1.5, FEATURE_DIM).astype(np.float32)
        weights[f"{prefix}.bias"] = rng.normal(0, 0.1, FEATURE_DIM).astype(np.float32)
        weights[f"{prefix}.running_mean"] = rng.normal(0, 1, FEATURE_DIM).astype(np.float32)
        weights[f"{prefix}.running_var"] = rng.uniform(0.5, 2.0, FEATURE_DIM).astype(np.float32)
    dims = [FEATURE_DIM, HIDDEN, HIDDEN, HIDDEN, 1]
    for layer, (fan_in, fan_out) in zip((1, 3, 5, 7), zip(dims[:-1], dims[1:])):
        weights[f"mlp.{layer}.weight"] = rng.normal(0, 0.3, (fan_out, fan_in)).astype(np.float32)
        weights[f"mlp.{layer}.bias"] = rng.normal(0, 0.05, fan_out).astype(np.float32)
    return weights


def build_assets(root: Path, *, seed: int = 7) -> Path:
    """Write a complete assets directory at ``root`` and return it."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    root = Path(root)
    rng = np.random.default_rng(seed)
    genes = [f"GENE{i:03d}" for i in range(N_GENES)]

    decoder_dir = root / "decoders" / "tahoe"
    decoder_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: np.ascontiguousarray(v) for k, v in decoder_weights(seed=5).items()},
        str(decoder_dir / "model.safetensors"),
    )
    (decoder_dir / "config.json").write_text(
        json.dumps({"input_dim": 12, "hidden_dims": [HIDDEN, HIDDEN, HIDDEN]}), encoding="utf-8"
    )
    (decoder_dir / "mean_delta_global.json").write_text(
        json.dumps({g: float(rng.normal(0, 0.05)) for g in genes}), encoding="utf-8"
    )

    cells = []
    for index in range(N_CONTROL_CELLS):
        counts = rng.poisson(rng.gamma(0.5, 2.0, N_GENES)) + 1
        expression = np.log1p(counts / counts.sum() * LIBRARY_DEPTH).astype(np.float32)
        cells.append({"cell_id": f"cell{index}", "expression": [float(v) for v in expression]})
    (root / "controls_sample.json").write_text(
        json.dumps({"tahoe": {"cell_line": "FAKE", "cell_line_id": "CVCL_FAKE",
                              "genes": genes, "cells": cells}}),
        encoding="utf-8",
    )

    (root / "kg_sentences.json").write_text(
        json.dumps({g: f"{g}\n{g} functional {genes[(i + 1) % N_GENES]}"
                    for i, g in enumerate(genes)}),
        encoding="utf-8",
    )

    # A WordLevel tokenizer over the gene symbols and the template's own words. It is not
    # CellGemma's tokenizer; it only has to turn a prompt into ids and back again.
    words = genes + [
        "<bos>", "<|turn>", "<turn|>", "user", "model", "Source:", "Target:", "Mean",
        "Global", "prediction:", "Gene", "knockdown:", "Drug", "name:", "SMILES:",
        "Concentration:", "functional", "[UNK]",
    ]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(dict.fromkeys(words))},
                                           unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(root / "tokenizer.json"))
    return root


def build_perturbations(path: Path, n: int = 6) -> Path:
    path = Path(path)
    path.write_text(
        "id,type,genes\n" + "".join(f"kd{i},knockdown,GENE{i:03d}\n" for i in range(n)),
        encoding="utf-8",
    )
    return path


def build_counts(path: Path, *, n_cells: int = 4000, seed: int = 3) -> Path:
    """A raw-count .h5ad over the same synthetic genes, for the profiles and evaluate modes.

    Two cell lines, a DMSO control arm and 24 drug arms. Counts are drawn per treatment so
    the arms genuinely differ, which is what the pseudobulk and differential steps need in
    order to have anything to find.

    The sizes are set by what the steps refuse to run on. DMSO takes a fifth of the cells,
    which leaves about 400 per cell line - above BUILD_PROFILES' 50-cell floor and its
    200-cell warning. Each drug arm gets about 130 cells, enough for the three pseudobulks
    of 20 that TRAIN_DECODER needs per condition, and 24 arms clears its 20-condition
    minimum.
    """
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp

    path = Path(path)
    rng = np.random.default_rng(seed)
    genes = [f"GENE{i:03d}" for i in range(N_GENES)]
    drugs = [f"drug{i:02d}" for i in range(24)]
    treatments = [CONTROL_VALUE] + drugs
    weights = np.array([0.2] + [0.8 / len(drugs)] * len(drugs))

    obs = pd.DataFrame({
        "cell_line": rng.choice(["lineA", "lineB"], n_cells),
        "treatment": rng.choice(treatments, n_cells, p=weights),
    }, index=[f"cell{i:04d}" for i in range(n_cells)])

    # One shifted mean per treatment, so the arms are genuinely different.
    shifts = {t: rng.normal(0, 0.4, N_GENES) for t in treatments}
    rates = np.vstack([np.exp(rng.normal(0.5, 0.8, N_GENES) + shifts[t]) for t in obs["treatment"]])
    counts = rng.poisson(rates).astype(np.float32)

    ad.AnnData(
        X=sp.csr_matrix(counts), obs=obs,
        var=pd.DataFrame(index=pd.Index(genes, name="gene")),
    ).write_h5ad(path)
    return path


def build_perturbation_map(path: Path, n: int = 24) -> Path:
    """What each drug arm of the synthetic counts is, for the evaluate mode.

    The one file does two jobs: VALIDATE_PERTURBATIONS reads ``id``, ``type`` and ``genes``
    to build the prompts, and EVALUATE reads ``label`` to find the observed cells carrying
    each perturbation. ``label`` is the value in the obs column, which here is the arm name.
    """
    path = Path(path)
    path.write_text(
        "label,id,type,genes\n"
        + "".join(f"drug{i:02d},drug{i:02d},knockdown,GENE{i:03d}\n" for i in range(n)),
        encoding="utf-8",
    )
    return path


if __name__ == "__main__":
    data = Path(__file__).resolve().parent / "data"
    data.mkdir(exist_ok=True)
    build_assets(data / "assets")
    build_perturbations(data / "perturbations.csv")
    build_counts(data / "counts.h5ad")
    build_perturbation_map(data / "perturbation_map.csv")
    print(f"Staged synthetic assets, perturbations and counts in {data}")
