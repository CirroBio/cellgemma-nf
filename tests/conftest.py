"""Shared fixtures.

Modified from upstream cellgemma-mlx: ``AssetStore`` now resolves a staged directory rather
than the Hugging Face cache, and ``DecoderAssets`` carries its ``DecoderInfo``, so the fake
store passes both. Tests marked ``assets`` use the real helper files and only run when
CELLGEMMA_ASSETS_DIR points at a staged copy.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from cellgemma_kit.constants import decoder_info
from cellgemma_kit.hub import AssetStore, DecoderAssets


def random_decoder_weights(seed: int = 0, hidden: int = 32) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    w: dict[str, np.ndarray] = {}
    for prefix in ("bn0", "mlp.0"):
        w[f"{prefix}.weight"] = rng.uniform(0.5, 1.5, 13).astype(np.float32)
        w[f"{prefix}.bias"] = rng.normal(0, 0.1, 13).astype(np.float32)
        w[f"{prefix}.running_mean"] = rng.normal(0, 1, 13).astype(np.float32)
        w[f"{prefix}.running_var"] = rng.uniform(0.5, 2.0, 13).astype(np.float32)
    dims = [13, hidden, hidden, hidden, 1]
    for layer, (i, o) in zip((1, 3, 5, 7), zip(dims[:-1], dims[1:])):
        w[f"mlp.{layer}.weight"] = rng.normal(0, 0.3, (o, i)).astype(np.float32)
        w[f"mlp.{layer}.bias"] = rng.normal(0, 0.05, o).astype(np.float32)
    return w


class FakeStore(AssetStore):
    """200 genes, one decoder ('tahoe') with 3 control cells, KG sentences for every gene."""

    def __init__(self) -> None:
        # Any path keeps __post_init__ from looking for a staged assets directory.
        super().__init__(local_dir=".", model_id="test/fake")
        rng = np.random.default_rng(42)
        self.genes = [f"GENE{i:03d}" for i in range(200)]
        mean = {g: float(rng.normal(0, 0.05)) for g in self.genes}
        self._decoder = DecoderAssets(
            "tahoe",
            {"input_dim": 12, "hidden_dims": [32, 32, 32]},
            random_decoder_weights(),
            mean,
            decoder_info("tahoe"),
        )
        cells = []
        for c in range(3):
            counts = rng.poisson(rng.gamma(0.5, 2.0, len(self.genes)))
            expr = np.log1p(counts / counts.sum() * 1543).astype(np.float32)
            cells.append({"cell_id": f"cell{c}", "expression": expr.tolist()})
        self._controls = {"tahoe": {"cell_line": "FAKE", "cell_line_id": "CVCL_FAKE",
                                    "genes": self.genes, "cells": cells}}
        self._kg = {g: f"{g}\n{g} functional {self.genes[(i + 1) % 200]}"
                    for i, g in enumerate(self.genes)}

    def decoder(self, name) -> DecoderAssets:
        resolved = decoder_info(name)
        if resolved.name != "tahoe":
            raise ValueError("FakeStore only has the tahoe decoder")
        return self._decoder

    def controls(self):
        return self._controls

    def kg_sentences(self):
        return self._kg

    def available_decoders(self):
        return ["tahoe"]

    def provenance(self):
        return {"model_id": self.model_id, "revision": "fake", "assets_dir": "fake"}


@pytest.fixture
def store() -> FakeStore:
    return FakeStore()


@pytest.fixture
def real_store() -> AssetStore:
    assets_dir = os.environ.get("CELLGEMMA_ASSETS_DIR")
    if not assets_dir:
        pytest.skip("set CELLGEMMA_ASSETS_DIR to a staged copy of the CellGemma assets")
    return AssetStore(local_dir=assets_dir)
