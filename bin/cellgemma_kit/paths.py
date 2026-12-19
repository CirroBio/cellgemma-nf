"""Locate the staged CellGemma files.

Modified from the upstream cellgemma-mlx module, which resolved a developer's local
``models/`` folder and fell back to the Hugging Face cache. Inside the pipeline every file
is staged from S3 by Nextflow, and the containers run with ``HF_HUB_OFFLINE=1``: there is
no download path, and a missing file is a staging bug that must fail loudly.

Two directories, kept apart so CPU tasks stage ~150 MB rather than 15.6 GB:

* ``CELLGEMMA_ASSETS_DIR`` - decoders, ``controls_sample.json``, ``kg_sentences.json``,
  ``tokenizer.json``. Staged by every task.
* ``CELLGEMMA_MODEL_DIR`` - the weights and their tokenizer. Staged by GPU tasks only.
"""

from __future__ import annotations

import os
from pathlib import Path

ASSETS_ENV = "CELLGEMMA_ASSETS_DIR"
MODEL_ENV = "CELLGEMMA_MODEL_DIR"

# A file that must exist in each directory, so a mis-staged mount fails with a clear message
# rather than halfway through a 90-minute task.
ASSETS_MARKER = "kg_sentences.json"
MODEL_MARKER = "config.json"


def _resolve(env: str, marker: str, what: str) -> Path:
    raw = os.environ.get(env)
    if not raw:
        raise RuntimeError(f"{env} is not set, so the {what} cannot be found.")
    path = Path(raw).expanduser()
    if not (path / marker).is_file():
        raise RuntimeError(
            f"{env}={path} does not hold {marker}, so it is not the {what}. "
            "Check that the reference directory was staged."
        )
    return path


def assets_dir() -> Path:
    """Directory holding decoders, bundled controls and knowledge-graph sentences."""
    return _resolve(ASSETS_ENV, ASSETS_MARKER, "CellGemma assets directory")


def model_dir() -> Path:
    """Directory holding the model weights. GPU tasks only."""
    return _resolve(MODEL_ENV, MODEL_MARKER, "CellGemma model directory")


def tokenizer_path() -> Path:
    """``tokenizer.json`` for CPU-side token counting.

    Prefers the copy in the model directory when that is staged, so the token counts a GPU
    task sees are produced by exactly the file it loads. Falls back to the assets copy,
    which CPU tasks stage.
    """
    if os.environ.get(MODEL_ENV):
        candidate = model_dir() / "tokenizer.json"
        if candidate.is_file():
            return candidate
    return assets_dir() / "tokenizer.json"
