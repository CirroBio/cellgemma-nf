"""Load CellGemma helper assets (decoders, control cells, knowledge-graph sentences).

Modified from the upstream cellgemma-mlx module. Two changes:

* **No Hugging Face Hub calls.** Every file comes from the staged assets directory. The
  containers run with ``HF_HUB_OFFLINE=1``, and a missing file means a staging bug.
* **Custom decoders.** A decoder may be a directory the user supplied rather than one of
  the published names, so :meth:`AssetStore.decoder` takes a ``DecoderInfo`` as well as a
  name, and custom decoders are read from their own path.

The assets directory holds, next to the 15.5 GB of weights in a separate directory:

* ``decoders/<name>/{config.json, model.safetensors, mean_delta_global.json}``
* ``controls_sample.json``  - 100 example control cells each for ``tahoe`` and ``k562``
* ``kg_sentences.json``     - knowledge-graph sentences for 19,881 genes
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from .constants import MODEL_ID, DecoderInfo, decoder_info
from .paths import assets_dir


@dataclass
class DecoderAssets:
    name: str
    config: dict[str, Any]
    weights: dict[str, np.ndarray]
    mean_deltas: dict[str, float]
    info: DecoderInfo

    @cached_property
    def genes(self) -> list[str]:
        """Gene universe for this decoder (order of mean_delta_global.json)."""
        return list(self.mean_deltas.keys())


@dataclass
class AssetStore:
    """Resolve CellGemma helper files from a staged directory.

    Args:
        local_dir: The assets directory. Defaults to ``CELLGEMMA_ASSETS_DIR``.
        model_id: Hugging Face repo id, recorded in provenance only.
        revision: The pinned revision, recorded in provenance only.
    """

    local_dir: str | os.PathLike | None = None
    model_id: str = MODEL_ID
    revision: str | None = None
    _json_cache: dict[str, Any] = field(default_factory=dict, repr=False)
    _decoder_cache: dict[str, DecoderAssets] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.local_dir = Path(self.local_dir) if self.local_dir else assets_dir()

    @classmethod
    def from_env(cls) -> "AssetStore":
        return cls(
            local_dir=None,
            model_id=os.environ.get("CELLGEMMA_MODEL_ID", MODEL_ID),
            revision=os.environ.get("CELLGEMMA_REVISION") or None,
        )

    # ------------------------------------------------------------------ files
    def path(self, filename: str) -> Path:
        candidate = Path(self.local_dir) / filename
        if not candidate.exists():
            raise FileNotFoundError(
                f"{filename} is not in the staged assets directory {self.local_dir}."
            )
        return candidate

    def load_json(self, filename: str) -> Any:
        if filename not in self._json_cache:
            with open(self.path(filename), encoding="utf-8") as fh:
                self._json_cache[filename] = json.load(fh)
        return self._json_cache[filename]

    # ---------------------------------------------------------------- assets
    def decoder(self, name: str | DecoderInfo) -> DecoderAssets:
        """Load one decoder's config, weights and mean shift.

        ``name`` is a published decoder name, a registered custom key, or a
        ``DecoderInfo``. Custom decoders are read from ``info.dataset``, which holds the
        directory they were loaded from.
        """
        info = decoder_info(name)
        if info.name not in self._decoder_cache:
            self._decoder_cache[info.name] = self._load_decoder(info)
        return self._decoder_cache[info.name]

    def _load_decoder(self, info: DecoderInfo) -> DecoderAssets:
        from safetensors.numpy import load_file

        if info.custom:
            base = Path(info.dataset)
            config = json.loads((base / "config.json").read_text(encoding="utf-8"))
            weights = load_file(str(base / "model.safetensors"))
            raw = json.loads((base / "mean_delta_global.json").read_text(encoding="utf-8"))
        else:
            config = self.load_json(f"decoders/{info.name}/config.json")
            weights = load_file(str(self.path(f"decoders/{info.name}/model.safetensors")))
            raw = self.load_json(f"decoders/{info.name}/mean_delta_global.json")
        # Seven of the published decoders have mixed-case keys (for example C5orf22). Both
        # sides of every gene lookup are uppercased; without this up to 297 genes drop
        # silently, worst case in vcc.
        mean_deltas = {k.upper(): float(v) for k, v in raw.items()}
        return DecoderAssets(info.name, config, weights, mean_deltas, info)

    def controls(self) -> dict[str, Any]:
        """The bundled ``controls_sample.json`` (keys: ``tahoe``, ``k562``)."""
        return self.load_json("controls_sample.json")

    def kg_sentences(self) -> dict[str, str]:
        return self.load_json("kg_sentences.json")

    def kg_sentence(self, gene: str) -> str:
        kg = self.kg_sentences()
        symbol = gene.strip().upper()
        if symbol not in kg:
            raise KeyError(
                f"No knowledge-graph sentence for {symbol!r}. Use an uppercase HGNC "
                "protein-coding gene symbol (kg_sentences.json covers 19,881 genes)."
            )
        return kg[symbol].strip()

    def available_decoders(self) -> list[str]:
        """Published decoders actually present in this staged assets directory."""
        root = Path(self.local_dir) / "decoders"
        if not root.is_dir():
            return []
        return sorted(d.name for d in root.iterdir() if (d / "model.safetensors").is_file())

    def provenance(self) -> dict[str, Any]:
        revision = self.revision
        marker = Path(self.local_dir) / ".cellgemma_revision"
        if marker.exists():
            staged = marker.read_text().strip()
            if revision and revision != staged:
                raise ValueError(
                    f"CELLGEMMA_REVISION={revision} but the staged assets are {staged}."
                )
            revision = staged
        return {
            "model_id": self.model_id,
            "revision": revision,
            "assets_dir": str(self.local_dir),
        }
