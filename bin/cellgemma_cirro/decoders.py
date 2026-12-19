"""Resolve which ExpressionDecoder a run uses: a published one, or the user's own.

A decoder fixes two things that must agree with the control profiles a run is given: the
gene list, and the library depth S the profiles were normalized to. Getting that pairing
wrong does not fail - it silently produces prompts describing a cell that does not exist.
So a decoder is resolved once, here, and its identity travels with every profile and every
provenance record.

A user-supplied decoder has no published name to trust, so it is identified by the sha256
of its weights. ``parse`` is the motivating case: its source data is CC BY-NC, so Cirro
does not redistribute it, but a user who holds it can pass it in here.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from cellgemma_kit.constants import (
    DECODERS,
    WITHHELD_DECODERS,
    DecoderInfo,
    custom_decoder_key,
    decoder_info,
    register_custom_decoder,
)

# The decoder's architecture, from the model card. A file that does not match this is not
# an ExpressionDecoder, whatever it is named.
EXPECTED_INPUT_DIM = 12  # features only; the baseline value is concatenated as the 13th
EXPECTED_HIDDEN_DIMS = [32, 32, 32]
REQUIRED_FILES = ("config.json", "model.safetensors", "mean_delta_global.json")


def offered_decoders() -> list[str]:
    """Published decoders a user may choose in the run form."""
    return [name for name in DECODERS if name not in WITHHELD_DECODERS]


def decoder_choices() -> list[dict[str, Any]]:
    """Form-ready descriptions of the offered decoders."""
    out = []
    for name in offered_decoders():
        info = DECODERS[name]
        out.append(
            {
                "value": name,
                "label": f"{name} - {info.dataset}",
                "perturbation_type": info.perturbation_field,
                "library_depth": info.library_depth,
                "pseudobulk_k": info.pseudobulk_k,
                "bundled_controls": info.bundled_controls,
                "description": info.description,
            }
        )
    return out


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _recorded_normalization(base: Path) -> dict[str, int]:
    """library_depth and pseudobulk_k as the training run recorded them, if it did.

    Decoders written before these fields existed, and decoders from anywhere else, have no
    manifest or an older one; both read as "not recorded" so the caller must supply them.
    """
    path = base / "training_manifest.json"
    if not path.is_file():
        return {}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return {
        key: int(manifest[key])
        for key in ("library_depth", "pseudobulk_k")
        if isinstance(manifest.get(key), (int, float))
    }


def load_custom_decoder(
    directory: str | Path, library_depth: int | None = None, pseudobulk_k: int | None = None
) -> DecoderInfo:
    """Validate a user-supplied decoder directory and register it for this process.

    ``library_depth`` and ``pseudobulk_k`` have no published value for a decoder Cirro did
    not train. A decoder from Train Expression Decoder records both in
    ``training_manifest.json``, so they are read from there when the caller does not pass
    them; a decoder from anywhere else must supply them. An explicit value always wins,
    because a user overriding the recorded depth has a reason and we cannot tell what it is.
    """
    base = Path(directory)
    # Train Expression Decoder writes its files under decoder/, so a user who picks the
    # whole dataset in Cirro's folder picker lands one level above them. Descend instead
    # of failing: picking the dataset is the obvious thing to do, and the alternative is
    # a missing-file error for files that are right there.
    if not (base / "config.json").is_file() and (base / "decoder" / "config.json").is_file():
        base = base / "decoder"
    missing = [f for f in REQUIRED_FILES if not (base / f).is_file()]
    if missing:
        raise ValueError(
            f"Custom decoder directory {base} is missing {', '.join(missing)}. It must hold "
            f"all of: {', '.join(REQUIRED_FILES)}."
        )
    recorded = _recorded_normalization(base)
    if library_depth is None:
        library_depth = recorded.get("library_depth")
    if pseudobulk_k is None:
        pseudobulk_k = recorded.get("pseudobulk_k")
    if library_depth is None or int(library_depth) <= 0:
        raise ValueError(
            "A custom decoder needs library_depth: the median pseudobulk library size its "
            "training profiles were normalized to. Control profiles are normalized to this "
            "value, and a wrong one corrupts every prompt. A decoder from Train Expression "
            "Decoder records it in training_manifest.json; this one does not, so give it."
        )
    if pseudobulk_k is None or int(pseudobulk_k) < 1:
        raise ValueError("A custom decoder needs pseudobulk_k (cells per pseudobulk), at least 1.")

    config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    input_dim = config.get("input_dim")
    hidden = list(config.get("hidden_dims") or [])
    if input_dim != EXPECTED_INPUT_DIM or hidden != EXPECTED_HIDDEN_DIMS:
        raise ValueError(
            f"{base / 'config.json'} describes input_dim={input_dim}, hidden_dims={hidden}, "
            f"but an ExpressionDecoder is input_dim={EXPECTED_INPUT_DIM}, "
            f"hidden_dims={EXPECTED_HIDDEN_DIMS}. This file is not a CellGemma decoder."
        )

    mean_deltas = json.loads((base / "mean_delta_global.json").read_text(encoding="utf-8"))
    if not mean_deltas:
        raise ValueError(f"{base / 'mean_delta_global.json'} is empty, so no prompt can be built.")
    # Mixed-case keys are fine on their own: every gene lookup uppercases both sides, and
    # four of the published decoders carry C5orf22-style symbols, so refusing them would
    # reject decoders Cirro itself serves. Two keys that differ only in case are not fine -
    # the uppercasing merges them and one of the two mean shifts is lost without a word.
    folded = Counter(gene.upper() for gene in mean_deltas)
    collisions = sorted(gene for gene, count in folded.items() if count > 1)
    if collisions:
        shown = ", ".join(collisions[:5]) + (" and more" if len(collisions) > 5 else "")
        raise ValueError(
            f"{base / 'mean_delta_global.json'} has {len(collisions)} gene symbols that "
            f"differ only in case ({shown}). Matching uppercases every symbol, so these "
            "would collapse into one entry and the other mean shift would be dropped."
        )

    sha = sha256_file(base / "model.safetensors")
    info = DecoderInfo(
        name=custom_decoder_key(sha),
        modality="custom",
        dataset=str(base.resolve()),  # where to load the files from
        assay="user-supplied",
        perturbation_field="any",
        library_depth=int(library_depth),
        pseudobulk_k=int(pseudobulk_k),
        bundled_controls=False,
        description=f"User-supplied decoder from {base.name} ({len(mean_deltas)} genes).",
        sha256=sha,
        custom=True,
    )
    return register_custom_decoder(info)


def training_conditions(info: DecoderInfo) -> set[str]:
    """The perturbation labels a decoder was fitted on, empty when it does not say.

    Only decoders from Train Expression Decoder carry ``training_manifest.json``. A
    published decoder, or one trained before that file existed, returns an empty set,
    which callers read as "cannot check" rather than "trained on nothing".
    """
    if not info.custom:
        return set()
    path = Path(info.dataset) / "training_manifest.json"
    if not path.is_file():
        return set()
    return set(json.loads(path.read_text(encoding="utf-8")).get("trained_on") or [])


def resolve(
    decoder: str | None = None,
    custom_decoder: str | Path | None = None,
    library_depth: int | None = None,
    pseudobulk_k: int | None = None,
) -> DecoderInfo:
    """Pick the decoder for a run. ``custom_decoder`` wins over ``decoder``."""
    if custom_decoder:
        return load_custom_decoder(custom_decoder, library_depth, pseudobulk_k)
    if not decoder:
        raise ValueError("Give either a decoder name or a custom decoder directory.")
    if decoder in WITHHELD_DECODERS:
        raise ValueError(
            f"The {decoder!r} decoder is not available: {WITHHELD_DECODERS[decoder]}."
        )
    return decoder_info(decoder)


def check_type_compatibility(perturbation_types: set[str], info: DecoderInfo) -> list[str]:
    """Warn when a perturbation type does not match what the decoder was trained on.

    Not an error: the backbone will answer anyway, and a user may have a reason. But a
    knockdown scored through a drug decoder is almost always a mistake, and it produces
    confident numbers, so it has to be said loudly.
    """
    if info.custom:
        return []
    warnings = []
    expected = info.perturbation_field
    for kind in sorted(perturbation_types):
        if kind != expected and kind != "raw":
            warnings.append(
                f"Perturbation type {kind!r} is being scored with the {info.name!r} decoder, "
                f"which was trained on {expected!r} perturbations in {info.dataset}. "
                "The predictions will be on that assay's scale, not yours."
            )
    return warnings
