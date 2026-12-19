"""Fixed values that CellGemma was trained with.

Everything in this module comes from the Hugging Face model card for
``google/cellgemma-e4b`` or from the CellGemma technical report (Table M.4).
Do not edit the preamble or the turn template: Google states that changing the
prompt template degrades predictions.

Modified from upstream cellgemma-mlx. The published values and the decoder table are
unchanged. Added here: ``BOS_TOKEN_ID``, because prompts are tokenized with
``add_special_tokens=False`` and the template writes its own ``<bos>``;
``WITHHELD_DECODERS``, the three decoders Cirro does not host and why; and the
``sha256``/``custom`` fields on ``DecoderInfo`` with the process-local registry that
goes with them, so a user-supplied decoder is identified by the hash of its weights
rather than by a name that guarantees nothing about what it was trained on.
"""

from __future__ import annotations

from dataclasses import dataclass

MODEL_ID = "google/cellgemma-e4b"

# Verbatim from the model card. Do not paraphrase.
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# Gemma 4 turn wrapper. Tokenize with add_special_tokens=False so <bos> is not doubled.
TURN_TEMPLATE = "<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
EOT_TOKEN = "<turn|>"
EOT_TOKEN_ID = 106  # id of <turn|> in the published tokenizer
EOS_TOKEN_ID = 1
BOS_TOKEN_ID = 2  # the template writes <bos> itself, so tokenize with add_special_tokens=False

# Sampling settings that match Google's evaluation setup. top_k / top_p come from the
# model's generation_config.json; they are passed explicitly so every backend samples
# the same way.
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 64
DEFAULT_MAX_NEW_TOKENS = 8192  # the model card's Best Practices value; a cap, not a target (~4,096 signed genes)
INTERACTIVE_MAX_NEW_TOKENS = 1024  # ~512 top genes; good for exploration
MAX_MODEL_LEN = 16384  # training context window; do not rely on the 131K config value

TOP_K_GENES = 1000  # genes listed in Source: and Mean Global prediction:

# Task indicator used by the ExpressionDecoder for the "mean global" residual task.
DECODER_TASK_ONE_HOT = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class DecoderInfo:
    """Metadata for one ExpressionDecoder: a pretrained one, or a user-supplied one.

    A user-supplied decoder is identified by the sha256 of its ``model.safetensors`` rather
    than by a published name, because its name carries no guarantee about what it was
    trained on. Its ``library_depth`` and ``pseudobulk_k`` have no published value and must
    be given by whoever trained it.
    """

    name: str
    modality: str  # small_molecule | crispr | cytokine | clinical | custom
    dataset: str
    assay: str
    perturbation_field: str
    # Library depth S used for count-depth normalization (technical report Table M.4).
    # None = bulk or pre-normalized data; see docs before using with your own data.
    library_depth: int | None
    pseudobulk_k: int | None
    bundled_controls: bool = False
    description: str = ""
    sha256: str | None = None  # set for custom decoders; identity of model.safetensors
    custom: bool = False


DECODERS: dict[str, DecoderInfo] = {
    d.name: d
    for d in [
        DecoderInfo("tahoe", "small_molecule", "Tahoe-100M", "single-cell",
                    "drug", 1543, 20, True,
                    "Single-cell chemical screen across ~50 cancer cell lines."),
        DecoderInfo("emeraldbay", "small_molecule", "EmeraldBay", "single-cell",
                    "drug", 1988, 20, False,
                    "Single-cell cancer pharmacology screen (targeted drugs and combinations)."),
        DecoderInfo("sciplex", "small_molecule", "SciPlex 3", "single-cell (sci-RNA-seq3)",
                    "drug", 1063, 10, False,
                    "A549, K562 and MCF7 treated across concentrations."),
        DecoderInfo("l1000", "small_molecule", "LINCS L1000", "bulk (L1000)",
                    "drug", None, None, False,
                    "Bulk chemical screen. Do not mix with single-cell data."),
        DecoderInfo("k562", "crispr", "Nadig & Replogle Perturb-seq", "single-cell CRISPRi",
                    "knockdown", 12142, 3, True, "K562 CRISPRi knockdowns."),
        DecoderInfo("hepg2", "crispr", "Nadig & Replogle Perturb-seq", "single-cell CRISPRi",
                    "knockdown", 12142, 3, False, "HepG2 CRISPRi knockdowns."),
        DecoderInfo("jurkat", "crispr", "Nadig & Replogle Perturb-seq", "single-cell CRISPRi",
                    "knockdown", 12142, 3, False, "Jurkat CRISPRi knockdowns."),
        DecoderInfo("rpe1", "crispr", "Nadig & Replogle Perturb-seq", "single-cell CRISPRi",
                    "knockdown", 12142, 3, False, "RPE1 CRISPRi knockdowns."),
        DecoderInfo("norman", "crispr", "Norman combinatorial CRISPRa", "single-cell CRISPRa",
                    "activation", 12441, 3, False,
                    "K562 single and pairwise CRISPR activation."),
        DecoderInfo("vcc", "crispr", "Virtual Cell Challenge", "single-cell CRISPRi",
                    "knockdown", 52343, 3, False, "Human embryonic stem cell knockdowns."),
        DecoderInfo("parse", "cytokine", "Parse 10M PBMC", "single-cell",
                    "cytokine", 52998, 3, False, "PBMCs from multiple donors stimulated with cytokines."),
        DecoderInfo("dong", "cytokine", "Dong PBMC", "single-cell",
                    "cytokine", 2856, 3, False, "PBMC single and combinatorial cytokine stimulation."),
        DecoderInfo("tisch", "clinical", "TISCH2 clinical cohorts", "single-cell (pre-normalized)",
                    "clinical", None, None, False,
                    "Patient tumor microenvironment profiles under clinical therapies."),
    ]
}


# Decoders Cirro neither hosts nor offers. parse: its source data (Parse 10M PBMC) is
# CC BY-NC, so the weights and the mean shift are not redistributed. l1000 and tisch: bulk
# and pre-normalized respectively, with no published library depth S to apply to a user's
# own profiles - and since nothing could reach them, staging them only redistributed
# artefacts from two sources whose terms could not be verified.
WITHHELD_DECODERS = {
    "parse": "its source data is licensed CC BY-NC; supply your own copy with --custom-decoder",
    "l1000": "bulk L1000 data has no single-cell library depth to normalize user profiles to, "
             "so it is neither offered nor hosted",
    "tisch": "TISCH2 profiles are pre-normalized, with no library depth to normalize to, "
             "so it is neither offered nor hosted",
}

# Custom decoders registered in this process, keyed by "custom-<sha256[:12]>". A control
# profile stores that key, so a profile built for one custom decoder cannot be silently
# reused with another.
CUSTOM_DECODERS: dict[str, DecoderInfo] = {}

# A decoder name ends up in prediction ids, profile filenames and figure filenames, so
# the separator is a hyphen rather than a colon: a colon is legal on Linux but not on
# Windows, and it needs escaping in a URL path.
CUSTOM_PREFIX = "custom-"


def custom_decoder_key(sha256: str) -> str:
    return f"{CUSTOM_PREFIX}{sha256[:12]}"


def register_custom_decoder(info: DecoderInfo) -> DecoderInfo:
    """Make a user-supplied decoder resolvable by name for the rest of this process.

    A decoder's identity is the sha256 of its weights, so the same file staged at two paths
    is the same decoder and registering it twice is fine. What is not fine is the same
    weights claiming two different normalizations: ``library_depth`` and ``pseudobulk_k``
    decide how control profiles are built, so a disagreement there means one of the two
    runs would be feeding the model profiles at the wrong depth.
    """
    if not info.custom or not info.sha256:
        raise ValueError("A custom decoder needs custom=True and the sha256 of its weights.")
    existing = CUSTOM_DECODERS.get(info.name)
    if existing is not None:
        conflict = (existing.library_depth, existing.pseudobulk_k) != (
            info.library_depth, info.pseudobulk_k
        )
        if conflict:
            raise ValueError(
                f"The decoder {info.sha256[:12]} is already registered with "
                f"library_depth={existing.library_depth}, pseudobulk_k={existing.pseudobulk_k}, "
                f"but was given library_depth={info.library_depth}, "
                f"pseudobulk_k={info.pseudobulk_k}. These set how control profiles are "
                "normalized, so they cannot differ within one run."
            )
        return existing
    CUSTOM_DECODERS[info.name] = info
    return info


def decoder_info(name: str | DecoderInfo) -> DecoderInfo:
    """Resolve a decoder name to its metadata. A DecoderInfo is returned unchanged."""
    if isinstance(name, DecoderInfo):
        return name
    if name in DECODERS:
        return DECODERS[name]
    if name in CUSTOM_DECODERS:
        return CUSTOM_DECODERS[name]
    if str(name).startswith(CUSTOM_PREFIX):
        raise ValueError(
            f"Custom decoder {name!r} has not been loaded in this process. Load it with "
            "cellgemma_cirro.decoders.load_custom_decoder() before resolving it."
        )
    offered = [n for n in DECODERS if n not in WITHHELD_DECODERS]
    raise ValueError(f"Unknown decoder {name!r}. Choose one of: {', '.join(offered)}")
