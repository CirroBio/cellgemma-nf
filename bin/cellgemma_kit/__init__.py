"""cellgemma_kit: prompt building, decoding and preprocessing for CellGemma.

Vendored from robert-mcdermott/cellgemma-mlx (Apache-2.0) and adapted to run on Linux
without MLX, to read every asset from a staged directory instead of the Hugging Face Hub,
and to accept user-supplied decoders. See NOTICE for the per-file change record.

Research use only. CellGemma predictions are hypotheses that need laboratory validation
and must not be used for clinical diagnosis, patient care or medical decisions.
"""

__version__ = "0.1.0"
UPSTREAM = "robert-mcdermott/cellgemma-mlx"

from .backends import SamplingConfig, make_backend  # noqa: E402
from .constants import DECODERS, MODEL_ID, PREAMBLE  # noqa: E402
from .controls import ControlProfile, bundled_control  # noqa: E402
from .hub import AssetStore  # noqa: E402
from .pipeline import CellGemma, Perturbation, PredictionSet  # noqa: E402

__all__ = [
    "AssetStore",
    "CellGemma",
    "ControlProfile",
    "DECODERS",
    "MODEL_ID",
    "PREAMBLE",
    "Perturbation",
    "PredictionSet",
    "SamplingConfig",
    "bundled_control",
    "make_backend",
    "__version__",
]
