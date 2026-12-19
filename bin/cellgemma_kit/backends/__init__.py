"""Generation backends.

Modified from upstream cellgemma-mlx, which imported the MLX backends here
unconditionally. MLX is Apple-silicon only and ``mlx_server`` pulls in ``httpx``, so
importing this package upstream fails on Linux. The pipeline runs on Linux, so only the
vLLM backend and the mock are available; vLLM itself is imported lazily, because CPU tasks
import this package and the vLLM wheel is only present in the GPU image.
"""

from __future__ import annotations

from typing import Any

from .base import Backend, Generation, SamplingConfig
from .local import MockBackend


def make_backend(kind: str = "vllm", **kwargs: Any) -> Backend:
    """Create a backend by name.

    * ``vllm``: load the model into this process with vLLM's offline engine (GPU).
    * ``mock``: deterministic fake output for tests. NOT predictions.
    """
    if kind == "vllm":
        from .vllm_backend import VLLMBackend

        return VLLMBackend(**kwargs)
    if kind == "mock":
        return MockBackend(**kwargs)
    raise ValueError(f"Unknown backend {kind!r}. Choose from: vllm, mock")


__all__ = [
    "Backend",
    "Generation",
    "MockBackend",
    "SamplingConfig",
    "make_backend",
]
