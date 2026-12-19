"""Mock backend for tests and for exercising the workflow without a GPU.

Modified from upstream cellgemma-mlx: the MLX backend has been removed (it is Apple-silicon
only, and the pipeline runs on Linux), and ``MockBackend`` now reports ``length`` when it
fills the token budget, as vLLM does. Upstream always said ``stop``, which made every
mock-backed run report no truncation at all - exactly the signal the mock is used to check.
"""

from __future__ import annotations

import random
import re
from typing import Any

from .base import Generation, SamplingConfig


class MockBackend:
    """Produces fake, CellGemma-shaped output from genes in the prompt.

    For tests, CI and UI development on machines without the model. Results are
    labelled ``backend: mock`` everywhere; they are NOT predictions.
    """

    name = "mock"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def generate(self, prompts: list[str], n: int, sampling: SamplingConfig) -> list[list[Generation]]:
        results = []
        for i, prompt in enumerate(prompts):
            match = re.search(r"Source: (.*)\n", prompt)
            genes = match.group(1).split() if match else ["GAPDH", "ACTB"]
            gens = []
            for r in range(n):
                rng = random.Random(f"{self.seed}-{sampling.seed}-{prompt[-64:]}-{i}-{r}")
                k = min(len(genes), max(1, sampling.max_new_tokens // 2))
                picked = rng.sample(genes, k=min(k, len(genes)))
                tokens = [("+" if j % 2 == 0 else "-") + g for j, g in enumerate(picked)]
                used = 2 * len(tokens)
                # A list that runs out of budget was cut off mid-ranking, and the scoring
                # step reads this to set frac_truncated.
                finish = "length" if used >= sampling.max_new_tokens else "stop"
                gens.append(Generation(" ".join(tokens), used, finish))
            results.append(gens)
        return results

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "warning": "mock output - not real predictions"}
