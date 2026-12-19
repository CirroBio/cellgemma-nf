"""vLLM offline-batch backend. Written for this pipeline; not part of upstream cellgemma-mlx.

Why offline batch and not ``vllm serve``: a Nextflow task owns its GPU for its whole life,
the work is a fixed list of prompts, and an HTTP hop between two processes in the same
container buys nothing. ``LLM.generate`` also takes one ``SamplingParams`` per prompt,
which is how each prediction gets its own reproducible seed.

Three things here are load-bearing and easy to get wrong:

* **BF16 only.** CellGemma in FP16 produces empty output rather than failing, so the dtype
  is pinned and :meth:`smoke_test` checks real output before any shard is generated.
* **top_k and top_p must be passed explicitly.** Google's ``generation_config.json`` sets
  ``top_k=64, top_p=0.95``; vLLM's own defaults are ``top_p=1.0, top_k=0``. Leaving them
  out silently samples from a different distribution.
* **Prompts are passed pre-tokenized.** The turn wrapper is applied by the caller and
  tokenized with ``add_special_tokens=False``, so there is exactly one ``<bos>``. Letting
  vLLM tokenize the string would add a second one.
"""

from __future__ import annotations

import os
from typing import Any, Sequence

from ..constants import EOS_TOKEN_ID, EOT_TOKEN_ID, MAX_MODEL_LEN
from ..prompts import wrap_turn
from .base import Generation, SamplingConfig

# Offline, no telemetry. Set before vLLM or transformers is imported.
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "DO_NOT_TRACK": "1",
}

# Measured 2026-12-10 on a 24 GB card (AWS Batch g5/g6 class) running google/cellgemma-e4b
# at the revision this pipeline pins, bfloat16, enforce_eager, vLLM 0.34. Two runs, batch
# widths 2 and 8:
#
#                  width 2   width 8
#   model weights   14.66     14.66 GiB
#   activations      1.81      1.84 GiB     <- flat in batch width
#   KV cache         5.30      5.30 GiB
#   KV tokens       78,485    77,176
#   max_model_len    5,708     5,938
#
# Activations barely move with batch width, so the KV pool is the only real constraint and
# the width follows from how many full-length sequences fit in it. That is governed by
# max_model_len, which BUILD_PROMPTS computes per run -- which is why the tier table this
# replaced could never be right for more than one prompt shape.
#
# These constants describe THIS model at THIS revision. params.model_revision pins it, so a
# revision bump is a visible event that invalidates them; re-measure from a GENERATE log
# rather than scaling them.
_WEIGHTS_GIB = 14.66
_NON_KV_OVERHEAD_GIB = 0.97  # budget - weights - available KV cache, from the measurement
_KV_BYTES_PER_TOKEN = 72_513  # 5.30 GiB / 78,485 tokens
_MAX_WIDTH = 32  # projected past 24 GB; no run has landed on a 48 GB card yet


def suggested_max_num_seqs(
    gpu_memory_gb: float, max_model_len: int, gpu_memory_utilization: float
) -> int:
    """Batch width that fits the KV cache, from the measured memory budget.

    One sequence of margin is held back because the pool is allocated in blocks and the
    last one rarely divides evenly.
    """
    kv_gib = gpu_memory_gb * gpu_memory_utilization - _WEIGHTS_GIB - _NON_KV_OVERHEAD_GIB
    if kv_gib <= 0:
        raise RuntimeError(
            f"A {gpu_memory_gb:.1f} GiB GPU at utilization {gpu_memory_utilization} leaves "
            f"nothing for the KV cache once the {_WEIGHTS_GIB} GiB model is loaded. This "
            f"model needs a 24 GB card or larger."
        )
    tokens = kv_gib * 1024**3 / _KV_BYTES_PER_TOKEN
    return max(1, min(int(tokens // max_model_len) - 1, _MAX_WIDTH))


class VLLMBackend:
    """CellGemma on vLLM's offline engine.

    Args:
        model_path: Directory holding the staged weights.
        max_model_len: Context window for this run, computed from the longest prompt plus
            ``max_new_tokens``. Capped at the 16,384-token training context.
        max_num_seqs: Batch width. ``None`` picks one from GPU memory at load time.
        gpu_memory_utilization: Fraction of GPU memory the engine may use. vLLM 0.34
            defaults this to 1.0. Do not lower it to leave headroom: on a 24 GB card 0.90
            starved the KV cache outright (2026-12-10), because the model's own 14.66 GiB
            comes out of this budget first.
        seed: Engine seed. Per-prediction seeds are passed per request.
        enforce_eager: Skip CUDA-graph capture. Slower, but saves memory and start-up time.
    """

    name = "vllm"

    def __init__(
        self,
        model_path: str | os.PathLike,
        *,
        max_model_len: int = MAX_MODEL_LEN,
        max_num_seqs: int | None = None,
        gpu_memory_utilization: float = 0.95,
        seed: int = 0,
        enforce_eager: bool = False,
    ) -> None:
        for key, value in OFFLINE_ENV.items():
            os.environ.setdefault(key, value)

        import torch
        from vllm import LLM

        self.model_path = str(model_path)
        self.max_model_len = min(int(max_model_len), MAX_MODEL_LEN)
        gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        self.gpu_name = torch.cuda.get_device_name(0)
        self.max_num_seqs = max_num_seqs or suggested_max_num_seqs(
            gpu_memory_gb, self.max_model_len, gpu_memory_utilization
        )
        self.gpu_memory_utilization = gpu_memory_utilization
        self.seed = seed

        self.llm = LLM(
            model=self.model_path,
            dtype="bfloat16",
            max_model_len=self.max_model_len,
            max_num_seqs=self.max_num_seqs,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=enforce_eager,
            seed=seed,
        )
        import vllm

        self.vllm_version = vllm.__version__
        self.gpu_memory_gb = round(gpu_memory_gb, 1)

    # ------------------------------------------------------------- generation
    def _params(self, n: int, sampling: SamplingConfig, seed: int | None) -> Any:
        from vllm import SamplingParams

        return SamplingParams(
            n=n,
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            max_tokens=sampling.max_new_tokens,
            seed=seed,
            stop_token_ids=[EOS_TOKEN_ID, EOT_TOKEN_ID],
            skip_special_tokens=True,
        )

    def generate_tokens(
        self,
        prompt_token_ids: Sequence[Sequence[int]],
        n: int,
        sampling: SamplingConfig,
        seeds: Sequence[int | None] | None = None,
    ) -> list[list[Generation]]:
        """Generate from pre-tokenized prompts, one seed per prompt.

        vLLM gives replicate j of a request with seed ``s`` the seed ``s + j``, so a
        replicate is reproducible from the prediction's own seed alone.
        """
        from vllm import TokensPrompt

        if seeds is None:
            seeds = [sampling.seed] * len(prompt_token_ids)
        if len(seeds) != len(prompt_token_ids):
            raise ValueError("seeds must have one entry per prompt.")

        too_long = [
            i
            for i, ids in enumerate(prompt_token_ids)
            if len(ids) + sampling.max_new_tokens > self.max_model_len
        ]
        if too_long:
            raise ValueError(
                f"{len(too_long)} prompt(s) exceed max_model_len={self.max_model_len} "
                f"with max_new_tokens={sampling.max_new_tokens}; first at index {too_long[0]}. "
                "These should have been rejected during validation."
            )

        requests = [TokensPrompt(prompt_token_ids=list(ids)) for ids in prompt_token_ids]
        params = [self._params(n, sampling, s) for s in seeds]
        outputs = self.llm.generate(requests, params)

        results: list[list[Generation]] = []
        for request, base_seed in zip(outputs, seeds):
            gens = []
            for j, completion in enumerate(request.outputs):
                gens.append(
                    Generation(
                        text=completion.text,
                        completion_tokens=len(completion.token_ids),
                        finish_reason=completion.finish_reason,
                        seed=None if base_seed is None else base_seed + j,
                    )
                )
            results.append(gens)
        return results

    def generate(self, prompts: list[str], n: int, sampling: SamplingConfig) -> list[list[Generation]]:
        """Backend-protocol entry point: wrap and tokenize here, then generate.

        The pipeline calls :meth:`generate_tokens` instead, because it tokenizes on CPU to
        compute the length budget before a GPU is ever allocated.
        """
        tokenizer = self.llm.get_tokenizer()
        token_ids = [
            tokenizer.encode(wrap_turn(p), add_special_tokens=False) for p in prompts
        ]
        return self.generate_tokens(token_ids, n, sampling)

    # ------------------------------------------------------------- smoke test
    def smoke_test(
        self,
        prompt_token_ids: Sequence[int],
        *,
        expected_prompt_tokens: int | None = None,
        max_new_tokens: int = 64,
        min_gene_fraction: float = 0.9,
    ) -> dict[str, Any]:
        """Generate greedily from a reference prompt and check the output is gene-shaped.

        This is the guard against the failure modes that produce plausible-looking runs:
        FP16 (empty output), a wrong chat template, and a tokenizer that does not match the
        weights. It costs about a minute and runs before every shard.

        The fraction is measured over **whitespace-separated words**, not model tokens. A
        gene costs about two tokens, so a token-level test reads about 50 % on a healthy
        model and would fail it.
        """
        from vllm import SamplingParams, TokensPrompt

        n_prompt = len(prompt_token_ids)
        if expected_prompt_tokens is not None and n_prompt != expected_prompt_tokens:
            raise RuntimeError(
                f"Reference prompt tokenized to {n_prompt} tokens, expected "
                f"{expected_prompt_tokens}. The tokenizer or the prompt template does not "
                "match the model the pipeline was built against."
            )

        params = SamplingParams(
            n=1,
            temperature=0.0,
            max_tokens=max_new_tokens,
            stop_token_ids=[EOS_TOKEN_ID, EOT_TOKEN_ID],
            skip_special_tokens=True,
        )
        output = self.llm.generate(
            [TokensPrompt(prompt_token_ids=list(prompt_token_ids))], params
        )
        text = output[0].outputs[0].text
        words = text.split()
        signed = [w for w in words if len(w) > 1 and w[0] in "+-"]
        fraction = len(signed) / len(words) if words else 0.0

        if not words:
            raise RuntimeError(
                "Smoke test produced no output. The most common cause is FP16: CellGemma "
                "must run in BF16, where FP16 yields empty generations rather than an error."
            )
        if fraction < min_gene_fraction:
            raise RuntimeError(
                f"Smoke test output is not gene-shaped: {fraction:.0%} of {len(words)} words "
                f"are signed genes, expected at least {min_gene_fraction:.0%}. "
                f"First 200 characters: {text[:200]!r}"
            )
        return {
            "n_prompt_tokens": n_prompt,
            "n_words": len(words),
            "signed_gene_fraction": round(fraction, 4),
            "sample": " ".join(words[:12]),
        }

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "vllm_version": self.vllm_version,
            "model_path": self.model_path,
            "dtype": "bfloat16",
            "gpu": self.gpu_name,
            "gpu_memory_gb": self.gpu_memory_gb,
            "max_model_len": self.max_model_len,
            "max_num_seqs": self.max_num_seqs,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "engine_seed": self.seed,
        }
