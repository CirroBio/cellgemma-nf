#!/usr/bin/env python3
"""Generate one shard of predictions on a GPU.

This is the only task that needs the 15.6 GB of weights, and the only expensive one. It
does three things in order: check the engine is healthy against a published reference
prompt, generate the shard, and check that the shard's output is actually genes.

The raw generations it writes are the record of truth for the run. Everything downstream -
decoding, scoring, tables, figures - is CPU work that can be redone from this file, so a
change to the parser never means paying for the GPU again.

Writes:
    raw/generations/part-NNNN.jsonl.gz   one line per replicate, including the raw text
    raw/smoke_test-NNNN.json             what the engine reported at start-up
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

# vLLM reads these at import time.
for _key, _value in {
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1",
}.items():
    os.environ.setdefault(_key, _value)

from cellgemma_cirro import decoders, smoke
from cellgemma_kit.backends.base import SamplingConfig
from cellgemma_kit.backends.local import MockBackend
from cellgemma_kit.backends.vllm_backend import VLLMBackend
from cellgemma_kit.decoder import parse_output
from cellgemma_kit.hub import AssetStore
from cellgemma_kit.paths import tokenizer_path

# A few empty generations happen; a shard that is mostly empty means the engine is wrong,
# and writing it would put unusable rows into the outputs under a confident-looking name.
MAX_EMPTY_FRACTION = 0.05


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", required=True, help="prompts/shard-NNNN.jsonl.gz")
    parser.add_argument("--budget", required=True, help="prompts/budget.json")
    # The decoder is not used to generate, only to say which gene names count as genes when
    # the output is parsed. A custom decoder has to be loaded here all the same: its key is
    # the hash of its weights, so no other process can resolve it from the name alone.
    parser.add_argument("--decoder")
    parser.add_argument("--custom-decoder")
    parser.add_argument("--library-depth", type=int)
    parser.add_argument("--pseudobulk-k", type=int)
    parser.add_argument("--model-dir", help="Overrides CELLGEMMA_MODEL_DIR")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--skip-smoke-test", action="store_true",
                        help="For CPU tests only; never in a real run")
    parser.add_argument("--mock", action="store_true", help="Generate with the mock backend")
    parser.add_argument("--out-dir", default=".")
    return parser.parse_args()


def shard_number(path: str) -> str:
    stem = Path(path).name
    digits = "".join(c for c in stem if c.isdigit())
    return digits[-4:].zfill(4) if digits else "0000"


def main() -> int:
    args = parse_args()
    budget = json.loads(Path(args.budget).read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in gzip.open(args.shard, "rt", encoding="utf-8")
        if line.strip()
    ]
    if not records:
        raise SystemExit(f"{args.shard} has no prompts.")

    outdir = Path(args.out_dir)
    (outdir / "raw" / "generations").mkdir(parents=True, exist_ok=True)
    number = shard_number(args.shard)
    store = AssetStore.from_env()
    info = decoders.resolve(args.decoder, args.custom_decoder,
                            args.library_depth, args.pseudobulk_k)
    if info.name != budget["decoder"]:
        raise SystemExit(
            f"This shard was built for the {budget['decoder']!r} decoder but {info.name!r} "
            "was given. The prompts encode one decoder's gene list; generating them against "
            "another would score the output against genes the prompts never mentioned."
        )

    sampling = SamplingConfig(max_new_tokens=budget["max_new_tokens"])
    replicates = budget["replicates"]

    if args.mock:
        # The mock picks its genes out of the prompt's Source: line, so it is given one
        # built from the decoder's own gene list. Otherwise it would emit gene names the
        # decoder has never heard of and every replicate would parse to nothing.
        backend = MockBackend()
        source = "Source: " + " ".join(store.decoder(info).genes) + "\n"
        results = backend.generate([source] * len(records), replicates, sampling)
        smoke_report = {"backend": "mock", "skipped": True}
    else:
        if args.model_dir:
            os.environ["CELLGEMMA_MODEL_DIR"] = args.model_dir
        backend = VLLMBackend(
            os.environ["CELLGEMMA_MODEL_DIR"],
            max_model_len=budget["max_model_len"],
            max_num_seqs=args.max_num_seqs,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enforce_eager=args.enforce_eager,
            seed=budget["base_seed"],
        )
        if args.skip_smoke_test:
            smoke_report = {"skipped": True}
        else:
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_file(str(tokenizer_path()))
            ids = smoke.reference_token_ids(store, backend, tokenizer)
            started = time.time()
            smoke_report = backend.smoke_test(
                ids, expected_prompt_tokens=smoke.REFERENCE["expected_prompt_tokens"]
            )
            smoke_report["seconds"] = round(time.time() - started, 1)
            print(f"Smoke test passed: {smoke_report['sample']}")

        results = backend.generate_tokens(
            [r["prompt_token_ids"] for r in records],
            replicates,
            sampling,
            seeds=[r["seed"] for r in records],
        )

    (outdir / "raw" / f"smoke_test-{number}.json").write_text(
        json.dumps({**smoke_report, "backend": backend.describe()}, indent=2), encoding="utf-8"
    )

    valid_genes = set(store.decoder(info).genes)
    empty = 0
    path = outdir / "raw" / "generations" / f"part-{number}.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for record, generations in zip(records, results):
            for replicate, generation in enumerate(generations):
                parsed = parse_output(generation.text, valid_genes)
                if parsed.n_genes == 0:
                    empty += 1
                fh.write(json.dumps({
                    "prediction_id": record["prediction_id"],
                    "perturbation_id": record["perturbation_id"],
                    "control_id": record["control_id"],
                    "decoder": record["decoder"],
                    "replicate": replicate,
                    "seed": generation.seed,
                    "prompt_sha256": record["prompt_sha256"],
                    "n_prompt_tokens": record["n_prompt_tokens"],
                    "n_tokens": generation.completion_tokens,
                    "finish_reason": generation.finish_reason,
                    "text": generation.text,
                    "up": parsed.up,
                    "down": parsed.down,
                    "n_unknown_genes": parsed.n_unknown,
                }) + "\n")

    total = len(records) * replicates
    if empty / total > MAX_EMPTY_FRACTION:
        path.unlink()
        raise SystemExit(
            f"{empty} of {total} replicates ({empty / total:.0%}) parsed to no valid genes, "
            f"above the {MAX_EMPTY_FRACTION:.0%} limit. The engine, the decoder gene list or "
            "the prompt template is wrong; this shard has been discarded rather than written "
            "into the results."
        )
    if empty:
        print(f"WARNING: {empty} of {total} replicates produced no valid genes.", file=sys.stderr)
    print(f"Generated {total} replicates for {len(records)} predictions -> {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
