#!/usr/bin/env python3
"""Build and tokenize every prompt, then split them into shards for the GPU.

Tokenizing on CPU, before a GPU is allocated, buys three things:

* **The length budget.** A knowledge-graph sentence can run to about 500 words, so a
  two-gene combination adds roughly 1,300 tokens to a prompt that is already around 4,100.
  A fixed context size would either waste KV cache on most runs or truncate the long ones,
  so ``max_model_len`` is computed from the longest prompt this run actually contains.
* **Rejection instead of truncation.** A prompt that cannot fit the 16,384-token training
  context is named and written to ``inputs/rejected_length.csv``. Silently truncating it
  would drop part of the control profile and still return confident-looking genes.
* **Exact token ids.** The GPU task generates from these ids rather than re-tokenizing, so
  there is one ``<bos>`` and no chance of a template mismatch between the two steps.

Writes:
    prompts/shard-NNNN.jsonl.gz   token ids, seeds and ids, one line per prediction
    prompts/prompt_index.csv      every prediction, its shard, and its prompt length
    prompts/budget.json           max_model_len, shard size and the sampling settings
    inputs/rejected_length.csv    predictions too long to run
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

from cellgemma_cirro import decoders
from cellgemma_cirro.seeds import prediction_seed
from cellgemma_kit.backends.local import MockBackend
from cellgemma_kit.constants import BOS_TOKEN_ID, MAX_MODEL_LEN
from cellgemma_kit.controls import ControlProfile
from cellgemma_kit.hub import AssetStore
from cellgemma_kit.paths import tokenizer_path
from cellgemma_kit.pipeline import CellGemma, Perturbation
from cellgemma_kit.prompts import wrap_turn

# A shard should run for 30-90 minutes so a spot reclaim costs at most that much work.
# Anchored on the one published throughput point: about 200 predictions at 1,024 new
# tokens with 3 replicates on an L4. It is an estimate, not a measurement.
SHARD_ANCHOR_PREDICTIONS = 200
SHARD_ANCHOR_TOKENS = 1024
SHARD_ANCHOR_REPLICATES = 3
SHARD_MIN, SHARD_MAX = 10, 2000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--perturbations", required=True, help="inputs/perturbations.csv")
    parser.add_argument("--controls-dir", required=True, help="controls/resolved")
    parser.add_argument("--decoder")
    parser.add_argument("--custom-decoder")
    parser.add_argument("--library-depth", type=int)
    parser.add_argument("--pseudobulk-k", type=int)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard-size", default="auto")
    parser.add_argument("--out-dir", default=".")
    return parser.parse_args()


def auto_shard_size(max_new_tokens: int, replicates: int) -> int:
    scaled = (
        SHARD_ANCHOR_PREDICTIONS
        * (SHARD_ANCHOR_TOKENS / max(1, max_new_tokens))
        * (SHARD_ANCHOR_REPLICATES / max(1, replicates))
    )
    return int(min(SHARD_MAX, max(SHARD_MIN, round(scaled))))


def main() -> int:
    args = parse_args()
    outdir = Path(args.out_dir)
    prompts_dir = outdir / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    (outdir / "inputs").mkdir(parents=True, exist_ok=True)

    info = decoders.resolve(args.decoder, args.custom_decoder, args.library_depth, args.pseudobulk_k)
    store = AssetStore.from_env()
    cg = CellGemma(MockBackend(), store)

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path()))

    control_paths = sorted(Path(args.controls_dir).glob("*.json"))
    if not control_paths:
        raise SystemExit(f"No control profiles in {args.controls_dir}.")
    controls = [ControlProfile.load(p, store) for p in control_paths]

    with open(args.perturbations, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit("inputs/perturbations.csv has no rows.")

    shard_size = (
        auto_shard_size(args.max_new_tokens, args.replicates)
        if str(args.shard_size).lower() == "auto"
        else int(args.shard_size)
    )

    index_rows, rejected = [], []
    max_prompt_tokens = 0
    shard_no, in_shard, handle = 0, 0, None

    def open_shard(n: int):
        return gzip.open(prompts_dir / f"shard-{n:04d}.jsonl.gz", "wt", encoding="utf-8")

    handle = open_shard(shard_no)
    try:
        for control in controls:
            # The Source: and Mean Global: sentences depend only on the control, so the
            # per-perturbation work is just the perturbation text.
            for row in rows:
                # The text was already resolved and checked by the validation step, so it
                # is used verbatim rather than rebuilt from the spec here.
                pert = Perturbation(
                    id=row["id"],
                    kind=row.get("type") or "raw",
                    text=row["text"],
                    label=row.get("label") or row["id"],
                )
                bundle = cg.prompt(pert, control)
                wrapped = wrap_turn(bundle.prompt)
                ids = tokenizer.encode(wrapped, add_special_tokens=False).ids
                n_tokens = len(ids)
                pid = f"{row['id']}__{control.cell_id}__{control.decoder}"

                if n_tokens + args.max_new_tokens > MAX_MODEL_LEN:
                    rejected.append({
                        "prediction_id": pid,
                        "perturbation_id": row["id"],
                        "control_id": control.cell_id,
                        "n_prompt_tokens": n_tokens,
                        "max_new_tokens": args.max_new_tokens,
                        "reason": (
                            f"{n_tokens} prompt tokens plus {args.max_new_tokens} new tokens "
                            f"exceeds the {MAX_MODEL_LEN}-token training context. Shorten the "
                            "perturbation (fewer combined genes) or lower max_new_tokens."
                        ),
                    })
                    continue

                if in_shard >= shard_size:
                    handle.close()
                    shard_no += 1
                    in_shard = 0
                    handle = open_shard(shard_no)

                handle.write(json.dumps({
                    "prediction_id": pid,
                    "perturbation_id": row["id"],
                    "control_id": control.cell_id,
                    "decoder": control.decoder,
                    "prompt_token_ids": ids,
                    "n_prompt_tokens": n_tokens,
                    "prompt_sha256": hashlib.sha256(wrapped.encode()).hexdigest(),
                    "seed": prediction_seed(args.seed, pid, args.replicates),
                    "genes_missing_mean_delta": bundle.genes_missing_mean_delta,
                }) + "\n")
                in_shard += 1
                max_prompt_tokens = max(max_prompt_tokens, n_tokens)
                index_rows.append({
                    "prediction_id": pid, "perturbation_id": row["id"],
                    "control_id": control.cell_id, "shard": shard_no,
                    "n_prompt_tokens": n_tokens,
                })
    finally:
        if handle is not None:
            handle.close()

    import pandas as pd

    # Written before the check below, so the message can point at a file that exists, and
    # only when something was rejected: an empty file in the results reads as a failure.
    if rejected:
        pd.DataFrame(rejected).to_csv(outdir / "inputs" / "rejected_length.csv", index=False)

    if not index_rows:
        raise SystemExit(
            f"Every one of the {len(rejected)} predictions was too long to run. "
            "See inputs/rejected_length.csv."
        )

    pd.DataFrame(index_rows).to_csv(prompts_dir / "prompt_index.csv", index=False)

    budget = {
        "max_model_len": min(MAX_MODEL_LEN, max_prompt_tokens + args.max_new_tokens),
        "max_prompt_tokens": max_prompt_tokens,
        "max_new_tokens": args.max_new_tokens,
        "replicates": args.replicates,
        "base_seed": args.seed,
        "shard_size": shard_size,
        "n_shards": shard_no + 1,
        "n_predictions": len(index_rows),
        "n_rejected": len(rejected),
        "decoder": info.name,
        "bos_token_id": BOS_TOKEN_ID,
        "tokenizer": str(tokenizer_path()),
    }
    (prompts_dir / "budget.json").write_text(json.dumps(budget, indent=2), encoding="utf-8")

    if rejected:
        print(f"WARNING: {len(rejected)} prediction(s) rejected as too long.", file=sys.stderr)
    print(
        f"Built {len(index_rows)} prompts in {shard_no + 1} shard(s); "
        f"longest prompt {max_prompt_tokens} tokens, max_model_len {budget['max_model_len']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
