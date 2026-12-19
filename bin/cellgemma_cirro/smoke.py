"""The reference prompt every GPU task checks itself against before generating.

CellGemma has failure modes that do not raise: in FP16 it returns empty output, and with a
wrong chat template or a mismatched tokenizer it returns fluent text that is not genes. A
shard that hits one of those produces a file of nothing in particular, at full GPU cost,
and the problem surfaces much later as "the results look odd".

So each task rebuilds one published prompt - Panobinostat at 0.5 uM on the first bundled
tahoe control cell - asserts it tokenizes to the documented 4,128 tokens, and generates 64
tokens greedily. The token count catches tokenizer and template problems before any
generation; the output check catches dtype problems after. It costs about a minute.
"""

from __future__ import annotations

from typing import Any

from cellgemma_kit.controls import bundled_control
from cellgemma_kit.hub import AssetStore
from cellgemma_kit.pipeline import CellGemma
from cellgemma_kit.prompts import wrap_turn

# From the model card's worked example. RDKit canonical form; do not retype it.
REFERENCE = {
    "decoder": "tahoe",
    "cell_idx": 0,
    "name": "Panobinostat",
    "smiles": "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
    "concentration": 0.5,
    "unit": "uM",
    "expected_prompt_tokens": 4128,
}


def reference_prompt(store: AssetStore, backend: Any) -> str:
    """The wrapped reference prompt, ready to tokenize."""
    cg = CellGemma(backend, store)
    control = bundled_control(store, REFERENCE["decoder"], REFERENCE["cell_idx"])
    pert = cg.drug(
        REFERENCE["name"], REFERENCE["smiles"], REFERENCE["concentration"], REFERENCE["unit"]
    )
    return wrap_turn(cg.prompt(pert, control).prompt)


def reference_token_ids(store: AssetStore, backend: Any, tokenizer: Any) -> list[int]:
    return tokenizer.encode(reference_prompt(store, backend), add_special_tokens=False).ids
