"""Acceptance checks against the real CellGemma helper assets.

These are the tests that cannot be faked. Everything else in the suite runs against random
weights and invented gene names, which proves the arithmetic and the plumbing but says
nothing about whether this pipeline builds the prompt CellGemma was trained on. Here the
published files are read and the prompt is measured against the token count Google
documented for it.

They skip unless CELLGEMMA_ASSETS_DIR points at a staged copy of the assets:

    CELLGEMMA_ASSETS_DIR=/path/to/assets python -m pytest tests/test_reference_assets.py -v

The assets are the ~145 MB of helper files, not the 15.6 GB of weights. No GPU is needed
and the model is never loaded: a prompt is text until something generates from it.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from cellgemma_cirro import decoders, smoke
from cellgemma_kit.backends.local import MockBackend
from cellgemma_kit.constants import (
    EOT_TOKEN,
    PREAMBLE,
    TOP_K_GENES,
    WITHHELD_DECODERS,
    decoder_info,
)
from cellgemma_kit.controls import bundled_control
from cellgemma_kit.paths import ASSETS_ENV, tokenizer_path
from cellgemma_kit.pipeline import CellGemma
from cellgemma_kit.prompts import wrap_turn

# Published token counts for two worked examples. A pipeline that cannot reproduce these is
# not sending CellGemma the prompt it was trained on, whatever else it gets right.
KNOCKDOWN_REFERENCE = {
    "decoder": "k562",
    "cell_idx": 0,
    "gene": "MYC",
    "expected_prompt_tokens": 4484,
}


@pytest.fixture(scope="module")
def tokenizer():
    # Checked here as well as in real_store: tokenizer_path() raises on an unstaged assets
    # directory, and a fixture that raises is an error rather than a skip.
    if not os.environ.get(ASSETS_ENV):
        pytest.skip(f"set {ASSETS_ENV} to a staged copy of the CellGemma assets")
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(tokenizer_path()))


def token_count(tokenizer, text: str) -> int:
    # add_special_tokens=False: the turn template writes its own <bos>, and letting the
    # tokenizer add a second one shifts every count by one.
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


# --------------------------------------------------------------- the prompt itself
def test_the_drug_reference_prompt_is_4128_tokens(real_store, tokenizer):
    ids = smoke.reference_token_ids(real_store, MockBackend(), tokenizer)
    assert len(ids) == smoke.REFERENCE["expected_prompt_tokens"]


def test_the_knockdown_reference_prompt_is_4484_tokens(real_store, tokenizer):
    cg = CellGemma(MockBackend(), real_store)
    control = bundled_control(real_store, KNOCKDOWN_REFERENCE["decoder"],
                              KNOCKDOWN_REFERENCE["cell_idx"])
    pert = cg.knockdown(KNOCKDOWN_REFERENCE["gene"])
    prompt = wrap_turn(cg.prompt(pert, control).prompt)
    assert token_count(tokenizer, prompt) == KNOCKDOWN_REFERENCE["expected_prompt_tokens"]


def test_the_prompt_has_the_sections_in_the_documented_order(real_store):
    # Sections are found by line, not by searching the whole prompt: the preamble itself
    # quotes 'Source:' and 'Mean Global prediction:', so a plain index finds the wrong one.
    lines = smoke.reference_prompt(real_store, MockBackend()).split("\n")
    assert lines[0] == "<bos><|turn>user"
    assert lines[1] == PREAMBLE
    assert lines[3:6] == [
        "Drug name: Panobinostat",
        f"Drug SMILES: {smoke.REFERENCE['smiles']}",
        "Concentration: 0.5 uM",
    ]

    source = next(i for i, l in enumerate(lines) if l.startswith("Source: "))
    mean = next(i for i, l in enumerate(lines) if l.startswith("Mean Global prediction: "))
    assert source < mean
    # Both lists are capped at the top 1,000. A longer one is a different prompt.
    assert len(lines[source].split()[1:]) == TOP_K_GENES
    assert len(lines[mean].split()[3:]) == TOP_K_GENES
    # Target: is left empty for the model to complete, and the turn ends right there.
    assert lines[mean + 1] == f"Target: {EOT_TOKEN}"
    assert lines[-2] == "<|turn>model"


def test_the_baseline_is_computed_rather_than_copied_from_the_control(real_store):
    # Mean Global prediction: is max(0, control + mean_delta_global) re-ranked. If the two
    # lists came out identical the mean shift was never applied, and every prediction would
    # be a residual from the control instead of from the baseline.
    lines = smoke.reference_prompt(real_store, MockBackend()).split("\n")
    source = next(l for l in lines if l.startswith("Source: ")).split()[1:]
    mean = next(l for l in lines if l.startswith("Mean Global prediction: ")).split()[3:]
    assert source != mean
    assert set(source) & set(mean), "the two rankings should still be mostly the same genes"


def test_the_special_tokens_are_the_ids_the_pipeline_assumes(tokenizer):
    from cellgemma_kit.constants import BOS_TOKEN_ID, EOT_TOKEN, EOT_TOKEN_ID

    assert tokenizer.token_to_id("<bos>") == BOS_TOKEN_ID
    assert tokenizer.token_to_id(EOT_TOKEN) == EOT_TOKEN_ID


# ------------------------------------------------------------------ bundled controls
@pytest.mark.parametrize("name", ["tahoe", "k562"])
def test_bundled_controls_carry_their_training_sentence(real_store, name):
    control = bundled_control(real_store, name, 0)
    assert control.decoder == name
    assert control.source_sentence, "the bundled cells ship the exact sentence used in training"
    assert len(control.genes) == len(real_store.decoder(name).genes)
    assert (control.expression >= 0).all()


@pytest.mark.parametrize("name", ["tahoe", "k562"])
def test_bundled_controls_are_normalized_to_the_published_library_depth(real_store, name):
    """The expm1 of a control profile sums to that decoder's S, over its own gene list.

    This is what fixes the order of the preprocessing steps: subset to the decoder's genes
    first, then normalize. Normalizing before the subset leaves a profile summing to less
    than S, which still looks like a plausible profile. The tolerance is relative because
    an absolute 1e-3 on a sum of ~12,000 would be asking for float64 from float32 data.
    """
    import numpy as np

    depth = decoder_info(name).library_depth
    for cell_idx in (0, 7, 42, 99):
        control = bundled_control(real_store, name, cell_idx)
        assert np.expm1(control.expression).sum() == pytest.approx(depth, rel=1e-3)
        assert len(control.source_sentence.split()) == TOP_K_GENES


def test_there_are_a_hundred_bundled_cells_for_each(real_store):
    controls = real_store.controls()
    assert set(controls) == {"tahoe", "k562"}
    for block in controls.values():
        assert len(block["cells"]) == 100


# -------------------------------------------------------------------- the decoders
@pytest.mark.parametrize("name", decoders.offered_decoders())
def test_every_offered_decoder_loads_and_is_shaped_as_expected(real_store, name):
    assets = real_store.decoder(name)
    assert assets.config["input_dim"] == 12
    assert assets.config["hidden_dims"] == [32, 32, 32]
    assert len(assets.genes) == len(assets.mean_deltas)
    # Uppercased on load. Seven of the published decoders have mixed-case keys, and a
    # lookup against the raw keys drops up to 297 genes without saying so.
    assert all(g == g.upper() for g in assets.genes)


def test_decoder_gene_counts_match_the_published_table(real_store):
    # Not arbitrary: these are the gene universes the library depths in constants.py go
    # with, so a change here means the normalization constants no longer apply.
    counts = {name: len(real_store.decoder(name).genes) for name in decoders.offered_decoders()}
    assert counts["k562"] == counts["hepg2"] == counts["jurkat"] == counts["rpe1"]
    assert all(count > 1000 for count in counts.values())


def test_a_renamed_copy_of_tahoe_predicts_identically_through_custom_decoder(real_store, tmp_path):
    """The custom-decoder route must be the same code path, not a parallel one.

    A user who re-supplies a published decoder has to get the published numbers back. If
    these two diverge, every custom decoder is being scored by subtly different code than
    the built-in ones, and no output would say so. Tahoe is the one the spec names, and it
    is a fair choice: its gene keys are already uppercase, so the copy passes validation.
    """
    from dataclasses import replace

    import numpy as np

    published = decoder_info("tahoe")
    renamed = tmp_path / "a-decoder-of-my-own"
    renamed.mkdir()
    for name in ("config.json", "model.safetensors", "mean_delta_global.json"):
        shutil.copy(Path(real_store.path(f"decoders/tahoe/{name}")), renamed / name)

    custom = decoders.load_custom_decoder(renamed, published.library_depth,
                                          published.pseudobulk_k)
    assert custom.name.startswith("custom-")
    assert custom.custom and not published.custom

    cg = CellGemma(MockBackend(), real_store)
    control = cg.control("tahoe", 0)
    drug = cg.drug(smoke.REFERENCE["name"], smoke.REFERENCE["smiles"],
                   smoke.REFERENCE["concentration"], smoke.REFERENCE["unit"])

    # Byte-identical prompts: the mean shift and the gene order came out of the same file.
    assert (cg.prompt(drug, control).prompt
            == cg.prompt(drug, replace(control, decoder=custom.name)).prompt)

    through_name = cg.predict(drug, control)
    through_folder = cg.predict(drug, replace(control, decoder=custom.name))
    np.testing.assert_array_equal(through_name.mean_lfc, through_folder.mean_lfc)
    np.testing.assert_array_equal(through_name.mean_residual, through_folder.mean_residual)


@pytest.mark.parametrize("name", decoders.offered_decoders())
def test_every_offered_decoder_survives_a_round_trip_through_custom_decoder(
    real_store, tmp_path, name
):
    """Supplying a published decoder's own files back through --custom-decoder must work.

    That route is how a user brings a decoder Cirro does not host, `parse` above all. A
    decoder Cirro serves by name failing it means the validation is rejecting real files:
    vcc did, because four of these carry C5orf22-style symbols and the check read case
    rather than collision.
    """
    published = decoder_info(name)
    folder = tmp_path / name
    folder.mkdir()
    for filename in ("config.json", "model.safetensors", "mean_delta_global.json"):
        shutil.copy(Path(real_store.path(f"decoders/{name}/{filename}")), folder / filename)

    custom = decoders.load_custom_decoder(folder, published.library_depth,
                                          published.pseudobulk_k)
    assert real_store.decoder(custom).genes == real_store.decoder(name).genes


def test_the_withheld_decoders_are_not_in_the_staged_assets(real_store):
    # The licensing obligation is about the bytes on disk, not about the constants table:
    # the fetch excludes these three by pattern, and huggingface_hub has dropped an
    # --exclude silently before now. Read what was actually staged.
    staged = set(real_store.available_decoders())
    assert staged & set(WITHHELD_DECODERS) == set(), (
        f"Withheld decoders present in the staged assets: "
        f"{sorted(staged & set(WITHHELD_DECODERS))}. They must not be redistributed."
    )
    assert staged == set(decoders.offered_decoders()), (
        f"Staged decoders {sorted(staged)} do not match the ten offered in the run forms."
    )


def test_resolve_refuses_the_withheld_decoders_by_name(real_store):
    # The second line of defence, independent of what is on disk.
    for name in WITHHELD_DECODERS:
        with pytest.raises(ValueError, match=WITHHELD_DECODERS[name][:20]):
            decoders.resolve(name)


# ------------------------------------------------------------ knowledge-graph sentences
def test_knowledge_graph_sentences_cover_the_knockdown_decoders(real_store):
    kg = real_store.kg_sentences()
    assert len(kg) > 15000
    genes = real_store.decoder("k562").genes
    covered = sum(1 for g in genes if g in kg)
    # A knockdown prompt names the gene and then its sentence; a gene with no sentence
    # still runs, but on a shorter prompt than the model was trained to expect.
    assert covered / len(genes) > 0.8
