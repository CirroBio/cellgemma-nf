"""Decoder resolution (including the custom path) and reproducible seeds."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import save_file

from cellgemma_cirro import decoders
from cellgemma_cirro.seeds import SEED_MODULUS, hash32, prediction_seed
from cellgemma_kit.constants import DECODERS, WITHHELD_DECODERS, decoder_info

from .conftest import random_decoder_weights


def write_decoder(directory, genes=("GAPDH", "ACTB"), config=None, seed=11):
    # A decoder is identified by the hash of its weights, so two directories written with
    # the same seed are the same decoder and the first one loaded keeps the registration.
    # Pass a distinct seed wherever a test needs a decoder of its own.
    directory.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: np.ascontiguousarray(v) for k, v in random_decoder_weights(seed=seed).items()},
        str(directory / "model.safetensors"),
    )
    (directory / "config.json").write_text(
        json.dumps(config or {"input_dim": 12, "hidden_dims": [32, 32, 32]})
    )
    (directory / "mean_delta_global.json").write_text(
        json.dumps({g: 0.01 for g in genes})
    )
    return directory


# --------------------------------------------------------------------- decoders
def test_withheld_decoders_are_refused_by_name_with_the_reason():
    for name in ("parse", "l1000", "tisch"):
        assert name in DECODERS  # still in the published table
        with pytest.raises(ValueError, match=WITHHELD_DECODERS[name][:20]):
            decoders.resolve(name)


def test_offered_decoders_are_exactly_the_ten():
    assert decoders.offered_decoders() == [
        "tahoe", "emeraldbay", "sciplex", "k562", "hepg2", "jurkat", "rpe1",
        "norman", "vcc", "dong",
    ]


def test_custom_decoder_is_identified_by_its_weights_not_its_name(tmp_path):
    first = decoders.load_custom_decoder(write_decoder(tmp_path / "a"), 1543, 20)
    # Same bytes under a different directory name must resolve to the same identity, so a
    # renamed copy cannot be passed off as a different decoder.
    second = decoders.load_custom_decoder(write_decoder(tmp_path / "b"), 1543, 20)
    assert first.sha256 == second.sha256
    assert first.name == second.name
    assert first.name.startswith("custom-")
    assert decoder_info(first.name) == first


def test_same_weights_with_a_different_normalization_is_refused(tmp_path):
    # The path may differ, but library_depth decides how control profiles are normalized,
    # so the same weights cannot claim two depths in one run.
    decoders.load_custom_decoder(write_decoder(tmp_path / "g"), 1543, 20)
    with pytest.raises(ValueError, match="already registered"):
        decoders.load_custom_decoder(write_decoder(tmp_path / "h"), 9999, 20)


def test_custom_decoder_requires_a_library_depth(tmp_path):
    with pytest.raises(ValueError, match="library_depth"):
        decoders.load_custom_decoder(write_decoder(tmp_path / "c"), None, 20)


def test_a_trained_decoder_carries_its_own_normalization_values(tmp_path):
    # Train Expression Decoder records both, so a later run does not have to ask the user
    # to copy two numbers out of the README.
    directory = write_decoder(tmp_path / "manifest", seed=41)
    (directory / "training_manifest.json").write_text(
        json.dumps({"library_depth": 42257, "pseudobulk_k": 3, "trained_on": ["AHR"]})
    )
    info = decoders.load_custom_decoder(directory)
    assert info.library_depth == 42257
    assert info.pseudobulk_k == 3


def test_an_explicit_library_depth_beats_the_recorded_one(tmp_path):
    directory = write_decoder(tmp_path / "override", seed=42)
    (directory / "training_manifest.json").write_text(
        json.dumps({"library_depth": 42257, "pseudobulk_k": 3})
    )
    info = decoders.load_custom_decoder(directory, 1543, 20)
    assert (info.library_depth, info.pseudobulk_k) == (1543, 20)


def test_a_decoder_whose_manifest_omits_the_values_is_still_refused(tmp_path):
    # Decoders written before these fields existed have a manifest without them. That has
    # to read as "not recorded", not as zero.
    directory = write_decoder(tmp_path / "old-manifest", seed=43)
    (directory / "training_manifest.json").write_text(json.dumps({"trained_on": ["AHR"]}))
    with pytest.raises(ValueError, match="library_depth"):
        decoders.load_custom_decoder(directory)


def test_custom_decoder_rejects_a_file_that_is_not_a_decoder(tmp_path):
    bad = write_decoder(tmp_path / "d", config={"input_dim": 7, "hidden_dims": [64]})
    with pytest.raises(ValueError, match="not a CellGemma decoder"):
        decoders.load_custom_decoder(bad, 1543, 20)


def test_custom_decoder_accepts_the_orf_symbols_the_published_decoders_use(tmp_path):
    # sciplex, emeraldbay, vcc and dong all carry C5orf22-style keys. Refusing them would
    # mean a decoder Cirro serves by name cannot be handed back through --custom-decoder.
    directory = write_decoder(tmp_path / "e", seed=31)
    (directory / "mean_delta_global.json").write_text(json.dumps({"C5orf22": 0.1, "GAPDH": 0.2}))
    info = decoders.load_custom_decoder(directory, 1543, 20)
    assert info.custom


def test_custom_decoder_rejects_gene_keys_that_differ_only_in_case(tmp_path):
    # Both would fold to C5ORF22 on lookup, and one mean shift would vanish.
    directory = write_decoder(tmp_path / "e2", seed=32)
    (directory / "mean_delta_global.json").write_text(
        json.dumps({"C5orf22": 0.1, "C5ORF22": 0.2, "GAPDH": 0.3})
    )
    with pytest.raises(ValueError, match="differ only in case"):
        decoders.load_custom_decoder(directory, 1543, 20)


def test_custom_decoder_reports_missing_files(tmp_path):
    directory = write_decoder(tmp_path / "f")
    (directory / "mean_delta_global.json").unlink()
    with pytest.raises(ValueError, match="mean_delta_global.json"):
        decoders.load_custom_decoder(directory, 1543, 20)


def test_a_decoder_dataset_can_be_given_instead_of_its_decoder_folder(tmp_path):
    # Cirro's folder picker offers whole datasets, and Train Expression Decoder puts the
    # files under decoder/. Pointing at the dataset is the obvious pick, so it has to work.
    dataset = tmp_path / "dataset"
    write_decoder(dataset / "decoder")
    (dataset / "training_qc.csv").write_text("x\n", encoding="utf-8")

    from_dataset = decoders.load_custom_decoder(dataset, 1543, 20)
    from_folder = decoders.load_custom_decoder(dataset / "decoder", 1543, 20)
    assert from_dataset.name == from_folder.name


def test_a_folder_with_no_decoder_anywhere_is_still_refused(tmp_path):
    empty = tmp_path / "nothing"
    (empty / "decoder").mkdir(parents=True)
    with pytest.raises(ValueError, match="config.json"):
        decoders.load_custom_decoder(empty, 1543, 20)


def test_a_trained_decoder_reports_the_conditions_it_was_fitted_on(tmp_path):
    directory = write_decoder(tmp_path / "t", seed=21)
    (directory / "training_manifest.json").write_text(
        json.dumps({"trained_on": ["drug_a", "drug_b"], "held_out": ["drug_c"]})
    )
    info = decoders.load_custom_decoder(directory, 1543, 20)
    assert decoders.training_conditions(info) == {"drug_a", "drug_b"}


def test_a_decoder_with_no_manifest_reports_nothing_rather_than_an_empty_training_set(tmp_path):
    # Empty means "cannot check". A caller that read it as "trained on nothing" would let
    # every evaluation through, which is the failure this whole check exists to prevent.
    assert decoders.training_conditions(decoder_info("tahoe")) == set()
    info = decoders.load_custom_decoder(write_decoder(tmp_path / "u", seed=22), 1543, 20)
    assert decoders.training_conditions(info) == set()


def test_type_compatibility_warns_but_does_not_raise():
    warnings = decoders.check_type_compatibility({"knockdown"}, decoder_info("tahoe"))
    assert len(warnings) == 1
    assert "tahoe" in warnings[0] and "drug" in warnings[0]
    assert decoders.check_type_compatibility({"drug"}, decoder_info("tahoe")) == []


# ------------------------------------------------------------------------ seeds
def test_hash32_is_stable_across_processes():
    # Python's own hash() is salted per process; this must not be.
    code = (
        "import sys; sys.path.insert(0, 'bin');"
        "from cellgemma_cirro.seeds import hash32; print(hash32('abc', 1))"
    )
    runs = {
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       check=True, env={"PYTHONHASHSEED": str(seed), "PATH": "/usr/bin:/bin"}).stdout.strip()
        for seed in (0, 1, 12345)
    }
    assert len(runs) == 1
    assert runs.pop() == str(hash32("abc", 1))


def test_prediction_seeds_do_not_collide_between_neighbouring_predictions():
    # vLLM gives replicate j the seed base+j, so predictions must be spaced by at least
    # the replicate count or two predictions would share generations.
    replicates = 10
    seeds = [prediction_seed(42, f"pert{i}__ctrl__tahoe", replicates) for i in range(500)]
    assert len(set(seeds)) == len(seeds)
    ordered = sorted(seeds)
    assert all(b - a >= replicates for a, b in zip(ordered, ordered[1:]))


def test_prediction_seed_depends_only_on_the_id_not_the_order():
    first = prediction_seed(42, "drugA__cell0__tahoe", 3)
    assert first == prediction_seed(42, "drugA__cell0__tahoe", 3)
    assert first != prediction_seed(43, "drugA__cell0__tahoe", 3)
    assert 0 <= first < SEED_MODULUS
