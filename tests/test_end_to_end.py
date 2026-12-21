"""Run the real entry-point scripts end to end on synthetic data with the mock backend.

The unit tests check the arithmetic; this checks the plumbing. It runs the same commands
the Nextflow modules run - validate, load controls, build prompts, generate, decode, score,
aggregate - against a staged assets directory built here, and asserts the outputs other
things depend on actually appear.

The model is never loaded. The generations come from ``MockBackend`` and are not
predictions; what is being tested is that the files flow and the shapes line up.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from .fixtures import CONTROL_VALUE, N_GENES, build_assets, build_counts, build_perturbations

HELD_OUT = ["drug00", "drug01"]

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "bin"


@pytest.fixture(scope="module")
def assets(tmp_path_factory) -> Path:
    """A staged assets directory with one decoder, three control cells and a tokenizer."""
    pytest.importorskip("tokenizers")
    return build_assets(tmp_path_factory.mktemp("assets"))


def run(script: str, *args: str, assets: Path, cwd: Path) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "CELLGEMMA_ASSETS_DIR": str(assets),
    }
    result = subprocess.run(
        [sys.executable, str(BIN / script), *args],
        cwd=cwd, env=env, capture_output=True, text=True,
    )
    if result.returncode != 0:
        pytest.fail(f"{script} failed:\n{result.stdout}\n{result.stderr}")
    return result


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory, assets) -> Path:
    """Run the whole predict path once; the tests below inspect what it produced."""
    work = tmp_path_factory.mktemp("run")
    table = build_perturbations(work / "perturbations.csv")

    run("cg_validate_perturbations.py", "--perturbations", str(table),
        "--decoder", "tahoe", "--out-dir", str(work), assets=assets, cwd=work)
    run("cg_load_controls.py", "--control-source", "bundled", "--bundled-cells", "0,1",
        "--decoder", "tahoe", "--out-dir", str(work), assets=assets, cwd=work)
    run("cg_build_prompts.py",
        "--perturbations", str(work / "inputs" / "perturbations.csv"),
        "--controls-dir", str(work / "controls" / "resolved"),
        "--decoder", "tahoe", "--replicates", "3", "--max-new-tokens", "128",
        "--seed", "42", "--shard-size", "6", "--out-dir", str(work),
        assets=assets, cwd=work)

    for shard in sorted((work / "prompts").glob("shard-*.jsonl.gz")):
        run("cg_generate.py", "--shard", str(shard),
            "--budget", str(work / "prompts" / "budget.json"),
            "--decoder", "tahoe", "--mock", "--out-dir", str(work),
            assets=assets, cwd=work)
    for part in sorted((work / "raw" / "generations").glob("part-*.jsonl.gz")):
        run("cg_decode_score.py", "--generations", str(part),
            "--controls-dir", str(work / "controls" / "resolved"),
            "--perturbations", str(work / "inputs" / "perturbations.csv"),
            "--decoder", "tahoe", "--readout-genes", "GENE001,GENE002",
            "--out-dir", str(work), assets=assets, cwd=work)

    run("cg_aggregate.py", "--scored-dir", str(work / "scored"), "--decoder", "tahoe",
        "--readout-genes", "GENE001,GENE002", "--out-dir", str(work),
        assets=assets, cwd=work)
    run("cg_explorer.py", "--template", str(REPO / "assets" / "explorer"),
        "--out-dir", str(work), assets=assets, cwd=work)
    return work


def test_validation_resolves_every_row(run_dir):
    import pandas as pd

    resolved = pd.read_csv(run_dir / "inputs" / "perturbations.csv")
    assert len(resolved) == 6
    assert set(resolved["type"]) == {"knockdown"}
    # The knowledge-graph sentence already starts with the gene symbol, so the text must
    # not repeat it: "Gene knockdown: GENE001\nGENE001 functional ...".
    first = resolved.loc[resolved["id"] == "kd1", "text"].iloc[0]
    assert first.startswith("Gene knockdown: GENE001\n")
    assert first.count("GENE001") == 2


def test_two_controls_produce_two_predictions_per_perturbation(run_dir):
    index = (run_dir / "prompts" / "prompt_index.csv").read_text().splitlines()
    assert len(index) - 1 == 12  # 6 perturbations x 2 controls
    budget = json.loads((run_dir / "prompts" / "budget.json").read_text())
    assert budget["n_predictions"] == 12
    assert budget["max_model_len"] == budget["max_prompt_tokens"] + 128


def test_seeds_are_derived_from_the_prediction_id(run_dir):
    from cellgemma_cirro.seeds import prediction_seed

    records = []
    for shard in sorted((run_dir / "prompts").glob("shard-*.jsonl.gz")):
        records.extend(json.loads(line) for line in gzip.open(shard, "rt") if line.strip())
    for record in records:
        assert record["seed"] == prediction_seed(42, record["prediction_id"], 3)
    assert len({r["seed"] for r in records}) == len(records)


def test_generations_carry_the_raw_text(run_dir):
    lines = []
    for part in sorted((run_dir / "raw" / "generations").glob("part-*.jsonl.gz")):
        lines.extend(json.loads(line) for line in gzip.open(part, "rt") if line.strip())
    assert len(lines) == 36  # 12 predictions x 3 replicates
    assert all(record["text"] for record in lines)
    assert all(record["up"] or record["down"] for record in lines)


def test_aggregate_writes_the_tables_other_things_read(run_dir):
    for relative in (
        "tables/screen_ranking.parquet",
        "tables/screen_ranking.csv",
        "tables/top_genes.parquet",
        "tables/readout_scores.parquet",
        "predictions/predictions.h5ad",
        "_index.json",
        "README.md",
    ):
        assert (run_dir / relative).is_file(), f"{relative} was not written"
    assert list((run_dir / "tables" / "residuals_long").glob("*.parquet"))


def test_the_index_records_row_groups_for_range_reads(run_dir):
    index = json.loads((run_dir / "_index.json").read_text())
    assert index["schema_version"] == 1
    assert index["mode"] == "predict"
    ranking = next(f for f in index["files"] if f["path"].endswith("screen_ranking.parquet"))
    assert ranking["index_column"] == "prediction_id"
    assert ranking["row_groups"]
    residuals = next(f for f in index["files"] if f["format"] == "parquet-dataset")
    assert residuals["parts"] and all("min" in p and "max" in p for p in residuals["parts"])


def test_predictions_h5ad_is_sparse_and_zero_where_nothing_was_called(run_dir):
    import anndata as ad
    import scipy.sparse as sp

    adata = ad.read_h5ad(run_dir / "predictions" / "predictions.h5ad")
    assert adata.n_obs == 12
    assert adata.n_vars == N_GENES
    assert sp.issparse(adata.X)
    # Uncalled genes are exactly zero, which is what makes the sparse form lossless.
    assert adata.X.nnz < adata.n_obs * adata.n_vars
    assert np.all(np.isfinite(adata.X.data))


def test_readout_z_is_present_and_blank_only_where_the_gene_was_not_called(run_dir):
    import pandas as pd

    ranking = pd.read_parquet(run_dir / "tables" / "screen_ranking.parquet")
    assert "GENE001_z" in ranking.columns
    baseline_only = ranking["GENE001_baseline_only"].astype(bool)
    assert ranking.loc[baseline_only, "GENE001_z"].isna().all()
    assert ranking.loc[~baseline_only, "GENE001_z"].notna().all()


def test_explorer_is_copied_with_its_data(run_dir):
    assert (run_dir / "index.html").is_file()
    assert (run_dir / "explorer" / "app.js").is_file()
    assert (run_dir / "explorer" / "data" / "summary.js").is_file()
    assert list((run_dir / "explorer" / "data" / "pert").glob("*.js"))
    summary = (run_dir / "explorer" / "data" / "summary.js").read_text()
    assert summary.startswith("window.CG_SUMMARY = ")
    payload = json.loads(summary[len("window.CG_SUMMARY = "):].rstrip().rstrip(";"))
    assert payload["n_predictions"] == 12
    assert payload["readout_genes"] == ["GENE001", "GENE002"]
    assert "Research use only" in payload["research_use_notice"]


def test_both_perturbation_inputs_at_once_is_refused(assets, tmp_path):
    table = tmp_path / "p.csv"
    table.write_text("id,type,genes\nkd0,knockdown,GENE000\n")
    env = {**os.environ, "CELLGEMMA_ASSETS_DIR": str(assets)}
    result = subprocess.run(
        [sys.executable, str(BIN / "cg_validate_perturbations.py"),
         "--perturbations", str(table), "--perturbations-file", str(table),
         "--decoder", "tahoe", "--out-dir", str(tmp_path)],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "exactly one" in result.stderr.lower()


def test_an_unknown_readout_gene_is_refused_before_generation(assets, tmp_path):
    # cg_decode_score makes the same check, but it runs after GENERATE. Catching it here is
    # the difference between a run that fails in seconds and one that fails after the whole
    # GPU bill has been spent.
    table = tmp_path / "p.csv"
    table.write_text("id,type,genes\nkd0,knockdown,GENE000\n")
    env = {**os.environ, "CELLGEMMA_ASSETS_DIR": str(assets)}
    result = subprocess.run(
        [sys.executable, str(BIN / "cg_validate_perturbations.py"),
         "--perturbations", str(table), "--decoder", "tahoe",
         "--readout-genes", "GENE001,GPMNB", "--out-dir", str(tmp_path)],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "GPMNB" in result.stderr
    assert "GENE001" not in result.stderr


def test_an_unusable_id_is_refused_by_name(assets, tmp_path):
    table = tmp_path / "p.csv"
    table.write_text("id,type,genes\nbad id/slash,knockdown,GENE000\n")
    env = {**os.environ, "CELLGEMMA_ASSETS_DIR": str(assets)}
    result = subprocess.run(
        [sys.executable, str(BIN / "cg_validate_perturbations.py"),
         "--perturbations", str(table), "--decoder", "tahoe", "--out-dir", str(tmp_path)],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "bad id/slash" in result.stderr


def test_a_control_built_for_another_decoder_is_refused(assets, tmp_path):
    profile = tmp_path / "wrong.json"
    profile.write_text(json.dumps({
        "decoder": "norman", "cell_id": "x", "metadata": {},
        "expression": {"GENE001": 1.0},
    }))
    env = {**os.environ, "CELLGEMMA_ASSETS_DIR": str(assets)}
    result = subprocess.run(
        [sys.executable, str(BIN / "cg_load_controls.py"),
         "--control-source", "profiles", "--control-profiles", str(profile),
         "--decoder", "tahoe", "--out-dir", str(tmp_path)],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "norman" in result.stderr and "tahoe" in result.stderr


def test_generating_a_shard_with_the_wrong_decoder_is_refused(run_dir, assets):
    # The prompts encode one decoder's gene list. Generating them under another would score
    # the output against genes the prompts never mentioned, and nothing downstream would say
    # so - the run would just be quietly wrong.
    shard = sorted((run_dir / "prompts").glob("shard-*.jsonl.gz"))[0]
    env = {**os.environ, "CELLGEMMA_ASSETS_DIR": str(assets)}
    result = subprocess.run(
        [sys.executable, str(BIN / "cg_generate.py"), "--shard", str(shard),
         "--budget", str(run_dir / "prompts" / "budget.json"),
         "--decoder", "norman", "--mock", "--out-dir", str(run_dir / "wrong")],
        cwd=run_dir, env=env, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "tahoe" in result.stderr and "norman" in result.stderr


def _decoder_with_manifest(directory, trained_on, held_out):
    """A custom decoder that records what it was fitted on, as Train Expression Decoder does."""
    from .test_decoders_and_seeds import write_decoder

    decoder = write_decoder(directory, genes=("GENE000", "GENE001", "GENE002"))
    (decoder / "training_manifest.json").write_text(
        json.dumps({"trained_on": list(trained_on), "held_out": list(held_out),
                    "control_value": "DMSO", "perturbation_column": "condition"}),
        encoding="utf-8",
    )
    return decoder


def _validate(assets, tmp_path, decoder, table):
    env = {**os.environ, "CELLGEMMA_ASSETS_DIR": str(assets)}
    return subprocess.run(
        [sys.executable, str(BIN / "cg_validate_perturbations.py"),
         "--perturbations", str(table), "--custom-decoder", str(decoder),
         "--library-depth", "1543", "--pseudobulk-k", "20",
         "--refuse-training-overlap", "--out-dir", str(tmp_path)],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )


def test_evaluating_a_decoder_on_its_own_training_conditions_is_refused(assets, tmp_path):
    # The decoder has already seen these effect sizes, so the accuracy it would report on
    # them is flattered by its own fit, and no downstream number would say so.
    decoder = _decoder_with_manifest(tmp_path / "dec", ["drug_a", "drug_b"], ["drug_c"])
    table = tmp_path / "map.csv"
    table.write_text("label,id,type,genes\n"
                     "drug_a,kd0,knockdown,GENE000\n"
                     "drug_c,kd2,knockdown,GENE002\n", encoding="utf-8")

    result = _validate(assets, tmp_path, decoder, table)
    assert result.returncode != 0
    assert "drug_a" in result.stderr
    assert "drug_c" not in result.stderr


def test_evaluating_on_the_held_out_conditions_is_allowed(assets, tmp_path):
    decoder = _decoder_with_manifest(tmp_path / "dec", ["drug_a", "drug_b"], ["drug_c"])
    table = tmp_path / "map.csv"
    table.write_text("label,id,type,genes\ndrug_c,kd2,knockdown,GENE002\n", encoding="utf-8")

    result = _validate(assets, tmp_path, decoder, table)
    assert result.returncode == 0, result.stderr


def test_a_decoder_without_a_manifest_does_not_block_evaluation(assets, tmp_path):
    from .test_decoders_and_seeds import write_decoder

    decoder = write_decoder(tmp_path / "plain", genes=("GENE000", "GENE001", "GENE002"))
    table = tmp_path / "map.csv"
    table.write_text("label,id,type,genes\ndrug_a,kd0,knockdown,GENE000\n", encoding="utf-8")

    result = _validate(assets, tmp_path, decoder, table)
    assert result.returncode == 0, result.stderr


@pytest.fixture(scope="module")
def trained_decoder(tmp_path_factory, assets) -> Path:
    """Train a decoder once with two conditions held out.

    Nothing else runs cg_train_decoder.py, and until this existed the holdout branch had
    never executed - not in a test and not in a run. It is the branch that decides whether
    the fidelity table reports generalization or only the fit to its own training rows.
    """
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    work = tmp_path_factory.mktemp("train")
    counts = build_counts(work / "counts.h5ad")
    run("cg_train_decoder.py", "--input", str(counts),
        "--perturbation-column", "treatment", "--control-value", CONTROL_VALUE,
        "--pseudobulk-k", "20",
        "--holdout-perturbations", ",".join(HELD_OUT),
        "--out-dir", str(work), assets=assets, cwd=work)
    return work


def test_the_holdout_is_scored_as_its_own_split(trained_decoder):
    with (trained_decoder / "holdout_fidelity.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["split"] for row in rows} == {"train", "holdout"}
    held = next(row for row in rows if row["split"] == "holdout")
    assert int(held["n_instances"]) > 0


def test_held_out_conditions_are_recorded_and_kept_out_of_training(trained_decoder):
    # Evaluate reads this manifest to refuse scoring a decoder on its own training
    # conditions, so a wrong one here would turn a fit into an apparently earned number.
    manifest = json.loads(
        (trained_decoder / "decoder" / "training_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["held_out"] == HELD_OUT
    assert not set(manifest["trained_on"]) & set(HELD_OUT)
    assert CONTROL_VALUE not in manifest["trained_on"]


def test_training_writes_every_file_the_decoder_loader_requires(trained_decoder):
    from cellgemma_cirro.decoders import REQUIRED_FILES

    for name in REQUIRED_FILES:
        assert (trained_decoder / "decoder" / name).is_file(), name


def test_a_holdout_condition_that_is_not_in_the_data_is_refused(assets, tmp_path):
    pytest.importorskip("sklearn")
    counts = build_counts(tmp_path / "counts.h5ad")
    env = {**os.environ, "CELLGEMMA_ASSETS_DIR": str(assets)}
    result = subprocess.run(
        [sys.executable, str(BIN / "cg_train_decoder.py"), "--input", str(counts),
         "--perturbation-column", "treatment", "--control-value", CONTROL_VALUE,
         "--holdout-perturbations", "drug00,notadrug", "--out-dir", str(tmp_path)],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "notadrug" in result.stderr
    assert "drug00" not in result.stderr
