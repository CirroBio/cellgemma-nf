"""Readout scoring: the z-score grouping and the blanks that keep it honest."""

from __future__ import annotations

from cellgemma_cirro.tables import h5ad_obs
from cellgemma_kit.screen import add_readout_z, rank_by_readout, readout_t


def row(pid: str, control: str, t: float | None, baseline_only: bool = False) -> dict:
    return {"prediction_id": pid, "control_id": control, "GPNMB_t": t,
            "GPNMB_baseline_only": baseline_only}


def test_z_is_computed_within_each_control_not_pooled():
    # Two cell lines with very different t distributions. Pooling would rank every
    # prediction in line B above every prediction in line A purely because of the line.
    rows = [row(f"a{i}", "lineA", float(i)) for i in range(5)]
    rows += [row(f"b{i}", "lineB", 100.0 + i) for i in range(5)]
    add_readout_z(rows, ["GPNMB"])

    a_values = [r["GPNMB_z"] for r in rows if r["control_id"] == "lineA"]
    b_values = [r["GPNMB_z"] for r in rows if r["control_id"] == "lineB"]
    assert a_values == b_values  # identical spread within each group
    assert min(a_values) < 0 < max(a_values)


def test_baseline_only_rows_get_a_blank_z_but_keep_reference_z():
    rows = [row("p1", "c", 1.0), row("p2", "c", 2.0), row("p3", "c", 3.0, baseline_only=True)]
    add_readout_z(rows, ["GPNMB"])
    assert rows[2]["GPNMB_z"] is None
    # reference_z stays so the screen-wide distribution can be reproduced.
    assert rows[2]["GPNMB_reference_z"] is not None


def test_single_replicate_leaves_t_and_z_undefined():
    assert readout_t(1.0, None, 1) is None
    rows = [row("p1", "c", None), row("p2", "c", None)]
    add_readout_z(rows, ["GPNMB"])
    assert all(r["GPNMB_z"] is None and r["GPNMB_reference_z"] is None for r in rows)


def test_t_uses_the_floor_only_when_sd_is_tiny():
    # t = mean / max(sd/sqrt(n), 1e-3)
    assert readout_t(0.5, 0.2, 4) == 5.0
    assert readout_t(0.5, 0.0, 4) == 500.0


def test_ranking_puts_blanks_last():
    rows = [{"GPNMB_z": 1.0, "id": "a"}, {"GPNMB_z": None, "id": "b"}, {"GPNMB_z": 3.0, "id": "c"}]
    assert [r["id"] for r in rank_by_readout(rows, ["GPNMB"])] == ["c", "a", "b"]


def test_constant_t_across_a_group_gives_zero_not_a_division_error():
    rows = [row(f"p{i}", "c", 2.0) for i in range(4)]
    add_readout_z(rows, ["GPNMB"])
    assert all(r["GPNMB_z"] == 0.0 for r in rows)


# ------------------------------------------------- what reaches the h5ad obs table
def test_an_undefined_statistic_reaches_obs_as_nan_not_as_a_string():
    # A one-replicate run has no replicate agreement, so jaccard_top50 is None for every
    # row. Left as object dtype, anndata writes the column as strings and h5py refuses the
    # None, which fails the whole run at the very last step.
    import numpy as np
    import pandas as pd

    obs = pd.DataFrame(
        {
            "jaccard_top50": [None, None],
            "GPNMB_z": [1.5, None],
            "label": ["MYC knockdown", None],
            "up_genes": [["MYC"], ["TP53"]],
            "n_replicates": [1, 1],
        },
        index=pd.Index(["p1", "p2"], name="prediction_id"),
    )
    out = h5ad_obs(obs)

    assert "up_genes" not in out.columns
    assert out["jaccard_top50"].dtype == float and out["jaccard_top50"].isna().all()
    assert out["GPNMB_z"].tolist()[0] == 1.5 and np.isnan(out["GPNMB_z"].tolist()[1])
    assert out["label"].tolist() == ["MYC knockdown", ""]
    assert out["n_replicates"].tolist() == [1, 1]


def test_a_generation_that_fills_the_budget_is_reported_as_truncated():
    # frac_truncated is how a reader knows a ranked gene list was cut off rather than
    # finished. The mock has to report it the way vLLM does, or every mock-backed run
    # claims nothing was truncated.
    from cellgemma_kit.backends.base import SamplingConfig
    from cellgemma_kit.backends.local import MockBackend

    prompt = "Source: " + " ".join(f"GENE{i:03d}" for i in range(500)) + "\n"
    filled = MockBackend().generate([prompt], 1, SamplingConfig(max_new_tokens=64))[0][0]
    assert filled.completion_tokens == 64
    assert filled.finish_reason == "length"

    roomy = MockBackend().generate([prompt], 1, SamplingConfig(max_new_tokens=4096))[0][0]
    assert roomy.completion_tokens < 4096
    assert roomy.finish_reason == "stop"


def test_unmatched_conditions_are_named_but_capped():
    """One warning per cause, not one per condition.

    A two-row perturbation map over Norman 2019 leaves 234 arms unmapped, which used to
    emit 234 warnings and bury anything that mattered.
    """
    import cg_evaluate

    many = [f"GENE{i:03d}" for i in range(234)]
    assert cg_evaluate.name_list(many).endswith("and 224 more")
    assert cg_evaluate.name_list(many).count(",") == cg_evaluate.NAMES_SHOWN - 1

    # Under the cap every name is shown, and nothing is appended.
    assert cg_evaluate.name_list(["KLF1", "BAK1"]) == "BAK1, KLF1"
    assert "more" not in cg_evaluate.name_list(many[: cg_evaluate.NAMES_SHOWN])
    assert cg_evaluate.name_list([]) == ""


def test_condition_names_do_not_carry_their_numpy_repr():
    """obs labels arrive as numpy scalars, whose repr is np.str_('AHR')."""
    import numpy as np

    import cg_evaluate

    assert cg_evaluate.name_list([str(np.str_("AHR"))]) == "AHR"
