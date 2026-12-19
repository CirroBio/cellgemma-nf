"""Output tables written for range reads, and the sampling settings that must not drift."""

from __future__ import annotations

import pyarrow.parquet as pq
import pytest

from cellgemma_cirro.tables import PREVIEW_LIMIT_BYTES, ROW_GROUP_SIZE, write_table
from cellgemma_kit.backends.base import SamplingConfig
from cellgemma_kit.constants import (
    BOS_TOKEN_ID,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    EOS_TOKEN_ID,
    EOT_TOKEN_ID,
)


# ------------------------------------------------------------------- sampling
def test_sampling_defaults_match_googles_generation_config():
    # vLLM's own defaults are top_p=1.0, top_k=0. Passing these explicitly is the only
    # thing standing between the pipeline and a silently different sampling distribution.
    sampling = SamplingConfig()
    assert (sampling.temperature, sampling.top_k, sampling.top_p) == (0.7, 64, 0.95)
    assert (DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P) == (0.7, 64, 0.95)


def test_token_ids_match_the_published_tokenizer():
    assert (BOS_TOKEN_ID, EOS_TOKEN_ID, EOT_TOKEN_ID) == (2, 1, 106)


def test_sampling_rejects_an_impossible_output_length():
    with pytest.raises(ValueError, match="max_new_tokens"):
        SamplingConfig(max_new_tokens=20000)


# --------------------------------------------------------------------- tables
def rows(n: int, prefix: str = "p") -> list[dict]:
    return [{"prediction_id": f"{prefix}{i:05d}", "gene": f"G{i % 7}", "value": i * 0.5}
            for i in range(n)]


def test_row_groups_are_small_enough_to_be_worth_fetching(tmp_path):
    # PyArrow's default row group is 1,048,576 rows, which puts the whole table in one
    # group and makes a range read pointless.
    entry = write_table(rows(4000), tmp_path / "t", sort_by=["prediction_id"],
                        index_column="prediction_id", row_group_size=500)
    assert entry["rows"] == 4000
    assert len(entry["row_groups"]) == 8
    assert all(group["rows"] == 500 for group in entry["row_groups"])


def test_the_manifest_records_each_row_groups_key_range(tmp_path):
    entry = write_table(rows(1000), tmp_path / "t", sort_by=["prediction_id"],
                        index_column="prediction_id", row_group_size=250)
    groups = entry["row_groups"]
    assert groups[0]["min"] == "p00000"
    assert groups[0]["max"] == "p00249"
    assert groups[-1]["max"] == "p00999"
    # Ranges must not overlap, or a reader cannot pick one group per key.
    assert all(a["max"] < b["min"] for a, b in zip(groups, groups[1:]))


def test_sorting_happens_before_writing(tmp_path):
    shuffled = rows(100)[::-1]
    entry = write_table(shuffled, tmp_path / "t", sort_by=["prediction_id"],
                        index_column="prediction_id", row_group_size=10)
    table = pq.read_table(entry["path"])
    ids = table.column("prediction_id").to_pylist()
    assert ids == sorted(ids)


def test_a_csv_copy_is_written_when_it_fits_the_preview_limit(tmp_path):
    entry = write_table(rows(10), tmp_path / "small")
    assert "csv" in entry
    assert entry["csv"]["bytes"] < PREVIEW_LIMIT_BYTES


def test_an_oversized_csv_is_dropped_rather_than_shipped(tmp_path, monkeypatch):
    monkeypatch.setattr("cellgemma_cirro.tables.PREVIEW_LIMIT_BYTES", 100)
    entry = write_table(rows(1000), tmp_path / "big")
    assert "csv" not in entry
    assert entry["csv_omitted_bytes"] > 100
    assert not (tmp_path / "big.csv").exists()


def test_sorting_by_a_missing_column_fails_loudly(tmp_path):
    with pytest.raises(ValueError, match="not columns"):
        write_table(rows(10), tmp_path / "t", sort_by=["nope"])


def test_default_row_group_size_is_the_documented_one():
    assert ROW_GROUP_SIZE == 50_000
