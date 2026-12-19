"""Gene symbol handling, where the order of operations is the whole point."""

from __future__ import annotations

import pandas as pd
import pytest

from cellgemma_cirro.genes import GeneSymbolError, choose_symbols, coverage_report, prepare

HUMAN = [f"GENE{i:03d}" for i in range(200)]


def var_with(column: str | None, values: list[str]) -> pd.DataFrame:
    return pd.DataFrame({column: values}) if column else pd.DataFrame(index=range(len(values)))


def test_mouse_symbols_are_refused_before_uppercasing():
    # This is the test that matters: uppercased mouse symbols collide with human ones, so
    # if the check ran after uppercasing, this data would pass with high coverage.
    mouse = [g.capitalize() for g in HUMAN]
    with pytest.raises(GeneSymbolError, match="mouse"):
        prepare(var_with("gene_symbols", mouse), mouse, HUMAN, "tahoe")


def test_human_symbols_pass():
    symbols, report = prepare(var_with("gene_symbols", HUMAN), HUMAN, HUMAN, "tahoe")
    assert symbols == HUMAN
    assert report["decoder_gene_coverage"] == 1.0
    assert report["symbol_source"] == "var['gene_symbols']"


def test_mixed_case_human_symbols_are_matched_after_uppercasing():
    # Seven published decoders carry keys like C5orf22. Both sides must be uppercased or
    # these drop silently.
    decoder_genes = ["C5ORF22", "GAPDH", "ACTB"]
    data = ["C5orf22", "GAPDH", "ACTB"]
    symbols, report = prepare(var_with("gene_symbols", data), data, decoder_genes, "tahoe")
    assert symbols == ["C5ORF22", "GAPDH", "ACTB"]
    assert report["decoder_genes_matched"] == 3


def test_ensembl_var_names_without_a_symbol_column_are_refused():
    ids = [f"ENSG{i:011d}" for i in range(200)]
    with pytest.raises(GeneSymbolError, match="Ensembl"):
        choose_symbols(var_with(None, ids), ids)


def test_low_coverage_fails_with_a_reason():
    present = HUMAN[:50]
    with pytest.raises(GeneSymbolError, match="Ensembl IDs instead of symbols"):
        coverage_report(present, HUMAN, "tahoe")


def test_coverage_between_the_thresholds_warns_but_passes():
    report = coverage_report(HUMAN[:120], HUMAN, "tahoe")
    assert report["pass"] is True
    assert "60.0%" in report["warning"]


def test_symbol_column_is_preferred_over_var_names():
    symbols, source = choose_symbols(
        pd.DataFrame({"gene_symbols": HUMAN, "other": HUMAN[::-1]}), HUMAN,
        symbol_column="other",
    )
    assert symbols == HUMAN[::-1]
    assert source == "var['other']"
