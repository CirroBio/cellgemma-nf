"""Get gene symbols out of a user's matrix and check they can be used.

The order of operations here is load-bearing and is the reason this is one function rather
than a few helpers called from several places:

1. Choose the symbol column (the user's choice, else a known column, else ``var_names``).
2. **Detect mouse data while the original case is still intact.** Mouse symbols are title
   case (``Actb``), human are upper (``ACTB``). Once uppercased the two are the same
   string, so neither this test nor the coverage check below can tell them apart - a mouse
   dataset would sail through with high coverage and produce confident nonsense.
3. Uppercase, and sum counts for duplicated symbols.
4. Measure coverage of the decoder's gene list and fail if it is too low.

Step 2 before step 3 is the whole point. CellGemma is human-only.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

# Columns that hold gene symbols, in the order they are tried. 'feature_name' is the
# CELLxGENE convention; 'gene_symbols' is Cell Ranger's; 'gene_symbol' is what STARsolo and
# kallisto write through nf-core/scrnaseq.
SYMBOL_COLUMNS = ("gene_symbols", "gene_symbol", "feature_name", "gene_name")

# Ensembl gene IDs, the usual thing found in var_names when symbols are in a column.
ENSEMBL_RE = re.compile(r"^ENS[A-Z]*G\d{6,}(\.\d+)?$")

COVERAGE_WARN = 0.7
COVERAGE_FAIL = 0.5


class GeneSymbolError(ValueError):
    """Raised when the matrix's gene symbols cannot be used with CellGemma."""


def choose_symbols(
    var: Any, var_names: Sequence[str], symbol_column: str | None = None
) -> tuple[list[str], str]:
    """Return (symbols in their original case, where they came from)."""
    if symbol_column:
        if symbol_column not in var.columns:
            raise GeneSymbolError(
                f"symbol_column={symbol_column!r} is not a column of var. Available: "
                f"{', '.join(map(str, var.columns)) or '(none)'}"
            )
        return [str(s) for s in var[symbol_column]], f"var['{symbol_column}']"

    for column in SYMBOL_COLUMNS:
        if column in getattr(var, "columns", []):
            return [str(s) for s in var[column]], f"var['{column}']"

    symbols = [str(s) for s in var_names]
    if symbols and _fraction(symbols, lambda s: bool(ENSEMBL_RE.match(s))) > 0.5:
        raise GeneSymbolError(
            "var_names look like Ensembl gene IDs and no symbol column was found. "
            f"CellGemma needs HGNC symbols. Tried columns: {', '.join(SYMBOL_COLUMNS)}. "
            "Pass symbol_column with the name of the column holding symbols."
        )
    return symbols, "var_names"


def _fraction(values: Sequence[str], predicate) -> float:
    if not values:
        return 0.0
    return sum(1 for v in values if predicate(v)) / len(values)


def check_not_mouse(symbols: Sequence[str]) -> None:
    """Refuse title-case symbol sets. Must run before uppercasing.

    CellGemma was trained on human data only, and its vocabulary holds human gene symbols.
    Mouse symbols uppercase onto human ones, so this is the only point at which the
    difference is visible.
    """
    informative = [s for s in symbols if len(s) >= 3 and s[:1].isalpha()]
    if len(informative) < 50:
        return
    upper_only = _fraction(informative, lambda s: s.isupper())
    title_like = _fraction(informative, lambda s: s[:1].isupper() and any(c.islower() for c in s[1:]))
    if title_like > upper_only:
        example = next(
            (s for s in informative if s[:1].isupper() and any(c.islower() for c in s[1:])), ""
        )
        raise GeneSymbolError(
            f"{title_like:.0%} of gene symbols are title case (for example {example!r}), which "
            "means mouse data. CellGemma is trained on human cells only and has no mouse mode; "
            "uppercasing mouse symbols would produce confident predictions about the wrong "
            "species. Use a human dataset."
        )


def upper_symbols(symbols: Sequence[str]) -> list[str]:
    return [s.strip().upper() for s in symbols]


def coverage_report(
    symbols: Sequence[str], decoder_genes: Sequence[str], decoder_name: str
) -> dict[str, Any]:
    """Coverage of the decoder's gene list, with the failure message a user can act on."""
    present = set(symbols)
    matched = sum(1 for g in decoder_genes if g in present)
    fraction = matched / len(decoder_genes) if decoder_genes else 0.0
    report = {
        "decoder": decoder_name,
        "input_genes": len(symbols),
        "decoder_genes": len(decoder_genes),
        "decoder_genes_matched": matched,
        "decoder_gene_coverage": round(fraction, 4),
        "pass": fraction >= COVERAGE_FAIL,
        "warning": None,
    }
    if fraction < COVERAGE_FAIL:
        raise GeneSymbolError(
            f"Only {fraction:.1%} of the {decoder_name} decoder's {len(decoder_genes)} genes are "
            f"present ({matched} matched). Below {COVERAGE_FAIL:.0%} the control profile cannot "
            "describe the cell. The usual causes are Ensembl IDs instead of symbols, the wrong "
            "symbol column, or a targeted panel rather than whole transcriptome."
        )
    if fraction < COVERAGE_WARN:
        report["warning"] = (
            f"{fraction:.1%} of the {decoder_name} gene list is present. Below "
            f"{COVERAGE_WARN:.0%} the Source: sentence may omit genes the model expects."
        )
    return report


def prepare(
    var: Any,
    var_names: Sequence[str],
    decoder_genes: Sequence[str],
    decoder_name: str,
    symbol_column: str | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Run the whole sequence and return (uppercased symbols, QC report)."""
    symbols, origin = choose_symbols(var, var_names, symbol_column)
    check_not_mouse(symbols)
    upper = upper_symbols(symbols)
    report = coverage_report(upper, decoder_genes, decoder_name)
    report["symbol_source"] = origin
    report["duplicate_symbols"] = len(upper) - len(set(upper))
    return upper, report
