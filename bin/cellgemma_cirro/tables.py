"""Write output tables so they can be read a piece at a time.

Two readers matter and they want different things:

* **The Cirro portal** previews a file only below 50 MB, and has no parquet viewer unless
  the tenant has dashboards enabled. So every table that fits gets a CSV copy.
* **A browser app** (and any range-aware reader) wants parquet - but only if it is written
  for it. PyArrow's default row group is 1,048,576 rows, which puts a whole table in one
  group and forces a reader to fetch all of it. Sorting by the key a reader filters on and
  writing 50,000-row groups turns "show me this perturbation" into a two-megabyte read
  instead of a gigabyte one.

Compression is snappy for tables an app reads, because the zero-dependency browser parquet
readers decode snappy without an extra codec package, and zstd for bulk tables that only
Python touches.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

# Cirro previews files below this size; above it, the portal offers only a download.
PREVIEW_LIMIT_BYTES = 50 * 1024 * 1024

# One row group should be a useful unit on its own. At roughly 3,000 called genes per
# prediction this is about 16 predictions per group.
ROW_GROUP_SIZE = 50_000

APP_COMPRESSION = "snappy"
BULK_COMPRESSION = "zstd"


def h5ad_obs(obs):
    """Make a table of summary rows writable as an AnnData ``obs``.

    The rows hold plain scalars, but some are None where a value is undefined: replicate
    agreement with a single replicate, a readout z-score for a gene the model never called,
    the pseudobulk size of a pooled profile. Pandas keeps such a column as object dtype,
    anndata writes object columns as string arrays, and h5py refuses the None - which fails
    a run at its very last step, after the GPU work is already paid for.

    Numeric columns become float, so None arrives as NaN. Text columns keep their text and
    lose only the None. Lists and dicts are dropped; they belong in the tables, not in obs.
    """
    import pandas as pd
    from pandas.api.types import is_bool_dtype, is_numeric_dtype

    columns = {}
    for name in obs.columns:
        values = obs[name]
        if values.map(lambda v: isinstance(v, (list, dict))).any():
            continue
        if is_numeric_dtype(values) or is_bool_dtype(values):
            columns[name] = values
        elif values.dropna().map(lambda v: isinstance(v, (bool, int, float))).all():
            columns[name] = values.astype(float)
        else:
            columns[name] = values.fillna("").astype(str)
    return pd.DataFrame(columns, index=obs.index)


def write_table(
    rows: Any,
    path_stem: str | Path,
    *,
    sort_by: Sequence[str] | None = None,
    row_group_size: int = ROW_GROUP_SIZE,
    compression: str = APP_COMPRESSION,
    csv_copy: bool = True,
    index_column: str | None = None,
    description: str = "",
) -> dict[str, Any]:
    """Write one table as parquet, plus a CSV copy when it is small enough to preview.

    Args:
        rows: A pandas DataFrame, or a list of dicts.
        path_stem: Output path without a suffix; ``.parquet`` and ``.csv`` are added.
        sort_by: Columns to sort by before writing. Range reads only help when related
            rows sit together, so this is what makes the row groups meaningful.
        index_column: Column whose per-row-group min and max go into the manifest, so a
            reader knows which groups to fetch without probing the file.

    Returns a manifest entry describing what was written.
    """
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    if sort_by:
        missing = [c for c in sort_by if c not in frame.columns]
        if missing:
            raise ValueError(f"Cannot sort by {missing}: not columns of this table.")
        frame = frame.sort_values(list(sort_by), kind="stable").reset_index(drop=True)

    stem = Path(path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    parquet_path = stem.with_suffix(".parquet")

    table = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_table(
        table,
        parquet_path,
        compression=compression,
        row_group_size=row_group_size,
        write_statistics=True,
    )

    entry: dict[str, Any] = {
        "path": str(parquet_path),
        "format": "parquet",
        "compression": compression,
        "rows": int(len(frame)),
        "columns": [str(c) for c in frame.columns],
        "bytes": parquet_path.stat().st_size,
        "description": description,
    }
    if index_column and index_column in frame.columns:
        entry["index_column"] = index_column
        entry["row_groups"] = _row_group_index(parquet_path, index_column)

    if csv_copy:
        csv_path = stem.with_suffix(".csv")
        frame.to_csv(csv_path, index=False)
        size = csv_path.stat().st_size
        if size > PREVIEW_LIMIT_BYTES:
            # A CSV too large to preview is only a slower copy of the parquet.
            csv_path.unlink()
            entry["csv_omitted_bytes"] = size
        else:
            entry["csv"] = {"path": str(csv_path), "bytes": size}

    return entry


def _row_group_index(parquet_path: Path, index_column: str) -> list[dict[str, Any]]:
    """Per-row-group row counts and key ranges, for a reader choosing byte ranges."""
    import pyarrow.parquet as pq

    handle = pq.ParquetFile(parquet_path)
    meta = handle.metadata
    column = meta.schema.names.index(index_column)
    groups = []
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        stats = group.column(column).statistics
        groups.append(
            {
                "index": i,
                "rows": group.num_rows,
                "bytes": group.total_byte_size,
                "min": None if stats is None else _plain(stats.min),
                "max": None if stats is None else _plain(stats.max),
            }
        )
    return groups


def _plain(value: Any) -> Any:
    return value.decode() if isinstance(value, bytes) else value
