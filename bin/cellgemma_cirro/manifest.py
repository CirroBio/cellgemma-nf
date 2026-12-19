"""The run's ``_index.json``: what is in this dataset and how to read it.

Written at the output root so a reader - the Explorer, a browser app, a script - can learn
the shape of a run from one small file instead of probing large ones. For each sorted
parquet it carries the row-group row counts and key ranges, which is what lets a reader
fetch a few megabytes for one perturbation rather than the whole table.

The leading underscore is deliberate: Cirro's Web Viewer ignores folders and files starting
with ``_`` or ``.``, so this never competes with ``index.html`` for the viewer's attention.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


class Manifest:
    """Collects file entries during a run and writes them at the end."""

    def __init__(self, mode: str, outdir: str | Path, **run_fields: Any) -> None:
        self.mode = mode
        self.outdir = Path(outdir)
        self.run = dict(run_fields)
        self.files: list[dict[str, Any]] = []
        self.warnings: list[str] = []

    def add(self, entry: dict[str, Any]) -> dict[str, Any]:
        """Record a file written by :func:`cellgemma_cirro.tables.write_table`."""
        entry = dict(entry)
        entry["path"] = self._relative(entry["path"])
        if "csv" in entry:
            entry["csv"] = {**entry["csv"], "path": self._relative(entry["csv"]["path"])}
        self.files.append(entry)
        return entry

    def add_file(self, path: str | Path, description: str, fmt: str | None = None) -> None:
        """Record a file written by something other than the table writer."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Cannot add {path} to the manifest: it was not written.")
        self.files.append(
            {
                "path": self._relative(path),
                "format": fmt or path.suffix.lstrip("."),
                "bytes": path.stat().st_size,
                "description": description,
            }
        )

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    def _relative(self, path: str | Path) -> str:
        path = Path(path)
        try:
            return str(path.resolve().relative_to(self.outdir.resolve()))
        except ValueError:
            return str(path)

    def write(self, provenance: dict[str, Any] | None = None) -> Path:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "mode": self.mode,
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run": self.run,
            "warnings": self.warnings,
            "files": sorted(self.files, key=lambda f: f["path"]),
        }
        if provenance is not None:
            payload["provenance"] = provenance
        path = self.outdir / "_index.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return path
