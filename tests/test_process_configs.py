"""Checks on the four Cirro process configurations that ship with the workflow.

These configs exist twice: here, and in Cirro-resources, which is what actually registers
the processes. Nothing keeps the two in step, so the version in this copy sat a release
behind for the whole of v1.0.15 while the manifest said otherwise. A mismatch here is the
cheapest place to catch that.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODES = ("predict", "evaluate", "profiles", "train-decoder")


def manifest_version() -> str:
    text = (ROOT / "nextflow.config").read_text(encoding="utf-8")
    match = re.search(r"^\s*version\s*=\s*'([^']+)'", text, re.MULTILINE)
    assert match, "no manifest version in nextflow.config"
    return match.group(1)


@pytest.mark.parametrize("mode", MODES)
def test_the_process_definition_names_the_manifest_version(mode):
    definition = json.loads(
        (ROOT / "cirro" / mode / "1.0" / "process-definition.json").read_text(encoding="utf-8")
    )
    assert definition["code"]["version"] == f"v{manifest_version()}", (
        f"{mode} registers {definition['code']['version']} while the manifest says "
        f"{manifest_version()}. Registering this config would run the wrong release."
    )


@pytest.mark.parametrize("mode", MODES)
def test_every_mapped_parameter_exists_in_the_form(mode):
    """A mapping to a field the form does not have resolves to nothing, silently."""
    base = ROOT / "cirro" / mode / "1.0"
    form = json.loads((base / "process-form.json").read_text(encoding="utf-8"))
    inputs = json.loads((base / "process-input.json").read_text(encoding="utf-8"))

    # Fields live under "properties" wherever it appears -- a conditional field sits inside
    # dependencies or allOf, not at the top level -- so collect from the whole structure.
    fields = set()
    def walk(node):
        if isinstance(node, dict):
            properties = node.get("properties")
            if isinstance(properties, dict):
                fields.update(properties)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
    walk(form["form"])

    missing = [
        (param, path) for param, path in inputs.items()
        if isinstance(path, str) and path.startswith("$.dataset.params.")
        and path.rsplit(".", 1)[1].removesuffix("[*]") not in fields
    ]
    assert not missing, f"{mode} maps parameters with no form field: {missing}"
