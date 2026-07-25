#!/usr/bin/env python3
"""Fail-fast validation for the executed Dicoding experiment notebook."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


NOTEBOOK = Path(__file__).resolve().parent / "Eksperimen_Michael_Dimas_Chrispradipta.ipynb"
MIN_EMBEDDED_PNGS = 3


def fail(message: str) -> None:
    print(f"FAIL: {message}", file=sys.stderr)
    raise SystemExit(1)


notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
counts = [cell.get("execution_count") for cell in code_cells]
expected_counts = list(range(1, len(code_cells) + 1))
outputs = [output for cell in code_cells for output in cell.get("outputs", [])]
output_text = json.dumps(outputs, ensure_ascii=False)
sources = "\n".join("".join(cell.get("source", [])) for cell in code_cells)

errors = [output for output in outputs if output.get("output_type") == "error"]
agg_warnings = output_text.count("FigureCanvasAgg")
png_outputs = [
    output
    for output in outputs
    if isinstance(output.get("data"), dict) and output["data"].get("image/png")
]
output_bearing_cells = sum(bool(cell.get("outputs")) for cell in code_cells)
html_outputs = [
    output
    for output in outputs
    if isinstance(output.get("data"), dict) and output["data"].get("text/html")
]

if counts != expected_counts:
    fail(f"execution counts are {counts}, expected {expected_counts}")
if errors:
    fail(f"found {len(errors)} error output(s)")
if agg_warnings:
    fail(f"found {agg_warnings} FigureCanvasAgg warning(s)")
if len(png_outputs) < MIN_EMBEDDED_PNGS:
    fail(f"found {len(png_outputs)} embedded PNG(s), expected at least {MIN_EMBEDDED_PNGS}")
if not html_outputs:
    fail("no saved HTML/table outputs found")
if output_bearing_cells < 8:
    fail(f"only {output_bearing_cells} code cells contain saved outputs")
if "%matplotlib inline" not in sources:
    fail("the notebook does not explicitly select the inline Matplotlib backend")
if re.search(r"(?:^|[\"'])/(?:home|Users)/", sources):
    fail("an absolute user-home path appears in notebook code")
if "DAGSHUB_TOKEN" in sources:
    fail("a DagsHub token variable appears in notebook code")
for required_text in (
    "Shape:",
    "Missing values:",
    "Duplicate rows:",
    "Rows removed as duplicates:",
    "Saved outputs:",
):
    if required_text not in output_text:
        fail(f"required saved output is missing: {required_text}")

print(
    json.dumps(
        {
            "notebook": NOTEBOOK.name,
            "code_cells": len(code_cells),
            "execution_counts": counts,
            "output_bearing_cells": output_bearing_cells,
            "embedded_png_outputs": len(png_outputs),
            "html_table_outputs": len(html_outputs),
            "error_outputs": len(errors),
            "agg_warning_count": agg_warnings,
            "status": "PASS",
        },
        indent=2,
    )
)
