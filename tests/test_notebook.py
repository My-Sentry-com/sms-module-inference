"""
D2_1i-17: the notebook mirrors the inference/ modules verbatim, and it runs end to end.

test_mirrored_cells_equal_their_modules   every cell tagged `design2_1_source` (all parts, in order) equals
                                          the module as tools/build_notebook.py prepares it.
test_notebook_is_current                  rebuilding the notebook changes nothing (no hand edits).
test_notebook_runs_end_to_end (slow)      executes every code cell in order, in one namespace as a kernel
                                          would, with Section 2 overridden to a synthetic calibrated bundle,
                                          a small dataset and null extraction (no API spend).
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os

import pytest

from conftest import BUNDLE, CODE_DIR
from helpers import write_bundle

NB = CODE_DIR / "design2_1_inference.ipynb"
_spec = importlib.util.spec_from_file_location("build_notebook", CODE_DIR / "tools" / "build_notebook.py")
builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(builder)


def _nb() -> dict:
    return json.loads(NB.read_text(encoding="utf-8"))


def test_mirrored_cells_equal_their_modules():
    parts: dict = {}
    for cell in _nb()["cells"]:
        src = cell["metadata"].get("design2_1_source")
        if src:
            parts.setdefault(src, []).append((cell["metadata"]["part"], "".join(cell["source"])))
    expected = {"inference/options.py", "inference/settings.py", "inference/envfile.py", "inference/labels.py", "inference/bundle_search.py",
                "inference/dataset.py", "inference/service_proc.py", "inference/client.py", "inference/evaluate.py",
                "inference/report.py", "inference/pipeline.py", "inference/single.py"}
    assert set(parts) == expected
    for src, chunks in parts.items():
        # A cell drops the chunk's trailing blank lines; between top-level blocks the module has exactly
        # two (PEP 8), so the parts rejoin with "\n\n\n".
        joined = "\n\n\n".join(text.rstrip("\n") for _, text in sorted(chunks)) + "\n"
        assert joined == builder.notebook_source(src), f"{src}: notebook cell differs — run tools/build_notebook.py"


def test_notebook_is_current():
    built = builder.build()
    on_disk = _nb()
    assert [c["source"] for c in built["cells"]] == [c["source"] for c in on_disk["cells"]], \
        "the notebook is stale or hand-edited — run python tools/build_notebook.py"


def test_no_outputs_committed():
    assert all(not c.get("outputs") for c in _nb()["cells"] if c["cell_type"] == "code")


@pytest.mark.slow
def test_notebook_runs_end_to_end(tmp_path, corpus_rows):
    write_bundle(tmp_path / "bundles", "hybrid_claude-opus-4-6_03DEC2026", BUNDLE)
    data = tmp_path / "nb_sample.csv"
    rows = corpus_rows[:8]
    with open(data, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    overrides = {"DATASET_PATH": data, "BUNDLE_SEARCH_ROOT": tmp_path / "bundles", "OUTPUT_ROOT": tmp_path / "out",
                 "NULL_EXTRACTION": True, "REQUIRE_EXTRACTOR_MATCH": False, "CONCURRENCY": 2,
                 "EXTRACTION_FAILURE_POLICY": "design1_parity", "PROGRESS_EVERY": 0, "RUN_SINGLE": False}
    ns: dict = {"__name__": "__main__"}
    cwd = os.getcwd()
    os.chdir(CODE_DIR)                                  # Jupyter starts the kernel in the notebook's folder
    try:
        for i, cell in enumerate(c for c in _nb()["cells"] if c["cell_type"] == "code"):
            exec(compile("".join(cell["source"]), f"<notebook code cell {i}>", "exec"), ns)
            if "SECTION 2 — USER CONFIGURATION" in "".join(cell["source"]):
                ns.update(overrides)
    finally:
        os.chdir(cwd)
    m = ns["METRICS"]
    assert m["coverage"]["rows"] == 8 and m["coverage"]["evaluated"] == 8
    assert m["calibration"]["present"] and m["provenance"]["bundle"]["source"] == "search"
    assert ns["PROC"] is None                           # the service was stopped
    for name in ("metrics.json", "metrics.md", "predictions.csv"):
        assert (ns["RUN"].path / name).exists()
