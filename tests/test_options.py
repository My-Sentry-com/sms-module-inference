"""
D2_1i-21: every setting with a fixed list of values lists EVERY accepted value, with its meaning,
and nothing accepts a value that is not listed.

Guards against the GATE_SCOPE problem (one value shown, the other undocumented) coming back
(GATE_SCOPE itself was retired by D2_1i-24; the tests below check it stays gone):
  * inference/options.py agrees with the runtime's and the service's own lists;
  * the notebook's Section 2 configuration cell names every accepted value;
  * validation and the command-line flags take their lists from options.py.
"""

from __future__ import annotations

import json
import re

import pytest

from design2_1 import config as runtime_config
from design2_1.config import VALID_LLM_METHODS
from inference import options
from inference.batch import build_parser
from inference.settings import PipelineSettings
from service import settings as service_settings

from conftest import CODE_DIR


# ── options.py agrees with the runtime and the service ───────────────────────

def test_gate_scope_is_retired_everywhere():
    """D2_1i-24: no list, setting, flag or notebook value offers gate_scope any more."""
    assert not hasattr(options, "GATE_SCOPES") and "gate_scope" not in options.CHOICE_SETTINGS
    assert not hasattr(runtime_config, "VALID_GATE_SCOPES")
    assert "gate_scope" in runtime_config.RETIRED_SETTINGS
    assert "gate_scope" not in {f.name for f in __import__("dataclasses").fields(PipelineSettings)}
    assert "gate_scope" not in {a.dest for a in build_parser()._actions}
    assert not re.search(r"^GATE_SCOPE\s*=", _config_cell(), flags=re.M)


def test_a_run_started_under_gate_scope_cannot_be_resumed():
    with pytest.raises(ValueError, match="D2_1i-24"):
        PipelineSettings.from_manifest({"gate_scope": "non_whitelisted"})


def test_llm_methods_cover_the_runtime_and_the_pipeline_accepts_claude_only():
    assert set(options.LLM_METHODS) | set(options.RUNTIME_ONLY_LLM_METHODS) == set(VALID_LLM_METHODS)
    assert not set(options.LLM_METHODS) & set(options.RUNTIME_ONLY_LLM_METHODS)
    assert set(options.LLM_METHODS) == {"CLAUDE"}


def test_policies_match_the_service():
    assert set(options.POLICIES) == set(service_settings.POLICIES)
    assert options.DEFAULT_POLICY == service_settings.DEFAULT_POLICY


def test_every_value_has_a_meaning():
    for table in (options.LLM_METHODS, options.RUNTIME_ONLY_LLM_METHODS,
                  options.POLICIES, options.FILE_TYPES, options.SINGLE_SOURCES):
        assert table and all(isinstance(v, str) and len(v) > 20 for v in table.values())


# ── the notebook names every accepted value ──────────────────────────────────

def _config_cell() -> str:
    nb = json.loads((CODE_DIR / "design2_1_inference.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    return next(c for c in cells if "SECTION 2 — USER CONFIGURATION" in c)


@pytest.mark.parametrize("table", ["LLM_METHODS", "RUNTIME_ONLY_LLM_METHODS", "POLICIES",
                                   "FILE_TYPES", "SINGLE_SOURCES"])
def test_section_2_names_every_accepted_value(table):
    cell = _config_cell()
    missing = [v for v in getattr(options, table) if f'"{v}"' not in cell]
    assert not missing, f"Section 2 does not name {missing} of options.{table}; add them to tools/build_notebook.py"


def test_section_2_explains_both_values_of_every_boolean():
    """Every True/False setting in Section 2 has a comment naming it, followed (within its explanation)
    by what True does and what False does."""
    cell = _config_cell()
    comments = "\n".join(line for line in cell.splitlines() if line.lstrip().startswith("#"))
    for name in re.findall(r"^([A-Z_]+)\s*=\s*(?:True|False)\b", cell, flags=re.M):
        at = comments.find(name)
        assert at >= 0, f"{name}: no comment explains it"
        explanation = comments[at:at + 700]
        assert re.search(r"\bTrue\b", explanation) and re.search(r"\bFalse\b", explanation), \
            f"{name}: explain both True and False"


# ── validation and flags use the lists ───────────────────────────────────────

@pytest.mark.parametrize("field,value", [("llm_method", "API"),
                                         ("extraction_failure_policy", "strict")])
def test_unlisted_values_are_refused_with_every_accepted_value(field, value):
    s = PipelineSettings(**{field: value}).resolved()
    with pytest.raises(ValueError) as e:
        s.validate(need_dataset=False)
    for accepted in options.CHOICE_SETTINGS[field]:
        assert repr(accepted) in str(e.value)


def test_listed_values_are_accepted():
    for field, table in options.CHOICE_SETTINGS.items():
        for value in table:
            PipelineSettings(**{field: value}).resolved().validate(need_dataset=False)


def test_unlisted_dataset_type_is_refused(tmp_path):
    p = tmp_path / "data.xlsx"
    p.write_text("x")
    with pytest.raises(ValueError, match=r"\.csv"):
        PipelineSettings(dataset_path=p).resolved().validate(need_dataset=True)


def test_batch_flags_take_their_choices_from_options():
    actions = {a.dest: a for a in build_parser()._actions}
    assert list(actions["extraction_failure_policy"].choices) == list(options.POLICIES)

