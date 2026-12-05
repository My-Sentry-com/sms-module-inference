"""
D2_1i-03: design2_1/ is design1_1/ plus Design 2's blacklist lock plus two changes of its own
(_paths.py settings, the extractor check). Every other module is byte-identical, except the
modules the combination rules change (D2_1i-23 to D2_1i-27: the new combination.py, the gate
without OVR#1, the URL reason codes, their phrases and the user wording) and gate_scope's
retirement (D2_1i-24: config.py, provider.py).

Skips cleanly when design1_1_depArchitecture/ is not next to this folder: the folder is
independent (D2_1i-01), and this test only guards the copy while the original is available.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import CODE_DIR

DESIGN1_1 = CODE_DIR.parent / "design1_1_depArchitecture" / "design1_1"
DESIGN2 = CODE_DIR.parent / "design2_depArchitecture" / "design2"
OURS = CODE_DIR / "design2_1"
ALLOWED_TO_DIFFER = {"__init__.py", "_paths.py", "config.py", "classifier.py", "bundle.py",
                     # D2_1i-23 to D2_1i-27 (combination rules) and D2_1i-24 (gate_scope retired)
                     "gate.py", "reasons.py", "explanation.py", "placeholders.py", "provider.py"}
ADDED = {"combination.py"}                                  # D2_1i-23

# Design 1_1 classifier lines the combination table replaces (D2_1i-23, D2_1i-24): the verdict,
# score split, override fields and gate_scope now come from the table, not the gate.
_REPLACED_BY_COMBINATION = ("gate_scope", "g.fired", "g.decision_path", "g.override_reason",
                            "url_hard_override", "url_trace = url.get")

pytestmark = pytest.mark.skipif(not DESIGN1_1.is_dir(), reason="design1_1 not present; copy check skipped")


def _names(d: Path) -> set:
    return {p.name for p in d.glob("*.py")}


def test_same_module_set():
    assert _names(DESIGN1_1) | ADDED == _names(OURS)


def test_every_other_module_is_byte_identical():
    for name in sorted(_names(DESIGN1_1) - ALLOWED_TO_DIFFER):
        assert (DESIGN1_1 / name).read_bytes() == (OURS / name).read_bytes(), name


def _code_lines(path: Path) -> set:
    return {ln.strip() for ln in path.read_text().splitlines() if ln.strip()}


def test_classifier_keeps_every_design1_1_code_line_and_has_the_lock():
    ours = _code_lines(OURS / "classifier.py")
    rewritten = {   # lines the docstring, the lock and the extractor check legitimately replace
        "Design 1_1 runtime classifier (§6) — design 1's classifier plus calibrated scores.",
        "extractor: Extractor, load_timings_ns: dict):",
        'def load(cls, config: RuntimeConfig) -> "Classifier":',
        "return cls(config, refdata, bundle, extractor, timings)",
        "bundle, bundle_timings = load_bundle(config.bundle_path,",
        "require_calibrators=config.require_calibrators)",
    }
    for s in _code_lines(DESIGN1_1 / "classifier.py") - rewritten:
        if any(marker in s for marker in _REPLACED_BY_COMBINATION):
            continue
        assert s in ours, s
    if DESIGN2.is_dir():                                   # the lock lines come from Design 2 unchanged
        for s in ("lock.acquire()", "T[LOCK_WAIT_STAGE] = time.perf_counter_ns() - t0", "lock.release()"):
            assert s in _code_lines(DESIGN2 / "classifier.py") and s in ours


def test_bundle_differs_only_by_the_extractor_check():
    a = (DESIGN1_1 / "bundle.py").read_text()
    b = (OURS / "bundle.py").read_text()
    assert "expected_extractor_model" not in a and "expected_extractor_model" in b
    for s in _code_lines(DESIGN1_1 / "bundle.py") - {
            "def load_bundle(path: Path, require_calibrators: bool = False) -> tuple[LoadedBundle, dict]:"}:
        assert s in _code_lines(OURS / "bundle.py"), s
