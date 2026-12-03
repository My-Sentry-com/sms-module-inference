"""
D2_1i-05: at load, calibrators fitted with another extractor (or with none recorded) are refused when
require_extractor_match is on; require_calibrators refuses a bundle without calibrators.
Uses the real calibrated bundle (conftest.BUNDLE), and synthetic variants of it (helpers.write_bundle).
"""

from __future__ import annotations

import pytest

from design2_1.bundle import UnsupportedBundle, load_bundle

from conftest import BUNDLE
from helpers import write_bundle


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    root = tmp_path_factory.mktemp("bundles")
    return {"opus": write_bundle(root, "hybrid_claude-opus-4-6_03DEC2026", BUNDLE),
            "other": write_bundle(root, "hybrid_other-model_03DEC2026", BUNDLE, extractor_model="other-model"),
            "unrecorded": write_bundle(root, "hybrid_unrecorded_03DEC2026", BUNDLE, extractor_model=None)}


def test_matching_extractor_loads(bundles):
    b, timings = load_bundle(bundles["opus"], require_calibrators=True, expected_extractor_model="claude-opus-4-6")
    assert b.calibrators["extractor"]["model_name"] == "claude-opus-4-6" and b.calibration_version
    assert "calibrators" in timings


@pytest.mark.parametrize("which", ["other", "unrecorded"])
def test_mismatched_or_unrecorded_extractor_is_refused(bundles, which):
    with pytest.raises(UnsupportedBundle, match="D2_1i-05"):
        load_bundle(bundles[which], require_calibrators=True, expected_extractor_model="claude-opus-4-6")


def test_check_off_loads_any_extractor(bundles):
    b, _ = load_bundle(bundles["other"], require_calibrators=True, expected_extractor_model=None)
    assert b.calibrators["extractor"]["model_name"] == "other-model"


def test_real_calibrated_bundle_passes_both_checks():
    """The bundle in DATA_DIR: calibrated, fitted with claude-opus-4-6, accepted with both requirements on."""
    b, _ = load_bundle(BUNDLE, require_calibrators=True, expected_extractor_model="claude-opus-4-6")
    assert b.calibrators["extractor"] == {"llm_method": "CLAUDE", "model_name": "claude-opus-4-6"}
    assert b.calibration_version
    with pytest.raises(UnsupportedBundle, match="D2_1i-05"):
        load_bundle(BUNDLE, require_calibrators=True, expected_extractor_model="other-model")


def test_bundle_without_calibrators(uncalibrated_bundle):
    with pytest.raises(UnsupportedBundle, match="require_calibrators"):
        load_bundle(uncalibrated_bundle, require_calibrators=True, expected_extractor_model="claude-opus-4-6")
    b, _ = load_bundle(uncalibrated_bundle, require_calibrators=False, expected_extractor_model="claude-opus-4-6")
    assert b.calibrators is None                    # nothing to match: loads (the no-calibrators path)
