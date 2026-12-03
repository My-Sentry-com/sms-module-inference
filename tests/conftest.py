"""
Tests import from design2_1_inference/ (design2_1, service, inference, tests) and run from DATA_DIR
— the Path(".") convention the runtime uses for reference data. Works from any directory.

DATA_DIR is design2_1/_paths.py's setting (env DESIGN2_1_DATA_DIR, default the repository root),
so the tests follow the folder wherever its data is pointed (D2_1i-01).

Bundles: BUNDLE is the real calibrated bundle in DATA_DIR. Tests that need a bundle WITHOUT
calibrators (the v2 shape) use the `uncalibrated_bundle` fixture: a copy of BUNDLE with its
calibrators removed, written to a temporary folder.

Markers:
    slow   starts a real service subprocess or reads the whole corpus (deselect with -m "not slow")
    live   calls the real extractor; skipped unless DESIGN2_1_LIVE=1 (D2_1i-18)
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent       # the repository root
for _p in (CODE_DIR, Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from design2_1 import _paths  # noqa: E402  (sets sys.path for the shared as-built modules)

DEPLOYMENT_DIR = _paths.DEPLOYMENT_DIR                    # DATA_DIR
os.chdir(DEPLOYMENT_DIR)
CORPUS = DEPLOYMENT_DIR / "hybrid_sms_dataset.csv"        # test inputs only — never an inference dataset
BUNDLE_STAMP = "hybrid_claude-opus-4-6_02DEC2026"
BUNDLE = DEPLOYMENT_DIR / f"output_5_direct_inference_bundle_{BUNDLE_STAMP}.pkl"   # calibrated (claude-opus-4-6)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: starts a real service or reads the whole corpus (-m 'not slow')")
    config.addinivalue_line("markers", "live: calls the real extractor; runs only with DESIGN2_1_LIVE=1")


def pytest_collection_modifyitems(config, items):
    if os.environ.get("DESIGN2_1_LIVE") == "1":
        return
    skip = pytest.mark.skip(reason="live extractor test: set DESIGN2_1_LIVE=1 to run (spends API credit)")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def corpus_rows():
    if not CORPUS.exists():
        pytest.skip(f"{CORPUS} not found")
    with open(CORPUS, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="session")
def classifier():
    """A null-extraction classifier, no lock: real reference data and the calibrated bundle, no API spend."""
    from design2_1.classifier import Classifier
    from design2_1.config import RuntimeConfig
    return Classifier.load(RuntimeConfig(gate_scope="non_whitelisted", llm_method=None, null_extraction=True))


@pytest.fixture(scope="session")
def uncalibrated_bundle(tmp_path_factory):
    """BUNDLE's real GO/OW/DT with the calibrators removed: the v2 shape, for the no-calibrators paths."""
    from helpers import write_bundle
    return write_bundle(tmp_path_factory.mktemp("uncalibrated"), None, BUNDLE, calibrated=False)
