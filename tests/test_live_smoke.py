"""
LIVE smoke test (D2_1i-18): the whole pipeline with REAL Claude extraction on 5 built-in messages.

Runs only with DESIGN2_1_LIVE=1 (spends API credit: 5 messages, at most 15 calls). The key comes
from ANTHROPIC_API_KEY or the repository root's .env, never printed.

Uses the calibrated bundle in DATA_DIR (conftest.BUNDLE) with both requirements on (D2_1i-05),
so the calibrated fields are filled.

The 5 messages are built in (helpers.LIVE_MESSAGES): made up, so the test needs no corpus file and
sends no training data (D2_1i-14). One is decided by the URL override, the others normally reach the
vote. It checks the plumbing with live extraction — key, model id, response parsing, the 25-key
response, calibrated fields — not accuracy: it never asserts a verdict. To check a new dataset before
a full run, send its first rows instead: python -m inference.batch --dataset … --max-messages 5.
"""

from __future__ import annotations

import pytest

from inference.client import read_results
from inference.pipeline import run_batch_pipeline
from inference.settings import PipelineSettings
from service.contract import RESPONSE_KEYS

from conftest import BUNDLE
from helpers import LIVE_MESSAGES, LIVE_OVERRIDE_ID, write_live_dataset

pytestmark = [pytest.mark.live, pytest.mark.slow]


def test_live_five_messages(tmp_path):
    data = write_live_dataset(tmp_path / "live_sample.csv")
    s = PipelineSettings(dataset_path=data, bundle_path=BUNDLE, require_calibrators=True,
                         require_extractor_match=True, confirm_spend=True, concurrency=2,
                         output_root=tmp_path / "outputs")
    metrics, run, paths = run_batch_pipeline(s)
    print(open(paths["metrics_md"], encoding="utf-8").read()[:3000])

    n = len(LIVE_MESSAGES)
    cov = metrics["coverage"]
    assert cov["rows"] == n
    assert sum(cov["answered_by_status"].values()) == n
    assert metrics["errors"]["extraction_errors"] == {}, "live extraction failed for some message"
    assert cov["evaluated"] == n
    assert metrics["performance"]["per_stage_ms"]["extraction"]["mean"] > 100     # a real vendor round-trip
    assert metrics["provenance"]["service"]["extractor"]["model"] == "claude-opus-4-6"

    # D2_1i-07, D2_1i-23: every live answer has the 25-key response, in order
    bodies = {r["event_id"]: r["response"] for r in read_results(run.results_path) if r.get("status") == 200}
    assert len(bodies) == n and all(tuple(b) == RESPONSE_KEYS for b in bodies.values())

    # Both decision paths were exercised. The URL gate alone decides LIVE_OVERRIDE_ID.
    assert bodies[LIVE_OVERRIDE_ID]["decision_path"] == "deterministic_override"
    voted = [b for b in bodies.values() if b["decision_path"] == "ensemble_vote"]
    assert voted, "no message reached the vote"

    # The calibrated bundle's fields are filled on every answer that reports the vote (D2_1i-05).
    for b in voted:
        assert b["calibration_version"], b["event_id"]
        assert b["calibrated_score"] is not None and 0.0 <= b["calibrated_score"] <= 1.0, b["event_id"]
        assert b["calibrated_risk_band"] in ("low", "medium", "high"), b["event_id"]
