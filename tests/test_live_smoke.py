"""
LIVE smoke test (D2_1i-18): the whole pipeline with REAL Claude extraction on 5 real messages.

Runs only with DESIGN2_1_LIVE=1 (spends API credit: 5 messages, at most 15 calls). The key comes
from ANTHROPIC_API_KEY or the repository root's .env, never printed.

Uses the calibrated bundle in DATA_DIR (conftest.BUNDLE) with both requirements on (D2_1i-05),
so the calibrated fields are filled.
The 5 messages are corpus rows: a smoke test of the plumbing with live extraction, not an
evaluation (the corpus is training data, which an inference dataset never is — D2_1i-14).
"""

from __future__ import annotations

import csv

import pytest

from inference.pipeline import run_batch_pipeline
from inference.settings import PipelineSettings

from conftest import BUNDLE

pytestmark = [pytest.mark.live, pytest.mark.slow]


def test_live_five_messages(tmp_path, corpus_rows):
    fraud = [r for r in corpus_rows if r["label"] == "SPAM"][:2]
    ham = [r for r in corpus_rows if r["label"] == "HAM"][:2]
    url = [r for r in corpus_rows if "http" in r["message"] and r not in fraud][:1]
    rows = fraud + ham + url
    data = tmp_path / "live_sample.csv"
    with open(data, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = PipelineSettings(dataset_path=data, bundle_path=BUNDLE, require_calibrators=True,
                         require_extractor_match=True, confirm_spend=True, concurrency=2,
                         output_root=tmp_path / "outputs")
    metrics, run, paths = run_batch_pipeline(s)
    print(open(paths["metrics_md"], encoding="utf-8").read()[:3000])
    cov = metrics["coverage"]
    assert cov["rows"] == 5
    assert sum(cov["answered_by_status"].values()) == 5
    assert metrics["errors"]["extraction_errors"] == {}, "live extraction failed for some message"
    assert cov["evaluated"] == 5
    assert metrics["performance"]["per_stage_ms"]["extraction"]["mean"] > 100     # a real vendor round-trip
    assert metrics["provenance"]["service"]["extractor"]["model"] == "claude-opus-4-6"
    # D2_1i-07: every live answer has the 23-key response, in order
    from inference.client import read_results
    from service.contract import RESPONSE_KEYS
    bodies = [r["response"] for r in read_results(run.results_path) if r.get("status") == 200]
    assert len(bodies) == 5 and all(tuple(b) == RESPONSE_KEYS for b in bodies)
