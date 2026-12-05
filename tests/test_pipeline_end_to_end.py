"""
The whole pipeline, end to end, with a REAL service subprocess (slow: each start loads ~2.5 GB).

Null extraction (no API spend), and a SYNTHETIC calibrated bundle (helpers.write_bundle) found by the
bundle search — so bundle search, the service's load-time checks, the client, resume, evaluation and
the report all run for real. Verdicts are not meaningful in null mode; the plumbing is what is tested.

    run A  policy fail_closed_vote: every non-override row is a 503 (null extraction = failed extraction);
           resumed once -> a second service start, only the 503 rows re-sent.
    run B  policy design1_parity: every row gets a vote -> classification and calibration metrics exist.

The live test (5 built-in messages, real Claude extraction) is in test_live_smoke.py.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from inference.pipeline import run_batch_pipeline
from inference.settings import PipelineSettings

from helpers import write_bundle
from conftest import BUNDLE

pytestmark = pytest.mark.slow
N_ROWS = 12


@pytest.fixture(scope="module")
def world(tmp_path_factory, corpus_rows):
    root = tmp_path_factory.mktemp("e2e")
    bundle = write_bundle(root / "bundles", "hybrid_claude-opus-4-6_03DEC2026", BUNDLE)
    write_bundle(root / "bundles", "hybrid_other-model_03DEC2026", BUNDLE, extractor_model="other-model",
                 write_pickle=False)
    # test input only: corpus rows (overrides + votes), one empty message, one unknown label
    rows = corpus_rows[:N_ROWS - 2] + [dict(corpus_rows[0], dataset_row_id="empty", message=""),
                                        dict(corpus_rows[1], dataset_row_id="odd", label="maybe")]
    data = root / "sample.csv"
    with open(data, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return {"root": root, "bundle": bundle, "data": data}


def _settings(world, **kw) -> PipelineSettings:
    return PipelineSettings(dataset_path=world["data"], bundle_search_root=world["root"] / "bundles",
                            output_root=world["root"] / "outputs", null_extraction=True,
                            require_extractor_match=False,      # null mode has no extractor model to match
                            bundle_dataset_prefix="hybrid", bundle_run_stamp="hybrid_claude-opus-4-6_03DEC2026",
                            concurrency=3, progress_every=0, **kw)


def test_run_a_fail_closed_vote_and_resume(world):
    metrics, run, paths = run_batch_pipeline(_settings(world), log=lambda *_: None)
    for name in ("metrics.json", "metrics.md", "predictions.csv", "run_config.json", "results.jsonl"):
        assert (run.path / name).exists(), name
    cov = metrics["coverage"]
    n503 = cov["excluded_by_reason"]["no_verdict_extraction_unavailable"]
    assert cov["rows"] == N_ROWS and n503 >= 1
    assert cov["excluded_by_reason"]["not_checked"] == 1                       # the empty message
    assert metrics["provenance"]["bundle"]["source"] == "search"
    assert metrics["provenance"]["service"]["calibration_version"]
    assert metrics["provenance"]["service"]["extraction_failure_policy"] == "fail_closed_vote"
    rejected = [c for c in metrics["provenance"]["bundle"]["candidates"] if not c["accepted"]]
    assert rejected and "is not" in rejected[0]["reason"]
    assert metrics["performance"]["service_starts"][0]["load"]["total_ms"] > 0
    assert "extraction" in metrics["performance"]["per_stage_ms"]
    summary = json.loads((run.start_dir(1) / "start_summary.json").read_text())
    assert summary["exit_code"] is not None                                     # the service was stopped
    config = (run.path / "run_config.json").read_text()
    assert "DESIGN2_1_SERVICE_API_KEY" in config and "values" in config        # names, never values

    # resume: only the 503 rows are sent again, by a second service start
    before = len((run.path / "results.jsonl").read_text().splitlines())
    metrics2, run2, _ = run_batch_pipeline(_settings(world), resume_dir=run.path, log=lambda *_: None)
    after = len((run.path / "results.jsonl").read_text().splitlines())
    assert run2.path == run.path and after - before == n503
    assert run.start_dir(2).exists() and metrics2["provenance"]["run"]["resumed"]


def test_run_b_every_row_voted_metrics_and_calibration(world):
    metrics, run, _ = run_batch_pipeline(_settings(world, extraction_failure_policy="design1_parity"),
                                         log=lambda *_: None)
    cov = metrics["coverage"]
    assert cov["evaluated"] == N_ROWS - 2                                      # minus empty + unknown label
    assert cov["unknown_label_values"] == {"maybe": 1}
    assert metrics["classification"]["final_verdict"]["confusion_matrix"]["n"] == N_ROWS - 2
    assert metrics["calibration"]["present"]
    assert metrics["calibration"]["calibrated_combined_score"]["n"] >= 1
    assert set(metrics["calibration"]["per_voter"]) == {"go", "ow", "dt"}
    preds = list(csv.DictReader(open(run.path / "predictions.csv", encoding="utf-8")))
    assert len(preds) == N_ROWS and {p["outcome"] for p in preds} >= {"excluded:not_checked", "excluded:unlabelled"}
    md = (run.path / "metrics.md").read_text()
    assert "## Calibration" in md and "Reliability" in md


def test_single_message_from_a_json_file(world, corpus_rows):
    """D2_1i-22: one message read from a .json file, through a real service; 25-key response (D2_1i-07, D2_1i-23)."""
    from inference.single import classify_single
    from service.contract import RESPONSE_KEYS

    src = world["root"] / "one_message.json"
    src.write_text(json.dumps(dict(corpus_rows[2], dataset_row_id="from-file")), encoding="utf-8")
    out = classify_single(_settings(world, extraction_failure_policy="design1_parity"), message_file=src,
                          log=lambda *_: None)
    body = out["response"]["response"]
    assert out["response"]["status"] == 200 and tuple(body) == RESPONSE_KEYS and body["event_id"] == "from-file"
    assert out["record"]["event_id"] == "from-file" and out["outcome"] in ("TP", "FP", "TN", "FN")
    folder = Path(out["folder"])
    assert json.loads((folder / "source.json").read_text())["file_type"] == ".json"
    assert (folder / "response.json").exists() and (folder / "record.json").exists()
