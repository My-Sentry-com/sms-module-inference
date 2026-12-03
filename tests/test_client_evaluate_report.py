"""
Client resume (D2_1i-09), every metric (D2_1i-14, D2_1i-15) on hand-computed synthetic inputs, and the
report (D2_1i-16). No service, no data files.
"""

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from inference import evaluate as ev
from inference.client import ResultWriter, latest_by_event, pending_payloads, read_results, run_batch
from inference.dataset import Dataset
from inference.report import render_markdown, write_metrics_json, write_predictions_csv


# ── client ───────────────────────────────────────────────────────────────────

class _Handler(BaseHTTPRequestHandler):
    """A stand-in service: event ids starting with 'x' get 503, the rest a 200 with a tiny body."""
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        status = 503 if str(body["event_id"]).startswith("x") else 200
        out = ({"error": "extraction_unavailable", "detail": {"event_id": body["event_id"]}} if status == 503
               else {"event_id": body["event_id"], "verdict": "benign", "server_internal_ms": 1.0})
        data = json.dumps(out).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def fake_service():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_run_batch_writes_every_answer_and_resume_selects_the_rest(fake_service, tmp_path):
    payloads = [{"event_id": e, "message": "m"} for e in ("a", "b", "x1", "c", "x2")]
    w = ResultWriter(tmp_path / "results.jsonl")
    summary = run_batch(fake_service, "k", payloads, concurrency=3, writer=w, progress_every=0)
    w.close()
    assert summary["answered"] == 5 and summary["by_status"] == {"200": 3, "503": 2}
    results = read_results(tmp_path / "results.jsonl")
    assert len(results) == 5 and all(r["client_ms"] > 0 for r in results)
    latest = latest_by_event(results)
    assert [p["event_id"] for p in pending_payloads(payloads + [{"event_id": "never"}], latest)] == ["x1", "x2", "never"]
    # a retry that succeeds supersedes the 503
    latest2 = latest_by_event(results + [{"event_id": "x1", "status": 200}])
    assert [p["event_id"] for p in pending_payloads(payloads, latest2)] == ["x2"]


def test_transport_error_is_a_result_not_an_exception(tmp_path):
    from inference.client import classify_one
    r = classify_one("http://127.0.0.1:9", "k", {"event_id": "e"}, timeout_s=2)
    assert r["status"] is None and r["error"]


# ── evaluate: hand-computed ──────────────────────────────────────────────────

def test_classification_metrics_by_hand():
    pairs = [(1, 1)] * 8 + [(0, 1)] * 2 + [(0, 0)] * 85 + [(1, 0)] * 5        # TP 8, FP 2, TN 85, FN 5
    m = ev.classification_metrics(pairs)
    assert m["confusion_matrix"] == {"tp": 8, "fp": 2, "tn": 85, "fn": 5, "n": 100}
    assert m["accuracy"] == 0.93 and m["precision"] == 0.8 and m["recall"] == round(8 / 13, 6)
    assert m["specificity"] == round(85 / 87, 6) and m["npv"] == round(85 / 90, 6)
    assert m["f1"] == round(2 * 0.8 * (8 / 13) / (0.8 + 8 / 13), 6)
    assert m["mcc"] == round((8 * 85 - 2 * 5) / math.sqrt(10 * 13 * 87 * 90), 6)
    assert m["support"] == {"fraud": 13, "benign": 87} and m["undefined"] == {}


def test_undefined_metrics_are_null_with_a_reason():
    m = ev.classification_metrics([(0, 0), (0, 0)])
    assert m["precision"] is None and "precision" in m["undefined"] and m["accuracy"] == 1.0
    assert ev.classification_metrics([])["accuracy"] is None
    r = ev.ranking_metrics([1, 1], [0.2, 0.9])
    assert r["roc_auc"] is None and r["undefined"]


def test_ranking_and_calibration_by_hand():
    r = ev.ranking_metrics([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    assert r["roc_auc"] == 0.75
    c = ev.calibration_metrics([0, 1, 1, 0], [0.1, 0.9, 0.6, 0.3], n_bins=2)
    assert c["brier"] == round((0.01 + 0.01 + 0.16 + 0.09) / 4, 6)
    assert [b["count"] for b in c["bins"]] == [2, 2]
    assert c["bins"][1]["observed_fraud_fraction"] == 1.0
    assert c["ece"] == round(0.5 * abs(0.2 - 0.0) + 0.5 * abs(0.75 - 1.0), 6)
    assert ev.calibration_metrics([1], [None])["brier"] is None


def _resp(eid, verdict, path="ensemble_vote", cov="full", score=0.6, cal=0.7, override=None):
    fired = path == "deterministic_override"
    return {"event_id": eid, "verdict": verdict, "decision_path": path, "coverage": cov,
            "score": None if fired else score, "shadow_score": score if fired else None,
            "calibrated_score": None if fired else cal, "calibrated_shadow_score": cal if fired else None,
            "risk_band": "medium", "override_fired": override, "reason_codes": ["NO_URL"],
            "server_internal_ms": 2.0}


def _record(eid, majority, go, ow, dt, error=None, cal=None):
    return {"event_id": eid, "decision_path": "ensemble_vote", "primary_reason": "NO_URL",
            "extraction": {"error": error, "attempts": 1, "sleep_s": 0.0, "tokens": {"input_tokens": 10}},
            "voters": {"majority": majority, "go": {"vote": go}, "ow": {"vote": ow}, "dt": {"vote": dt}},
            "calibrated_scores": cal, "score_vote_agree": True, "calibrated_vote_agree": cal is not None or None,
            "calibrated_risk_band": "high" if cal else None,
            "timing_ns": {"extraction": 4_000_000_000, "scoring": 500_000, "total": 4_001_000_000}}


@pytest.fixture
def scenario():
    labels = {"1": "SPAM", "2": "HAM", "3": "SPAM", "4": "HAM", "5": "SPAM", "6": "HAM", "7": "", "8": "SPAM", "9": "HAM"}
    mapped = {"SPAM": 1, "HAM": 0}
    ds = Dataset(path="d.csv", sha256="0" * 64, columns=[], id_source="row_number", has_labels=True,
                 n_rows_in_file=9, payloads=[{"event_id": k} for k in labels],
                 labels={k: {"raw": v, "mapped": mapped.get(v)} for k, v in labels.items()})
    ok = lambda eid, body: {"event_id": eid, "status": 200, "response": body, "client_ms": 5.0}
    latest = {
        "1": ok("1", _resp("1", "fraud")),                                                  # TP
        "2": ok("2", _resp("2", "fraud")),                                                  # FP
        "3": ok("3", _resp("3", "fraud", "deterministic_override", "degraded", override="URL_BLACKLISTED")),  # TP
        "4": ok("4", _resp("4", "benign")),                                                 # TN
        "5": ok("5", _resp("5", "benign")),                                                 # FN
        "6": {"event_id": "6", "status": 503, "response": {"error": "extraction_unavailable"}, "client_ms": 9.0},
        "7": ok("7", _resp("7", "benign")),                                                 # unlabelled
        "8": {"event_id": "8", "status": None, "response": None, "error": "ConnectionError", "client_ms": 1.0},
        # "9" never sent
    }
    cal = {"go": 0.8, "ow": 0.7, "dt": 0.6, "combined": 0.7}
    records = {"1": _record("1", "fraud", "fraud", "fraud", "benign", cal=cal),
               "2": _record("2", "benign", "fraud", "benign", "benign", cal=cal),
               "3": _record("3", "fraud", "fraud", "fraud", "fraud", error="timeout"),       # failed extraction
               "4": _record("4", "benign", "benign", "benign", "benign", cal=cal),
               "5": _record("5", "benign", "benign", "benign", "fraud", cal=cal),
               "6": _record("6", "benign", "benign", "benign", "benign", error="timeout")}
    starts = [{"start_n": 1, "batch": {"answered": 8, "wall_s": 4.0},
               "ready_event": {"startup_to_ready_s": 12.5, "memory": {"rss_bytes": 2_500_000_000},
                               "load_timings_ns": {"reference_data": {"whitelist": {"read": 1_000_000}},
                                                   "bundle": {"unpickle": 2_000_000}, "total": 9_000_000_000}},
               "dump": {"source": "blacklist_v1.1_r0", "mutation_count": 2,
                        "mutations": [{"domain": "a.com"}, {"domain": "a.com"}], "memory_at_shutdown": {"rss_bytes": 1}},
               "prometheus": {"invocations": 8.0}}]
    return ds, latest, records, starts


def test_evaluate_scenario(scenario):
    ds, latest, records, starts = scenario
    m, preds = ev.evaluate(dataset=ds, latest=latest, records=records, starts=starts, provenance={"run": {"run_id": "t"}})
    cov = m["coverage"]
    assert cov["evaluated"] == 5 and cov["rows"] == 9
    assert cov["excluded_by_reason"]["no_verdict_extraction_unavailable"] == 1
    assert cov["excluded_by_reason"]["unlabelled"] == 1 and cov["excluded_by_reason"]["transport_error"] == 1
    assert cov["excluded_by_reason"]["not_sent"] == 1
    fv = m["classification"]["final_verdict"]
    assert fv["confusion_matrix"] == {"tp": 2, "fp": 1, "tn": 1, "fn": 1, "n": 5}
    assert set(m["classification"]["by_decision_path"]) == {"ensemble_vote", "deterministic_override"}
    assert m["classification"]["by_coverage"]["degraded"]["confusion_matrix"]["tp"] == 1
    # vote-only excludes 3 and 6 (failed extraction): rows 1 TP, 2 TN, 4 TN, 5 FN
    assert m["classification"]["vote_only"]["confusion_matrix"] == {"tp": 1, "fp": 0, "tn": 2, "fn": 1, "n": 4}
    assert m["classification"]["per_voter"]["dt"]["confusion_matrix"] == {"tp": 1, "fp": 0, "tn": 2, "fn": 1, "n": 4}
    assert m["calibration"]["present"] and m["calibration"]["calibrated_combined_score"]["n"] == 5
    assert m["errors"]["false_positive_ids"] == ["2"] and m["errors"]["false_negative_ids"] == ["5"]
    assert m["errors"]["extraction_errors"] == {"timeout": 2}
    perf = m["performance"]
    assert perf["throughput"]["per_s"] == 2.0 and perf["per_stage_ms"]["extraction"]["mean"] == 4000.0
    assert perf["service_starts"][0]["load"]["total_ms"] == 9000.0
    assert perf["extraction"]["tokens"] == {"input_tokens": 60}
    assert m["blacklist"]["total_mutations"] == 2 and m["blacklist"]["per_start"][0]["domains_affected"] == 1
    outcomes = {p["event_id"]: p["outcome"] for p in preds}
    assert outcomes == {"1": "TP", "2": "FP", "3": "TP", "4": "TN", "5": "FN",
                        "6": "excluded:no_verdict_extraction_unavailable", "7": "excluded:unlabelled",
                        "8": "excluded:transport_error", "9": "excluded:not_sent"}


def test_report_renders_every_section(scenario, tmp_path):
    ds, latest, records, starts = scenario
    m, preds = ev.evaluate(dataset=ds, latest=latest, records=records, starts=starts,
                           provenance={"run": {"run_id": "t"}, "dataset": {"path": "d.csv"}})
    md = render_markdown(m)
    for heading in ("## Summary", "## Coverage", "## Final verdict", "### By decision path", "### By coverage",
                    "### Vote-only view and each voter", "## Ranking", "## Calibration", "## Agreement",
                    "## Reasons", "## Errors", "## Performance", "### Service start 1", "## Blacklist",
                    "## Provenance"):
        assert heading in md, heading
    write_metrics_json(m, tmp_path / "metrics.json")
    assert json.loads((tmp_path / "metrics.json").read_text())["coverage"]["evaluated"] == 5
    write_predictions_csv(preds, tmp_path / "p.csv")
    assert (tmp_path / "p.csv").read_text().count("\n") == 10


def test_no_label_dataset(scenario):
    ds, latest, records, starts = scenario
    ds.has_labels = False
    m, _ = ev.evaluate(dataset=ds, latest=latest, records=records, starts=starts, provenance={})
    assert m["coverage"]["evaluated"] == 0 and m["coverage"]["excluded_by_reason"]["dataset_has_no_labels"] == 6
    assert "no label column" in render_markdown({**m, "provenance": {}})
