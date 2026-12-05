"""
D2_1i-06 (fail_closed_vote), D2_1i-07 (the 25-key response with calibrated fields, the design 2_1
benchmark's order) and D2_1i-08
(the full record is logged, including for a 503) — at the contract and through the HTTP app.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import warnings

import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from fastapi.testclient import TestClient

from design2_1 import calibration
from design2_1 import placeholders as d1ph
from design2_1.classifier import Classifier
from service import contract
from service import placeholders as ph
from service.app import create_app
from service.settings import DEFAULT_POLICY, ServiceSettings

from helpers import calibrators
from test_contract import make_record

KEY_ENV = "DESIGN2_1_TEST_API_KEY"
H = {"x-api-key": "secret"}
CAL = {"calibrated_combined_score": 0.81, "calibrated_score": 0.81, "calibrated_shadow_score": None,
       "calibration_label": "calibrated probability of fraud (platt, fitted on idx_val)",
       "calibrated_vote_agree": True, "calibrated_risk_band": "high",
       "calibration_version": "abcdef0123456789"}


def _rec(**kw):
    r = make_record(**kw)
    if r["override_fired"]:
        r.update({**CAL, "calibrated_score": None, "calibrated_shadow_score": 0.81})
    else:
        r.update(CAL)
    return r


# ── contract ─────────────────────────────────────────────────────────────────

def test_default_policy_is_fail_closed_vote():
    assert DEFAULT_POLICY == "fail_closed_vote"
    assert ServiceSettings(llm_method="CLAUDE").extraction_failure_policy == DEFAULT_POLICY


def test_response_has_23_keys_and_carries_calibrated_values():
    out = contract.translate(_rec(), "fail_closed_vote")
    # 23 keys in the benchmark's order, then the two combination-rule keys (D2_1i-23)
    assert len(contract.RESPONSE_KEYS) == 25 and tuple(out) == contract.RESPONSE_KEYS
    assert contract.RESPONSE_KEYS[-2:] == ("fired_rule", "user_message")
    assert out["calibrated_score"] == 0.81 and out["calibrated_shadow_score"] is None
    assert out["calibrated_vote_agree"] is True and out["calibrated_risk_band"] == "high"
    assert out["calibration_label"] == CAL["calibration_label"]
    assert out["calibration_version"] == CAL["calibration_version"]
    assert set(contract.CALIBRATED_KEYS) <= set(contract.RESPONSE_KEYS)


def test_response_keys_match_the_design2_1_benchmark_service():
    """Change B: one design 2_1 contract. Compared by reading the benchmark's source, not importing it
    (this folder stays independent); skipped when that folder is not next to this one."""
    import ast
    from inference.settings import CODE_DIR
    other = CODE_DIR.parent / "design2_1_depArchitecture" / "service" / "contract.py"
    if not other.exists():
        pytest.skip("design2_1_depArchitecture is not present")
    for node in ast.parse(other.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in ("RESPONSE_KEYS", "VOTE_FIELDS"):
            name = node.targets[0].id
            # The benchmark's 23 keys are this response's first 23; the combination-rule keys
            # are appended after them (D2_1i-23).
            ours = contract.BENCHMARK_RESPONSE_KEYS if name == "RESPONSE_KEYS" else getattr(contract, name)
            assert tuple(ast.literal_eval(node.value)) == ours, name


def test_not_checked_response_carries_only_the_calibration_version():
    out = contract.not_checked_response(event_id="e", reason="OVER_CAP", sentence="s", model_version="m",
                                        blocklist_version="b", started_ns=0, calibration_version="v")
    assert tuple(out) == contract.RESPONSE_KEYS and out["calibration_version"] == "v"
    assert all(out[k] is None for k in contract.CALIBRATED_KEYS if k != "calibration_version")


def test_calibrated_mirrors_score_on_an_override():
    out = contract.translate(_rec(fired=True, arms={"OVR3_body_contact_denylist": True}), "fail_closed_vote")
    assert out["score"] is None and out["shadow_score"] == 0.42
    assert out["calibrated_score"] is None and out["calibrated_shadow_score"] == 0.81


def test_fail_closed_vote_refuses_a_failed_extraction_without_an_override():
    rec = _rec(extraction_error="boom")
    assert contract.refuses(rec, "fail_closed_vote")
    with pytest.raises(ValueError):
        contract.translate(rec, "fail_closed_vote")


def test_fail_closed_vote_answers_an_override_without_the_vote():
    rec = _rec(fired=True, arms={"OVR2_entity_domain_mismatch": True}, extraction_error="boom",
               codes=("ENTITY_DOMAIN_MISMATCH", "SOLICITATION_LANGUAGE", d1ph.CODE_EXTRACTION_NOT_EVALUABLE))
    assert not contract.refuses(rec, "fail_closed_vote")
    out = contract.translate(rec, "fail_closed_vote")
    assert out["verdict"] == "fraud" and out["coverage"] == "degraded"
    assert out["override_fired"] == "ENTITY_DOMAIN_MISMATCH"
    for field in contract.VOTE_FIELDS:                      # every vote-based field withheld
        assert out[field] is None, field
    assert "SOLICITATION_LANGUAGE" not in out["reason_codes"]
    assert out["reason_text"].endswith(ph.TAIL_VOTE_NOT_REPORTED)
    assert out["calibration_version"] == CAL["calibration_version"]     # describes the bundle: kept


def test_fail_closed_vote_passes_a_successful_extraction_through():
    rec = _rec()
    assert not contract.refuses(rec, "fail_closed_vote")
    assert contract.translate(rec, "fail_closed_vote")["score"] == 0.42


def test_other_policies_unchanged():
    assert contract.refuses(_rec(extraction_error="x"), "fail_closed")
    assert contract.refuses(_rec(fired=True, arms={"OVR3_body_contact_denylist": True}, extraction_error="x"),
                            "fail_closed")
    assert not contract.refuses(_rec(extraction_error="x"), "degraded")
    assert not contract.refuses(_rec(extraction_error="x"), "design1_parity")


# ── through the app ──────────────────────────────────────────────────────────

def _settings(tmp_path, **kw) -> ServiceSettings:
    return ServiceSettings(llm_method=None, null_extraction=True,
                           api_key_env=KEY_ENV, log_dir=str(tmp_path / "logs"), full_trace_log=True, **kw)


@pytest.fixture(scope="module")
def calibrated_classifier(classifier):
    cal = calibrators()
    b = dataclasses.replace(classifier.bundle, calibrators=cal, calibration_version=calibration.version(cal))
    return Classifier(classifier.config, classifier.refdata, b, classifier.extractor, classifier.load_timings_ns)


@pytest.fixture(scope="module")
def override_row(classifier, corpus_rows):
    """A corpus row whose verdict an override decides (found by classifying, null extraction)."""
    for i, r in enumerate(corpus_rows[:600]):
        rec = classifier.classify(r["sender"], r["message"], r["receiverISOCountryCode"], event_id=i)
        if rec["override_fired"]:
            classifier.refdata.blacklist.reset()
            return r
    classifier.refdata.blacklist.reset()
    pytest.skip("no override row in the first 600 corpus rows")


def _post(clf, tmp_path, monkeypatch, payload):
    monkeypatch.setenv(KEY_ENV, "secret")
    with TestClient(create_app(_settings(tmp_path), classifier=clf)) as c:
        r = c.post("/classify", json=payload, headers=H)
        ready = c.get("/readyz").json()
    clf.refdata.blacklist.reset()
    lines = [json.loads(x) for p in (tmp_path / "logs").glob("*.jsonl") for x in p.read_text().splitlines()]
    return r, ready, lines


def test_no_override_failed_extraction_is_503_and_its_record_is_logged(calibrated_classifier, tmp_path, monkeypatch):
    # null extraction = every extraction "fails"; an ordinary message fires no override -> 503
    r, _, lines = _post(calibrated_classifier, tmp_path, monkeypatch,
                        {"event_id": "n1", "sender": "+15555550100", "receiverISOCountryCode": "US",
                         "message": "Hi, are you free for lunch tomorrow?"})
    assert r.status_code == 503
    assert r.json() == {"error": "extraction_unavailable", "detail": {"event_id": "n1"}}
    logged = [ln for ln in lines if ln.get("status") == 503]
    assert logged and logged[0]["record"]["event_id"] == "n1"          # D2_1i-08
    assert logged[0]["record"]["extraction"]["error"] is not None


def test_override_with_failed_extraction_is_answered(calibrated_classifier, override_row, tmp_path, monkeypatch):
    r, ready, lines = _post(calibrated_classifier, tmp_path, monkeypatch,
                            {"event_id": "o1", "sender": override_row["sender"], "message": override_row["message"],
                             "receiverISOCountryCode": override_row["receiverISOCountryCode"]})
    assert r.status_code == 200
    body = r.json()
    assert tuple(body) == contract.RESPONSE_KEYS
    assert body["verdict"] == "fraud" and body["coverage"] == "degraded" and body["override_fired"]
    assert body["calibrated_shadow_score"] is None and body["shadow_score"] is None
    assert body["calibration_version"] == calibration.version(calibrators())
    assert ready["calibration_version"] == calibration.version(calibrators())
    assert ready["calibration"]["extractor"]["model_name"] == "claude-opus-4-6"
    assert any((ln.get("record") or {}).get("event_id") == "o1" for ln in lines)


def test_degraded_policy_still_reports_calibrated_values_on_a_vote(calibrated_classifier, tmp_path, monkeypatch):
    """Under design1_parity the vote is reported even on null extraction: the calibrated value comes through."""
    monkeypatch.setenv(KEY_ENV, "secret")
    s = dataclasses.replace(_settings(tmp_path), extraction_failure_policy="design1_parity")
    with TestClient(create_app(s, classifier=calibrated_classifier)) as c:
        body = c.post("/classify", headers=H, json={"event_id": "v1", "sender": "+15555550100",
                                                     "message": "Hi, are you free for lunch tomorrow?"}).json()
    calibrated_classifier.refdata.blacklist.reset()
    assert body["decision_path"] == "ensemble_vote"
    assert 0.0 <= body["calibrated_score"] <= 1.0 and body["calibrated_shadow_score"] is None
