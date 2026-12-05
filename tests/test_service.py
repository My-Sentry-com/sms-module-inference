"""
The HTTP boundary (D2-02, D2-03, D2-12, D2-15, D2-17), through FastAPI's test client — Design 2's
checks, run under Design 2's `degraded` policy so they test exactly what they tested there. The
new `fail_closed_vote` policy (D2_1i-06) and the calibrated fields (D2_1i-07) are tested in
test_policy_and_calibrated_response.py.
"""

from __future__ import annotations

import json
import warnings

import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from fastapi.testclient import TestClient

from design2_1 import combination
from service import contract, metrics
from service import placeholders as ph
from service.app import create_app
from service.settings import ServiceSettings

KEY_ENV = "DESIGN2_1_TEST_API_KEY"
H = {"x-api-key": "secret"}
MSG = {"event_id": "e1", "sender": "+15555550100", "receiverISOCountryCode": "US",
       "message": "Your parcel is held. Pay the fee at http://parcel-fee-check-zz.com/pay now"}


def _settings(tmp_path, **kw) -> ServiceSettings:
    kw.setdefault("extraction_failure_policy", "degraded")       # Design 2's checks, Design 2's policy
    return ServiceSettings(llm_method=None, null_extraction=True,
                           api_key_env=KEY_ENV, log_dir=str(tmp_path / "logs"), **kw)


@pytest.fixture
def client(classifier, tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_ENV, "secret")
    classifier.refdata.blacklist.reset()
    with TestClient(create_app(_settings(tmp_path), classifier=classifier)) as c:
        yield c
    classifier.refdata.blacklist.reset()


def test_health_and_readiness(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    r = client.get("/readyz").json()
    assert r["ready"] and "gate_scope" not in r                              # D2_1i-24: retired
    assert r["combination_rules_version"] == combination.RULE_TABLE_VERSION  # replaces it


def test_not_ready_before_load(classifier, tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_ENV, "secret")
    c = TestClient(create_app(_settings(tmp_path)))       # lifespan never runs: nothing loads
    assert c.get("/healthz").status_code == 200
    assert c.get("/readyz").status_code == 503
    assert c.post("/classify", json=MSG, headers=H).json() == {"error": "not_ready"}


def test_refuses_to_start_without_a_key(tmp_path, monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    with pytest.raises(RuntimeError):
        create_app(_settings(tmp_path))


def test_auth(client):
    assert client.post("/classify", json=MSG).status_code == 401
    assert client.post("/classify", json=MSG, headers={"x-api-key": "wrong"}).status_code == 401


def test_normal_message_has_the_contract_shape(client):
    r = client.post("/classify", json=MSG, headers=H)
    assert r.status_code == 200
    body = r.json()
    assert tuple(body) == contract.RESPONSE_KEYS
    assert body["event_id"] == "e1" and body["coverage"] == "degraded"       # null extraction
    assert "OVR" not in json.dumps(body)


@pytest.mark.parametrize("payload,code", [
    ({"sender": "x", "message": "hello"}, "INPUT_MISSING"),                  # no event_id: service rule
    ({"event_id": "e"}, "INPUT_MISSING"),                                    # no message: design 1's guard
    ({"event_id": "e", "message": "   "}, "NO_TEXT"),
    ({"event_id": "e", "message": "a" * (ph.MAX_MESSAGE_CHARS + 1)}, ph.CODE_OVER_CAP),
])
def test_non_results_are_200s(client, payload, code):
    r = client.post("/classify", json=payload, headers=H)
    assert r.status_code == 200
    body = r.json()
    assert tuple(body) == contract.RESPONSE_KEYS
    assert body["decision_path"] == "not_checked" and body["coverage"] == "not_checked"
    assert body["reason_codes"] == ["NOT_CHECKED", code] and body["verdict"] is None


def test_missing_sender_is_still_classified(client):
    r = client.post("/classify", json={"event_id": "e", "message": "Hi, are you free later?"}, headers=H)
    assert r.json()["decision_path"] != "not_checked"
    assert "SENDER_DENYLIST_NOT_EVALUABLE" in r.json()["reason_codes"]


@pytest.mark.parametrize("raw", [b"not json", b"[1, 2]", b'{"event_id": true, "message": "x"}',
                                 b'{"event_id": "e", "message": 5}', b'{"event_id": "e", "sender": ["x"]}'])
def test_malformed_requests_are_422(client, raw):
    r = client.post("/classify", content=raw, headers={**H, "content-type": "application/json"})
    assert r.status_code == 422


def test_raw_body_limit_is_413(client):
    big = {"event_id": "e", "message": "a" * (ph.MAX_BODY_BYTES + 10)}
    assert client.post("/classify", json=big, headers=H).status_code == 413


def test_fail_closed_is_503_on_a_failed_extraction(classifier, tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_ENV, "secret")
    app = create_app(_settings(tmp_path, extraction_failure_policy="fail_closed"), classifier=classifier)
    with TestClient(app) as c:
        r = c.post("/classify", json=MSG, headers=H)
    classifier.refdata.blacklist.reset()
    assert r.status_code == 503 and r.json()["error"] == "extraction_unavailable"


def _heartbeat() -> float:
    return metrics.HEARTBEAT._value.get()


def test_heartbeat_counts_every_invocation(client):
    before = _heartbeat()
    client.post("/classify", json=MSG, headers=H)
    client.post("/classify", json=MSG)                                       # 401 still counts
    client.post("/classify", content=b"x", headers=H)                        # 422 still counts
    assert _heartbeat() - before == 3
    assert "sms_classify_invocations_total" in client.get("/metrics").text


def test_log_line_is_content_free_by_default(client, tmp_path):
    client.post("/classify", json=MSG, headers=H)
    text = "".join(p.read_text() for p in (tmp_path / "logs").glob("*.jsonl"))
    assert "parcel-fee-check-zz" not in text and "Your parcel" not in text and "+15555550100" not in text
    assert '"record"' not in text


def test_full_trace_log_is_refused_off_loopback(tmp_path):
    with pytest.raises(ValueError):
        _settings(tmp_path, host="0.0.0.0", full_trace_log=True)
    assert _settings(tmp_path, host="127.0.0.1", full_trace_log=True).full_trace_log


def test_settings_validation(tmp_path):
    with pytest.raises(ValueError):
        _settings(tmp_path, extraction_failure_policy="fail_open")
    with pytest.raises(ValueError, match="D2_1i-24"):           # gate_scope is retired, and says so
        ServiceSettings.from_json('{"gate_scope": "non_whitelisted", "llm_method": null, "null_extraction": true}')
    s = _settings(tmp_path, workers=2)
    assert ServiceSettings.from_json(s.to_json()) == s
