"""Override gate (cases transcribed from cell 67), reasons, explanation, record shape."""

from __future__ import annotations

import pytest

from design2_1 import explanation, gate, reasons
from design2_1.classifier import RECORD_KEYS
from design2_1.config import RuntimeConfig


def _sid(**kw):
    base = {"senderid_r3_score": 0.0, "ovr_contact_denylist": False, "brand_domain_mismatch": False,
            "sender_brand_multiplicity": False, "denylist_hit": False,
            "is_known_placeholder_artifact": False}
    base.update(kw)
    return base


# (url_hard_override, entity_domain_mismatch, sid kwargs) -> expected cell-67 override_reason.
# OVR#1 is no longer a gate arm (D2_1i-23): url_hard_override=True must change nothing here.
CASES = [
    ((False, False, {}), []),
    ((True, False, {}), []),
    ((False, True, {}), ["entity_domain_mismatch"]),
    ((False, False, {"ovr_contact_denylist": True}), ["ovr_contact_denylist"]),
    ((False, False, {"senderid_r3_score": 1.0, "denylist_hit": True}), ["ovr_senderid_denylist_hit"]),
    ((False, False, {"senderid_r3_score": 1.0, "brand_domain_mismatch": True,
                     "sender_brand_multiplicity": True}),
     ["ovr_senderid_brand_domain_mismatch", "ovr_senderid_brand_multiplicity"]),
    ((False, False, {"senderid_r3_score": 1.0}), ["ovr_senderid_unattributed"]),
    # Placeholder suppression: an arm reads True but the score is 0.0 -> OVR#4 does not fire.
    ((False, False, {"senderid_r3_score": 0.0, "denylist_hit": True,
                     "is_known_placeholder_artifact": True}), []),
    ((True, True, {"ovr_contact_denylist": True, "senderid_r3_score": 1.0, "denylist_hit": True}),
     ["entity_domain_mismatch", "ovr_contact_denylist", "ovr_senderid_denylist_hit"]),
]


@pytest.mark.parametrize("args,expected", CASES)
def test_gate_matches_cell67(args, expected):
    ovr1, ovr2, sid_kw = args
    g = gate.evaluate({"url_hard_override": ovr1, "entity_domain_mismatch": ovr2}, _sid(**sid_kw))
    assert g.fired == bool(expected)
    assert g.override_reason == expected
    assert g.decision_path == ("deterministic_override" if expected else "ensemble_vote")
    assert "OVR1_url_hard_override" not in g.arms


def test_placeholder_suppression_is_attributed_not_decided():
    g = gate.evaluate({}, _sid(denylist_hit=True, is_known_placeholder_artifact=True))
    assert not g.fired and g.arms["OVR4c_sender_denylist_hit"] and g.arms["OVR4_suppressed_by_placeholder"]


def test_url_codes():
    """One code per combination-table URL class; url_hard_override is not read (D2_1i-23, D2_1i-24)."""
    bl = {"url_verdict": "BLACKLISTED", "url_trace": {"origin_at_hit": "seed"}}
    assert reasons.url_codes(bl) == ["URL_BLACKLISTED"]
    learned = {"url_verdict": "BLACKLISTED", "url_trace": {"origin_at_hit": "live_traffic"}}
    assert reasons.url_codes(learned) == ["URL_BLACKLISTED_LEARNED"]                      # D2_1i-26
    for hard in (True, False):
        assert reasons.url_codes({"url_hard_override": hard, "url_verdict": "SUSPICIOUS"}) == \
            ["URL_DOMAIN_UNRECOGNIZED"]
    assert reasons.url_codes({"url_verdict": "CLEARED"}) == ["URL_DOMAIN_WHITELISTED"]
    assert reasons.url_codes({"url_verdict": "NO_URL"}) == ["NO_URL"]
    unresolved = {"url_verdict": "NO_URL", "url_trace": {"extracted_url": "http://%%%", "owner_domain": None}}
    assert reasons.url_codes(unresolved) == ["URL_UNRESOLVED"]                            # D2_1i-25


def test_vote_codes_cumulative_to_half():
    c = {"keywordrule": 0.19, "urgencyrule": 0.0, "senderrule": 0.0, "linksrule": 0.18,
         "financialrule": 0.13, "emotionalrule": 0.0, "spammyrule": 0.06, "contactrule": 0.0,
         "behaviourrule": 0.0, "timestamprule": 0.0}
    # total 0.56; 0.19 (34%) then 0.18 -> 66% >= 50%
    assert reasons.vote_codes(c) == ["SOLICITATION_LANGUAGE", "SUSPECT_LINK"]
    assert reasons.vote_codes({k: 0.0 for k in c}) == ["NO_INDICATORS"]
    one = dict.fromkeys(c, 0.0) | {"contactrule": 0.03}
    assert reasons.vote_codes(one) == ["UNVERIFIED_CONTACT"]


def test_override_precedence_order():
    url = {"url_verdict": "SUSPICIOUS"}
    sid = {"senderid_reason_codes": ["SENDER_DENYLISTED"]}
    codes = reasons.assemble(url, sid, {"keywordrule": 0.0}, extraction_ok=True)
    assert codes[:2] == ["SENDER_DENYLISTED", "URL_DOMAIN_UNRECOGNIZED"]   # fail-closed rule last


def test_explanation_never_claims_a_threshold():
    for votes in (0, 1, 2, 3):
        text = explanation.build(decision_path="ensemble_vote", codes=["SUSPECT_LINK"],
                                 fraud_votes=votes, combined_score=0.61, url_trace={})
        assert "threshold" not in text.lower()
        assert ("Flagged as fraud" in text) == (votes >= 2)


def _shape_inputs(corpus_rows):
    url_row = next(r for r in corpus_rows if "http" in r["message"])
    return [
        (corpus_rows[0]["sender"], corpus_rows[0]["message"]),
        (url_row["sender"], url_row["message"]),
        ("", "hello"), (None, "hi"), (float("nan"), "x"),
        ("123", ""), ("123", None), ("123", "   "),
    ]


def test_record_shape_identical_for_every_outcome(classifier, corpus_rows):
    paths = set()
    for sender, message in _shape_inputs(corpus_rows):
        rec = classifier.classify(sender, message, "US", event_id="t")
        assert tuple(rec) == RECORD_KEYS
        assert rec["reason_codes"], "every flag and every clear carries a reason (D-22)"
        paths.add(rec["decision_path"])
    assert {"not_checked"} < paths
    classifier.refdata.blacklist.reset()


def test_missing_sender_uses_stub(classifier):
    for sender in (None, "", "   ", float("nan")):
        rec = classifier.classify(sender, "hello there", event_id="m")
        assert rec["trace"]["sender_missing"] is True
        assert rec["sender_verdict"]["sender_type"] is None
        assert "SENDER_DENYLIST_NOT_EVALUABLE" in rec["reason_codes"]


def test_null_mode_is_labelled(classifier):
    rec = classifier.classify("+15555550100", "win a prize now", event_id=1)
    assert rec["null_extraction"] is True
    assert rec["extraction"]["error"] == "NULL_EXTRACTION_MODE"
    assert "EXTRACTION_NOT_EVALUABLE" in rec["reason_codes"]


def test_config_requires_explicit_values():
    with pytest.raises(TypeError):
        RuntimeConfig()                                           # type: ignore[call-arg]
    with pytest.raises(TypeError):
        RuntimeConfig(gate_scope="non_whitelisted", llm_method="API")   # retired (D2_1i-24)
    with pytest.raises(ValueError):
        RuntimeConfig(llm_method=None)
    with pytest.raises(ValueError):
        RuntimeConfig(llm_method="NULL")   # null is a flag, not a method
    with pytest.raises(TypeError):
        RuntimeConfig(llm_method=None, null_extraction="yes")
    cfg = RuntimeConfig(llm_method=None, null_extraction=True)
    assert cfg.effective_llm_method == "NULL"


def test_manifest_never_contains_key_values(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-should-never-appear")
    cfg = RuntimeConfig(llm_method="API")
    assert "sk-should-never-appear" not in repr(cfg.to_manifest())
