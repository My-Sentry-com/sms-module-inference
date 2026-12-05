"""The response contract (D2-16) and the extraction-failure policies (D2-18), as in Design 2."""

from __future__ import annotations

import json

import pytest

from design2_1 import placeholders as d1ph
from service import contract
from service import placeholders as ph

# OVR1 is no longer a gate arm: the URL's code comes from the combination table's URL class (D2_1i-23).
ARMS_OFF = {"OVR2_entity_domain_mismatch": False,
            "OVR3_body_contact_denylist": False, "OVR4_senderid": False,
            "OVR4a_brand_domain_mismatch": False, "OVR4b_sender_brand_multiplicity": False,
            "OVR4c_sender_denylist_hit": False, "OVR4_suppressed_by_placeholder": False}


_URL_VERDICT_OF_CLASS = {"NO_URL": "NO_URL", "UNRESOLVED": "NO_URL", "CLEARED": "CLEARED",
                         "UNRECOGNIZED": "SUSPICIOUS", "BLACKLISTED_LEARNED": "BLACKLISTED",
                         "BLACKLISTED": "BLACKLISTED"}


def make_record(*, fired=False, arms=None, url_class="NO_URL", extraction_error=None,
                codes=("NO_URL", "SOLICITATION_LANGUAGE"), verdict=None, r3=0.0,
                fired_rule=None, user_message=None):
    arms = {**ARMS_OFF, **(arms or {})}
    url_verdict = _URL_VERDICT_OF_CLASS[url_class]
    return {
        "event_id": "e", "checked_at": "t", "decision_path": "deterministic_override" if fired else "ensemble_vote",
        "fired_rule": fired_rule or ("G_OVERRIDE_GATE" if fired else "R3B_NO_URL"),
        "rule_evidence": {"url_class": url_class}, "user_message": user_message,
        "verdict": verdict or ("fraud" if fired else "benign"),
        "score": None if fired else 0.42, "shadow_score": 0.42 if fired else None,
        "confidence": 1.0, "risk_band": "medium", "reason_codes": list(codes),
        "explanation": "design 1 sentence", "primary_domain": None, "url_verdict": url_verdict,
        "sender_verdict": {"senderid_r3_score": r3}, "override_fired": fired, "override_arms": arms,
        "extraction": {"error": extraction_error}, "model_version": "m", "blocklist_version": "b",
        "trace": {"url_trace": {}}, "timing_ns": {"total": 1_500_000},
    }


NOT_CHECKED = {"event_id": "e", "checked_at": "t", "decision_path": "not_checked", "verdict": None,
               "score": None, "shadow_score": None, "confidence": None, "risk_band": None,
               "reason_codes": ["NOT_CHECKED", "NO_TEXT"], "explanation": "Not checked: the message has no text.",
               "primary_domain": None, "sender_verdict": None, "override_fired": False,
               "override_arms": None, "extraction": None, "model_version": "m",
               "blocklist_version": "b", "timing_ns": {"total": 1000}}


@pytest.mark.parametrize("arms,url_class,expected", [
    ({}, "BLACKLISTED", "URL_BLACKLISTED"),
    ({}, "BLACKLISTED_LEARNED", "URL_BLACKLISTED_LEARNED"),          # D2_1i-26
    ({}, "UNRECOGNIZED", "URL_DOMAIN_UNRECOGNIZED"),
    ({}, "UNRESOLVED", "URL_UNRESOLVED"),                            # D2_1i-25
    ({"OVR2_entity_domain_mismatch": True}, "CLEARED", "ENTITY_DOMAIN_MISMATCH"),
    ({"OVR3_body_contact_denylist": True}, "NO_URL", "BODY_CONTACT_DENYLISTED"),
    ({"OVR4_senderid": True, "OVR4c_sender_denylist_hit": True}, "NO_URL", "SENDER_DENYLISTED"),
    ({"OVR4_senderid": True, "OVR4a_brand_domain_mismatch": True}, "NO_URL", "SENDER_BRAND_MISMATCH"),
    ({"OVR4_senderid": True, "OVR4b_sender_brand_multiplicity": True}, "NO_URL", "SENDER_BRAND_MULTIPLICITY"),
    # Precedence (D-19): the fail-closed URL rule is weakest; a curated blacklist hit is strongest,
    # a learned one now ranks below every gate arm (D2_1i-26).
    ({"OVR4_senderid": True, "OVR4c_sender_denylist_hit": True}, "UNRECOGNIZED", "SENDER_DENYLISTED"),
    ({"OVR4_senderid": True, "OVR4c_sender_denylist_hit": True}, "BLACKLISTED_LEARNED", "SENDER_DENYLISTED"),
    ({"OVR4_senderid": True, "OVR4c_sender_denylist_hit": True}, "BLACKLISTED", "URL_BLACKLISTED"),
    ({"OVR2_entity_domain_mismatch": True}, "BLACKLISTED", "URL_BLACKLISTED"),
    ({"OVR2_entity_domain_mismatch": True}, "UNRESOLVED", "ENTITY_DOMAIN_MISMATCH"),
    # Placeholder suppression: a sender arm reads True but OVR#4 did not fire, so it must not be named.
    ({"OVR2_entity_domain_mismatch": True, "OVR4c_sender_denylist_hit": True,
      "OVR4_suppressed_by_placeholder": True}, "CLEARED", "ENTITY_DOMAIN_MISMATCH"),
])
def test_override_code_comes_from_arms_that_fired(arms, url_class, expected):
    rec = make_record(fired=True, arms=arms, url_class=url_class,
                      codes=("SENDER_DENYLISTED", "ENTITY_DOMAIN_MISMATCH"))
    assert contract.override_code(rec) == expected
    assert contract.translate(rec, "degraded")["override_fired"] == expected


def test_no_override_means_null():
    assert contract.translate(make_record(), "degraded")["override_fired"] is None


def test_sender_collapse():
    assert contract.sender_verdict(make_record(r3=1.0)) == ph.SENDER_SUSPICIOUS
    assert contract.sender_verdict(make_record(r3=0.0)) == ph.SENDER_NO_MATCH
    assert contract.sender_verdict(NOT_CHECKED) is None


def test_full_coverage_passes_the_vote_through():
    out = contract.translate(make_record(), "degraded")
    assert out["coverage"] == "full" and out["decision_path"] == "ensemble_vote"
    assert out["score"] == 0.42 and "SOLICITATION_LANGUAGE" in out["reason_codes"]
    assert out["reason_text"] == "design 1 sentence" and out["server_internal_ms"] == 1.5


def test_degraded_without_override_gives_no_verdict():
    rec = make_record(extraction_error="boom", codes=("NO_URL", "NO_INDICATORS", d1ph.CODE_EXTRACTION_NOT_EVALUABLE))
    out = contract.translate(rec, "degraded")
    assert out["decision_path"] == contract.DETERMINISTIC_ONLY and out["verdict"] is None
    assert out["coverage"] == "degraded"
    assert out["score"] is None and out["confidence"] is None and out["risk_band"] is None
    assert out["reason_codes"] == ["NO_URL", d1ph.CODE_EXTRACTION_NOT_EVALUABLE]
    assert out["reason_text"] == ph.SENTENCE_DETERMINISTIC_ONLY


def test_degraded_with_override_keeps_the_verdict_and_drops_the_vote():
    rec = make_record(fired=True, arms={"OVR2_entity_domain_mismatch": True}, extraction_error="boom",
                      codes=("ENTITY_DOMAIN_MISMATCH", "SOLICITATION_LANGUAGE", d1ph.CODE_EXTRACTION_NOT_EVALUABLE))
    out = contract.translate(rec, "degraded")
    assert out["verdict"] == "fraud" and out["decision_path"] == "deterministic_override"
    assert out["shadow_score"] is None and "SOLICITATION_LANGUAGE" not in out["reason_codes"]
    assert out["reason_text"].endswith(ph.TAIL_VOTE_NOT_REPORTED)
    assert "would also have flagged" not in out["reason_text"]


def test_design1_parity_reports_the_vote_on_a_degraded_run():
    rec = make_record(extraction_error="boom")
    out = contract.translate(rec, "design1_parity")
    assert out["coverage"] == "degraded" and out["score"] == 0.42 and out["verdict"] == "benign"


def test_fail_closed_never_translates_a_failed_extraction():
    with pytest.raises(ValueError):
        contract.translate(make_record(extraction_error="boom"), "fail_closed")


def test_not_checked_record():
    out = contract.translate(NOT_CHECKED, "degraded")
    assert out["coverage"] == "not_checked" and out["verdict"] is None and out["override_fired"] is None


def test_identical_shape_for_every_outcome():
    outs = [contract.translate(make_record(), "degraded"),
            contract.translate(make_record(fired=True, arms={"OVR3_body_contact_denylist": True}), "degraded"),
            contract.translate(make_record(extraction_error="x"), "degraded"),
            contract.translate(make_record(extraction_error="x"), "design1_parity"),
            contract.translate(NOT_CHECKED, "degraded"),
            contract.not_checked_response(event_id=None, reason="INPUT_MISSING", sentence="s",
                                          model_version="m", blocklist_version="b", started_ns=0)]
    for out in outs:
        assert tuple(out) == contract.RESPONSE_KEYS


@pytest.mark.parametrize("policy", ["degraded", "design1_parity"])
def test_real_records(classifier, corpus_rows, policy):
    """Over real corpus rows: shape, no internal arm names, override_fired consistent with the path."""
    classifier.refdata.blacklist.reset()
    for i, r in enumerate(corpus_rows[:300]):
        rec = classifier.classify(r["sender"], r["message"], r["receiverISOCountryCode"], event_id=i)
        out = contract.translate(rec, policy)
        assert tuple(out) == contract.RESPONSE_KEYS
        assert "OVR" not in json.dumps(out)
        assert (out["override_fired"] is not None) == (out["decision_path"] == "deterministic_override")
        assert out["decision_path"] in contract.DECISION_PATHS
    classifier.refdata.blacklist.reset()
