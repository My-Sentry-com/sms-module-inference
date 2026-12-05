"""
The response contract (D2-16) and the extraction-failure policies (D2-18).

The service does not reclassify. `translate()` turns one design 1 record into
the response a client receives. Every difference from the record is listed in
the decisions document's D2-16 table and implemented here:

* `decision_path` adds `deterministic_only`; `coverage` is new.
* `reason_text` is design 1's `explanation`.
* `sender_verdict` collapses design 1's 12 sender fields on `senderid_r3_score > 0`.
* `override_fired` is the reason code of the highest-precedence override ARM
  THAT FIRED — taken from the gate's arms, never from `reason_codes`, which can
  carry a sender code for an arm placeholder suppression stopped from firing.
* When the vote is not reported (the `degraded` or `fail_closed_vote` policy
  after a failed extraction), its codes, scores and sentence are removed. The
  classifier still computed the vote; only the response differs, so CPU is the
  same under every policy.

Internal arm names (`OVR4a_...`) never appear in a response (D2-16).

Design 2_1 additions (design2_1_inference D2_1i-06, D2_1i-07):

* Six calibrated fields, 23 keys in all, in the SAME ORDER as the design 2_1
  benchmark service (`../design2_1_depArchitecture/service/contract.py`), so
  "design 2_1" has one response contract (change B, 2026-12-03). Every value
  is passed through from the design 1_1 record unchanged:
      calibrated_score          calibrated P(fraud) of the combined vote
      calibrated_shadow_score   the same when an override decided (shadow vote)
      calibration_label         what calibrated_score is ("calibrated probability
                                of fraud (<method>, fitted on <partition>)")
      calibrated_vote_agree     does calibrated_score >= 0.5 agree with the vote?
      calibrated_risk_band      low / medium / high on calibrated_score
                                (PLACEHOLDER cuts, design2_1/placeholders.py)
      calibration_version       16-hex id of the bundle's calibrators
  All six are null when the bundle has no calibrators.
* Which fields are removed when the vote is not reported: VOTE_FIELDS below.
  `calibration_label` is removed with the vote (it labels `calibrated_score`,
  which is removed); `calibration_version` stays (it describes the loaded
  bundle, not this message's vote). A NOT_CHECKED response the service decides
  itself carries `calibration_version` only, exactly as the runtime's own
  not-checked record does.
* Policy `fail_closed_vote`: a failed extraction where an override fired is
  answered like `degraded` (the override verdict and its reasons, vote fields
  removed); one where no override fired is refused with 503 by the app —
  `refuses()` says which, and `translate()` will not build a body for it.

RESPONSE VALUES — fields that only take values from a fixed set (see also
inference/options.py for the settings):
    decision_path          deterministic_override | ensemble_vote | deterministic_only | not_checked
    coverage               full | degraded | not_checked            (service/placeholders.py)
    verdict                the runtime's verdict strings, or null (deterministic_only / not_checked)
    risk_band              low | medium | high | null               (PLACEHOLDER cuts on score)
    calibrated_risk_band   low | medium | high | null               (PLACEHOLDER cuts on calibrated_score)
    calibrated_vote_agree  true | false | null
    sender_verdict         suspicious | no-match | null             (service/placeholders.py)
    override_fired         one code of reasons.OVERRIDE_PRECEDENCE, or null
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from design2_1 import combination as comb
from design2_1 import explanation as expl
from design2_1 import gate as gate_mod
from design2_1 import placeholders as d1ph
from design2_1 import reasons

from . import placeholders as ph

# D2_1i-07: 23 keys, the order of the design 2_1 benchmark service (change B), then the two
# combination-rule keys (D2_1i-23), appended so the first 23 keep the benchmark's order:
#     fired_rule     the combination rule that decided (design2_1/combination.py rule ids)
#     user_message   the user-facing sentence about the link, or null (PROVISIONAL wording)
BENCHMARK_RESPONSE_KEYS = (
    "event_id", "decision_path", "coverage", "verdict", "score", "shadow_score",
    "calibrated_score", "calibrated_shadow_score", "calibration_label", "calibrated_vote_agree",
    "confidence", "risk_band", "calibrated_risk_band", "reason_codes", "reason_text",
    "primary_domain", "sender_verdict", "override_fired", "model_version", "calibration_version",
    "blocklist_version", "checked_at", "server_internal_ms",
)
COMBINATION_RESPONSE_KEYS = ("fired_rule", "user_message")
RESPONSE_KEYS = BENCHMARK_RESPONSE_KEYS + COMBINATION_RESPONSE_KEYS

# The six calibrated fields (all null when the bundle has no calibrators).
CALIBRATED_KEYS = ("calibrated_score", "calibrated_shadow_score", "calibration_label",
                   "calibrated_vote_agree", "calibrated_risk_band", "calibration_version")

# Removed with the vote when it is not reported (D2-18 degraded, D2_1i-06 fail_closed_vote).
# `calibration_version` is not here: it describes the loaded bundle, not this message's vote.
VOTE_FIELDS = ("score", "shadow_score", "confidence", "risk_band",
               "calibrated_score", "calibrated_shadow_score", "calibration_label",
               "calibrated_vote_agree", "calibrated_risk_band")

# Policies under which a failed extraction's vote is not reported.
_VOTE_NOT_REPORTED_POLICIES = ("degraded", "fail_closed_vote")

DETERMINISTIC_ONLY = "deterministic_only"
DECISION_PATHS = (gate_mod.DETERMINISTIC_OVERRIDE, gate_mod.ENSEMBLE_VOTE,
                  DETERMINISTIC_ONLY, gate_mod.NOT_CHECKED)

# Codes that describe the vote (D-19, D-20). Removed when the vote is not reported.
VOTE_CODES = frozenset(reasons.RULE_TO_VOTE_CODE.values()) | {reasons.NO_INDICATORS}

# Gate arm -> D-19 override code. The URL's code comes from the combination table's URL class
# (D2_1i-23): OVR1 is no longer a gate arm.
_ARM_CODES = {
    "OVR2_entity_domain_mismatch": reasons.ENTITY_DOMAIN_MISMATCH,
    "OVR3_body_contact_denylist": reasons.BODY_CONTACT_DENYLISTED,
}
# OVR#4's sub-arms count only when OVR4_senderid itself fired (placeholder suppression).
_OVR4_SUB_ARM_CODES = {
    "OVR4c_sender_denylist_hit": reasons.SENDER_DENYLISTED,
    "OVR4a_brand_domain_mismatch": reasons.SENDER_BRAND_MISMATCH,
    "OVR4b_sender_brand_multiplicity": reasons.SENDER_BRAND_MULTIPLICITY,
}
_PRECEDENCE = {c: i for i, c in enumerate(reasons.OVERRIDE_PRECEDENCE)}


def extraction_failed(record: Mapping[str, Any]) -> bool:
    """True when the record's extraction carries an error (including null mode)."""
    extraction = record.get("extraction") or {}
    return record.get("decision_path") != gate_mod.NOT_CHECKED and extraction.get("error") is not None


def coverage(record: Mapping[str, Any]) -> str:
    if record.get("decision_path") == gate_mod.NOT_CHECKED:
        return ph.COVERAGE_NOT_CHECKED
    return ph.COVERAGE_DEGRADED if extraction_failed(record) else ph.COVERAGE_FULL


def fired_override_codes(record: Mapping[str, Any]) -> list[str]:
    """Reason codes of the gate arms and the URL rule that fired, in D-19 precedence order."""
    arms = record.get("override_arms") or {}
    codes: set[str] = set()
    url_cls = (record.get("rule_evidence") or {}).get("url_class")
    if url_cls in comb.URL_FLAGGING:
        codes.add(reasons.URL_CLASS_CODES[url_cls])
    for arm, code in _ARM_CODES.items():
        if arms.get(arm):
            codes.add(code)
    if arms.get("OVR4_senderid"):
        sub = [code for arm, code in _OVR4_SUB_ARM_CODES.items() if arms.get(arm)]
        if not sub:
            raise ValueError("OVR4 fired with no sub-arm set; senderid_r3_score > 0 implies one")
        codes.update(sub)
    return sorted(codes, key=_PRECEDENCE.__getitem__)


def override_code(record: Mapping[str, Any]) -> Optional[str]:
    if not record.get("override_fired"):
        return None
    codes = fired_override_codes(record)
    if not codes:
        raise ValueError("override_fired is true but no arm maps to an override code")
    return codes[0]


def sender_verdict(record: Mapping[str, Any]) -> Optional[str]:
    sid = record.get("sender_verdict")
    if sid is None:
        return None
    r3 = sid.get("senderid_r3_score") or 0.0
    return ph.SENDER_SUSPICIOUS if float(r3) > 0.0 else ph.SENDER_NO_MATCH


def vote_reported(record: Mapping[str, Any], policy: str) -> bool:
    """
    D2-18 / D2_1i-06: under `degraded` and `fail_closed_vote`, a vote on a failed
    extraction's placeholder row (every indicator empty) is not reported.
    """
    return not (policy in _VOTE_NOT_REPORTED_POLICIES and extraction_failed(record))


def refuses(record: Mapping[str, Any], policy: str) -> bool:
    """
    True when the policy answers this record with 503 instead of a body:
        fail_closed       any failed extraction;
        fail_closed_vote  a failed extraction where no override fired (D2_1i-06) — the
                          verdict would rest on the vote alone, and the vote had no input.
    A failed extraction where an override fired is answered under fail_closed_vote: the
    override needs no language model, and its reasons are complete.
    """
    if not extraction_failed(record):
        return False
    if policy == "fail_closed":
        return True
    return policy == "fail_closed_vote" and not record.get("override_fired")


def translate(record: Mapping[str, Any], policy: str) -> dict:
    """One design 1 record -> one response with exactly RESPONSE_KEYS (D2-16)."""
    if refuses(record, policy):
        raise ValueError(f"{policy} answers this failed extraction with 503, not a response body")

    timing = record.get("timing_ns") or {}
    base = {                                    # RESPONSE_KEYS order
        "event_id": record.get("event_id"),
        "decision_path": record.get("decision_path"),
        "coverage": coverage(record),
        "verdict": record.get("verdict"),
        "score": record.get("score"),
        "shadow_score": record.get("shadow_score"),
        "calibrated_score": record.get("calibrated_score"),
        "calibrated_shadow_score": record.get("calibrated_shadow_score"),
        "calibration_label": record.get("calibration_label"),
        "calibrated_vote_agree": record.get("calibrated_vote_agree"),
        "confidence": record.get("confidence"),
        "risk_band": record.get("risk_band"),
        "calibrated_risk_band": record.get("calibrated_risk_band"),
        "reason_codes": list(record.get("reason_codes") or []),
        "reason_text": record.get("explanation"),
        "primary_domain": record.get("primary_domain"),
        "sender_verdict": sender_verdict(record),
        "override_fired": None,
        "model_version": record.get("model_version"),
        "calibration_version": record.get("calibration_version"),
        "blocklist_version": record.get("blocklist_version"),
        "checked_at": record.get("checked_at"),
        "server_internal_ms": _ms(timing.get("total")),
        "fired_rule": record.get("fired_rule"),
        "user_message": record.get("user_message"),
    }
    if record.get("decision_path") == gate_mod.NOT_CHECKED:
        return base

    base["override_fired"] = override_code(record)
    if vote_reported(record, policy):
        return base

    # The vote is not reported: remove what describes it.
    codes = [c for c in base["reason_codes"] if c not in VOTE_CODES]
    base.update(reason_codes=codes, **dict.fromkeys(VOTE_FIELDS))
    if record.get("override_fired"):
        sentence_codes = [c for c in codes if c != d1ph.CODE_EXTRACTION_NOT_EVALUABLE]
        url_trace = (record.get("trace") or {}).get("url_trace") or {}
        base["reason_text"] = expl.build(decision_path=gate_mod.DETERMINISTIC_OVERRIDE,
                                         codes=sentence_codes, fraud_votes=None,
                                         combined_score=None, url_trace=url_trace) + ph.TAIL_VOTE_NOT_REPORTED
    else:
        base.update(decision_path=DETERMINISTIC_ONLY, verdict=None, user_message=None,
                    reason_text=ph.SENTENCE_DETERMINISTIC_ONLY)
    return base


def not_checked_response(*, event_id: Any, reason: str, sentence: str, model_version: Optional[str],
                         blocklist_version: Optional[str], started_ns: int,
                         calibration_version: Optional[str] = None) -> dict:
    """
    A NOT_CHECKED response the service decides itself (OVER_CAP, missing event_id): same shape.
    `calibration_version` is set as on the runtime's own not-checked record (D1_1-03); every
    other calibrated value is null, because the voters did not run (D2_1i-07).
    """
    out = dict.fromkeys(RESPONSE_KEYS)
    out.update({
        "event_id": event_id,
        "decision_path": gate_mod.NOT_CHECKED,
        "coverage": ph.COVERAGE_NOT_CHECKED,
        "reason_codes": reasons.not_checked(reason),
        "reason_text": sentence,
        "model_version": model_version,
        "calibration_version": calibration_version,
        "blocklist_version": blocklist_version,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    })
    out["server_internal_ms"] = _ms(time.perf_counter_ns() - started_ns)
    return out


def _ms(ns: Optional[int]) -> Optional[float]:
    return None if ns is None else round(ns / 1e6, 4)
