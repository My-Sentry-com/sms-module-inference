"""
Reason codes (D-19, D-20, D-22). Codes name observable facts, never
conclusions — no code means "this is a scam".

Order of the returned array:
  1. override codes, by evidential directness (D-19's list)
  2. vote codes, cumulative-to-share of OW contributions (D-20)
  3. coverage / clear codes (sender coverage, URL clear, extraction status)

The array returns EVERYTHING. Precedence only decides which single code
renders (`primary_reason`). Vote codes are computed on both paths: on an
overridden message they describe what drove the shadow vote.

Placeholder values (the 50% share, the choice of OW contributions, and the
provisional codes) live in `placeholders.py`.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from . import _paths  # noqa: F401
from . import combination as comb
from . import placeholders as ph

import senderid_verdict

# ── Override path (D-19) ─────────────────────────────────────────────────────
URL_BLACKLISTED = "URL_BLACKLISTED"
URL_BLACKLISTED_LEARNED = "URL_BLACKLISTED_LEARNED"    # D2_1i-26: added by live traffic, not confirmed
URL_DOMAIN_UNRECOGNIZED = "URL_DOMAIN_UNRECOGNIZED"
URL_UNRESOLVED = "URL_UNRESOLVED"                      # D2_1i-25: a link whose owner domain is unknown
ENTITY_DOMAIN_MISMATCH = "ENTITY_DOMAIN_MISMATCH"
SENDER_DENYLISTED = senderid_verdict.CODE_SENDER_DENYLISTED
BODY_CONTACT_DENYLISTED = senderid_verdict.CODE_BODY_CONTACT_DENYLISTED
SENDER_BRAND_MISMATCH = senderid_verdict.CODE_SENDER_BRAND_MISMATCH
SENDER_BRAND_MULTIPLICITY = senderid_verdict.CODE_SENDER_BRAND_MULTIPLICITY

OVERRIDE_PRECEDENCE = (
    URL_BLACKLISTED,
    SENDER_DENYLISTED,
    BODY_CONTACT_DENYLISTED,
    ENTITY_DOMAIN_MISMATCH,
    SENDER_BRAND_MISMATCH,
    SENDER_BRAND_MULTIPLICITY,
    URL_BLACKLISTED_LEARNED,      # seen before, never confirmed (D2_1i-26)
    URL_DOMAIN_UNRECOGNIZED,      # first seen: the fail-closed rule, weak evidence
    URL_UNRESOLVED,               # last: not even an owner domain to check (D2_1i-25)
)

# Combination-table URL class -> its reason code (D2_1i-23). Every class has one.
URL_CLASS_CODES = {
    comb.URL_BLACKLISTED: URL_BLACKLISTED,
    comb.URL_BLACKLISTED_LEARNED: URL_BLACKLISTED_LEARNED,
    comb.URL_UNRECOGNIZED: URL_DOMAIN_UNRECOGNIZED,
    comb.URL_UNRESOLVED: URL_UNRESOLVED,
    comb.URL_CLEARED: ph.CODE_URL_DOMAIN_WHITELISTED,
    comb.URL_NONE: ph.CODE_NO_URL,
}

# ── Vote path (D-19) ─────────────────────────────────────────────────────────
RULE_TO_VOTE_CODE = {
    "keywordrule":   "SOLICITATION_LANGUAGE",
    "spammyrule":    "SOLICITATION_LANGUAGE",
    "urgencyrule":   "URGENCY",
    "senderrule":    "SENDER_IDENTITY_FLAGGED",
    "linksrule":     "SUSPECT_LINK",
    "financialrule": "PAYMENT_REQUEST",
    "emotionalrule": "EMOTIONAL_PRESSURE",
    "contactrule":   "UNVERIFIED_CONTACT",
    "behaviourrule": "SENDER_BEHAVIOUR_FLAGGED",
    "timestamprule": "TIMING_OR_LOCATION_FLAGGED",
}
NO_INDICATORS = "NO_INDICATORS"

# ── Non-result ───────────────────────────────────────────────────────────────
NOT_CHECKED = "NOT_CHECKED"
NO_TEXT = "NO_TEXT"
INPUT_MISSING = "INPUT_MISSING"


def url_codes(url_result: Mapping[str, Any]) -> list[str]:
    """
    The URL code of the combination table's URL class (D2_1i-23), plus entity mismatch.
    A flagging class always yields its override code: since gate_scope was retired
    (D2_1i-24) every one of them flags, so there is no unflagged suspicious link.
    """
    codes = [URL_CLASS_CODES[comb.url_class(url_result)]]
    if url_result.get("entity_domain_mismatch"):
        codes.append(ENTITY_DOMAIN_MISMATCH)
    return codes


def vote_codes(contributions: Mapping[str, float]) -> list[str]:
    """
    D-20: rules in descending contribution order until their combined share
    of the total reaches the placeholder share; mapped to codes, de-duplicated
    in order. Ties keep RULE_NAMES order. Nothing fired -> NO_INDICATORS.
    """
    total = sum(v for v in contributions.values() if v > 0)
    if total <= 0:
        return [NO_INDICATORS]
    ranked = sorted(((v, i, r) for i, (r, v) in enumerate(contributions.items()) if v > 0),
                    key=lambda t: (-t[0], t[1]))
    picked: list[str] = []
    running = 0.0
    for v, _, rule in ranked:
        code = RULE_TO_VOTE_CODE[rule]
        if code not in picked:
            picked.append(code)
        running += v
        if running / total >= ph.VOTE_CODE_CUMULATIVE_SHARE:
            break
    return picked


def assemble(url_result: Mapping[str, Any], sid_result: Mapping[str, Any],
             contributions: Mapping[str, float], extraction_ok: bool) -> list[str]:
    sid_codes = senderid_verdict.reason_codes(sid_result) if "senderid_reason_codes" not in sid_result \
        else list(sid_result["senderid_reason_codes"])
    candidates = url_codes(url_result) + sid_codes
    order = {c: i for i, c in enumerate(OVERRIDE_PRECEDENCE)}
    overrides = sorted({c for c in candidates if c in order}, key=order.__getitem__)
    coverage = [c for c in dict.fromkeys(candidates) if c not in order]
    if not extraction_ok:
        coverage.append(ph.CODE_EXTRACTION_NOT_EVALUABLE)
    return overrides + vote_codes(contributions) + coverage


def not_checked(reason: str) -> list[str]:
    return [NOT_CHECKED, reason]


def primary(codes: Sequence[str]) -> str | None:
    return codes[0] if codes else None
