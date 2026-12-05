"""
Human-readable explanation (D-21): one or two plain sentences, assembled
deterministically from template out of fields already on the record. No LLM.
Product-level, so it runs on every message and is a timed stage.

Departure from D-21's vote example ("scored 0.61 against a 0.40 threshold"):
the verdict is the 2-of-3 vote, and `combined_score` is a threshold-normalised
margin that can disagree with it. The sentence therefore states the vote and
gives the score only as uncalibrated context — it never claims a threshold
comparison the decision did not make.

Design 1_1 (D1_1-07): the sentence is unchanged and still quotes the
uncalibrated combined_score. A calibrated probability is on the record for
reviewers, but no sentence says "N% chance of fraud" until the product owner
decides which score users may see (calibration spec §6, open item).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from . import placeholders as ph
from . import reasons as rc

_OVERRIDE_PHRASES = {
    rc.URL_BLACKLISTED: "the link points to a domain on the blacklist",
    rc.SENDER_DENYLISTED: "the sender's number is on the sender denylist",
    rc.BODY_CONTACT_DENYLISTED: "the message gives a phone number or address that is on the sender denylist",
    rc.ENTITY_DOMAIN_MISMATCH: "the message names a brand but links to a domain that brand does not use",
    rc.SENDER_BRAND_MISMATCH: "the sender's address does not belong to the brand the message names",
    rc.SENDER_BRAND_MULTIPLICITY: "the sender's address names more than one brand",
    rc.URL_BLACKLISTED_LEARNED: ("the link points to a domain the blacklist learned from earlier messages "
                                 "(seen before, never confirmed as a scam)"),
    rc.URL_DOMAIN_UNRECOGNIZED: "the link points to a domain that is on neither the known-good nor the known-bad list",
    rc.URL_UNRESOLVED: "the message contains a link whose website could not be identified",
}

_VOTE_PHRASES = {
    "SOLICITATION_LANGUAGE": "solicitation language",
    "URGENCY": "urgent language",
    "SENDER_IDENTITY_FLAGGED": "a suspicious sender identity",
    "SUSPECT_LINK": "suspicious links",
    "PAYMENT_REQUEST": "payment or prize language",
    "EMOTIONAL_PRESSURE": "emotional pressure",
    "UNVERIFIED_CONTACT": "unverifiable contact details",
    "SENDER_BEHAVIOUR_FLAGGED": "unusual sender behaviour",
    "TIMING_OR_LOCATION_FLAGGED": "timing or location red flags",
}


def _join(items: Sequence[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _drivers(codes: Sequence[str]) -> list[str]:
    return [_VOTE_PHRASES[c] for c in codes if c in _VOTE_PHRASES]


def build(*, decision_path: str, codes: Sequence[str], fraud_votes: Optional[int],
          combined_score: Optional[float], url_trace: Mapping[str, Any]) -> str:
    if decision_path == "not_checked":
        return ("Not checked: the message has no text." if rc.NO_TEXT in codes
                else "Not checked: the message was missing.")

    drivers = _drivers(codes)
    tail = ""
    if ph.CODE_EXTRACTION_NOT_EVALUABLE in codes:
        tail = " The language-model assessment was unavailable, so the models saw no indicators."

    if decision_path == "deterministic_override":
        primary = next((c for c in codes if c in _OVERRIDE_PHRASES), None)
        phrase = _OVERRIDE_PHRASES.get(primary, "a deterministic check fired")
        category = url_trace.get("threat_category") if primary == rc.URL_BLACKLISTED else None
        if category:
            phrase += f", previously reported as {category}"
        sentence = f"Flagged as fraud: {phrase}."
        if fraud_votes is not None and fraud_votes >= 2:
            sentence += f" {fraud_votes} of 3 models would also have flagged it."
        return sentence + tail

    score_ctx = f" (combined score {combined_score:.2f}, uncalibrated)" if combined_score is not None else ""
    if fraud_votes is not None and fraud_votes >= 2:
        driven = f", driven mainly by {_join(drivers)}" if drivers else ""
        return f"Flagged as fraud: {fraud_votes} of 3 models flagged it{driven}{score_ctx}." + tail
    if not drivers:
        return f"Not flagged: no fraud indicators were found{score_ctx}." + tail
    return (f"Not flagged: {fraud_votes} of 3 models flagged it, short of a majority; "
            f"indicators seen: {_join(drivers)}{score_ctx}." + tail)
