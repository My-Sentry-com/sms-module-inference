"""
Combination rules (D2_1i-23 to D2_1i-27): one explicit table that merges the
text verdict and the URL verdict into the final decision.

Specification: docs/design2_1_inference_combination_rules.md. That document
prints RULE_TABLE below, and tests/test_combination_rules.py fails if the two
ever differ.

Inputs (both already computed; nothing here retrains or re-scores anything):

* the TEXT verdict: the voters' majority vote before any override
  (`scoring.Scores.majority_vote`), or UNAVAILABLE when the language-model
  extraction failed, so the voters had no input (D2_1i-27);
* the URL class: `url_class()` below, read from the result of
  `url_verdict_v2_1.process_one`. That module is not modified (it is kept
  byte-identical, see `Additional Production Modules/brand_matching.py`);
  every distinction this table needs is read from what it already returns.

Precedence: the override gate (`gate.py`, arms OVR2 to OVR4: entity/domain
mismatch, contact denylist, SenderID) is checked first and, when it fires,
decides on its own (rule G). URL Hard Override #1 is no longer a gate arm: the
URL rows of this table replace it (D2_1i-23), and `gate_scope` is retired
(D2_1i-24) because the table fixes what a suspicious link does.

Pure functions, no I/O, no state.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from . import placeholders as ph

# ── Text verdict ─────────────────────────────────────────────────────────────
TEXT_FRAUD = "fraud"
TEXT_BENIGN = "benign"
TEXT_UNAVAILABLE = "unavailable"        # D2_1i-27: extraction failed, the vote had no input
TEXT_VERDICTS = (TEXT_FRAUD, TEXT_BENIGN, TEXT_UNAVAILABLE)

# ── URL class ────────────────────────────────────────────────────────────────
URL_NONE = "NO_URL"                          # no link in the message
URL_UNRESOLVED = "UNRESOLVED"                # a link was found, its owner domain was not (D2_1i-25)
URL_CLEARED = "CLEARED"                      # owner domain on the whitelist
URL_UNRECOGNIZED = "UNRECOGNIZED"            # on neither list: first seen
URL_BLACKLISTED_LEARNED = "BLACKLISTED_LEARNED"  # on the blacklist, added by live traffic (D2_1i-26)
URL_BLACKLISTED = "BLACKLISTED"              # on the blacklist from a curated source
URL_CLASSES = (URL_NONE, URL_UNRESOLVED, URL_CLEARED, URL_UNRECOGNIZED,
               URL_BLACKLISTED_LEARNED, URL_BLACKLISTED)

# The URL classes that flag a message on their own (D2_1i-23, D2_1i-25, D2_1i-26).
URL_FLAGGING = frozenset({URL_BLACKLISTED, URL_BLACKLISTED_LEARNED, URL_UNRECOGNIZED, URL_UNRESOLVED})

# Blacklist origins written by the blacklist's own learning (url_verdict_v2_1.py Step 5).
# Every other origin ("seed", "seed_category", or none recorded) counts as curated.
LEARNED_ORIGINS = frozenset({"live_traffic"})

# ── Outcomes ─────────────────────────────────────────────────────────────────
FLAG = "flag"          # verdict fraud, decided deterministically (no vote needed)
VOTE = "vote"          # verdict is the vote; the vote said fraud, or said benign and nothing objects
DEFER = "defer"        # no text verdict and nothing to flag: the vote stands, the failure policy decides

# ── Rule ids ─────────────────────────────────────────────────────────────────
RULE_GATE = "G_OVERRIDE_GATE"
R1_TEXT_FRAUD = "R1_TEXT_FRAUD"
R2A_URL_BLACKLISTED = "R2A_URL_BLACKLISTED"
R2B_URL_BLACKLISTED_LEARNED = "R2B_URL_BLACKLISTED_LEARNED"
R2C_URL_UNRECOGNIZED = "R2C_URL_UNRECOGNIZED"
R2D_URL_UNRESOLVED = "R2D_URL_UNRESOLVED"
R3A_URL_CLEARED = "R3A_URL_CLEARED"
R3B_NO_URL = "R3B_NO_URL"
R5_TEXT_UNAVAILABLE = "R5_TEXT_UNAVAILABLE"

URL_RULES = {
    URL_BLACKLISTED: R2A_URL_BLACKLISTED,
    URL_BLACKLISTED_LEARNED: R2B_URL_BLACKLISTED_LEARNED,
    URL_UNRECOGNIZED: R2C_URL_UNRECOGNIZED,
    URL_UNRESOLVED: R2D_URL_UNRESOLVED,
}


def _build_table() -> dict[tuple[str, str], tuple[str, str]]:
    """(text verdict, URL class) -> (outcome, rule id). Every pair, nothing implicit."""
    t: dict[tuple[str, str], tuple[str, str]] = {}
    for text in TEXT_VERDICTS:
        # A link that flags decides on its own, whatever the text says. When the text also
        # says fraud, the link rule is recorded as deciding because it needs no language
        # model; the text verdict is still on the evidence.
        for url, rule in URL_RULES.items():
            t[(text, url)] = (FLAG, rule)
    t[(TEXT_FRAUD, URL_CLEARED)] = (VOTE, R1_TEXT_FRAUD)
    t[(TEXT_FRAUD, URL_NONE)] = (VOTE, R1_TEXT_FRAUD)
    t[(TEXT_BENIGN, URL_CLEARED)] = (VOTE, R3A_URL_CLEARED)
    t[(TEXT_BENIGN, URL_NONE)] = (VOTE, R3B_NO_URL)
    t[(TEXT_UNAVAILABLE, URL_CLEARED)] = (DEFER, R5_TEXT_UNAVAILABLE)
    t[(TEXT_UNAVAILABLE, URL_NONE)] = (DEFER, R5_TEXT_UNAVAILABLE)
    return t


RULE_TABLE: dict[tuple[str, str], tuple[str, str]] = _build_table()


def _table_version() -> str:
    """16-hex id of the rule table and the gate precedence, so a run can record which rules answered."""
    rows = sorted(f"{t}|{u}|{o}|{r}" for (t, u), (o, r) in RULE_TABLE.items())
    rows.append(f"gate_first|{RULE_GATE}")
    rows.append("learned_origins|" + ",".join(sorted(LEARNED_ORIGINS)))
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()[:16]


RULE_TABLE_VERSION = _table_version()


def url_class(url_result: Mapping[str, Any]) -> str:
    """
    The URL class of one `url_verdict_v2_1.process_one` result.

    UNRESOLVED is the module's NO_URL with a link in its trace (Step 2 found a
    link but could not resolve its owner domain). BLACKLISTED is split on the
    origin of the blacklist entry that matched (`url_trace.origin_at_hit`).
    """
    verdict = url_result.get("url_verdict")
    trace = url_result.get("url_trace") or {}
    if verdict == "NO_URL":
        return URL_UNRESOLVED if trace.get("extracted_url") else URL_NONE
    if verdict == "CLEARED":
        return URL_CLEARED
    if verdict == "SUSPICIOUS":
        return URL_UNRECOGNIZED
    if verdict == "BLACKLISTED":
        return URL_BLACKLISTED_LEARNED if trace.get("origin_at_hit") in LEARNED_ORIGINS else URL_BLACKLISTED
    raise ValueError(f"unknown url_verdict {verdict!r}; the combination table has no row for it")


def text_verdict(majority_vote: int, extraction_ok: bool) -> str:
    if not extraction_ok:
        return TEXT_UNAVAILABLE
    return TEXT_FRAUD if majority_vote else TEXT_BENIGN


@dataclass(frozen=True)
class Decision:
    rule: str                    # the rule id that decided
    outcome: str                 # FLAG, VOTE or DEFER
    deterministic: bool          # True when the verdict did not come from the vote
    verdict: str                 # "fraud" or "benign" (for DEFER: the vote, as before)
    text_verdict: str
    url_class: str
    user_message: Optional[str]

    def evidence(self, url_result: Mapping[str, Any], gate_arms: Optional[Mapping[str, bool]] = None) -> dict:
        """What the record carries to show which verdict fired and why (Notion DoD item 1)."""
        trace = url_result.get("url_trace") or {}
        return {
            "rule": self.rule,
            "outcome": self.outcome,
            "text_verdict": self.text_verdict,
            "url_class": self.url_class,
            "url_verdict": url_result.get("url_verdict"),
            "url_verdict_reason": url_result.get("url_verdict_reason"),
            "url_owner_domain": url_result.get("url_owner_domain"),
            "extracted_url_present": bool(trace.get("extracted_url")),
            "blacklist_origin": trace.get("origin_at_hit"),
            "gate_fired": [a for a, v in (gate_arms or {}).items() if v],
        }


def user_message(verdict: str, cls: str) -> Optional[str]:
    """
    The user-facing sentence (PROVISIONAL wording, placeholders.py). A link warning
    whenever the message is flagged and its link flags; "a company we recognize"
    only when the message is allowed and its link is whitelisted; otherwise none.
    """
    if verdict == "fraud":
        if cls == URL_BLACKLISTED:
            return ph.USER_MSG_URL_REPORTED
        if cls in URL_FLAGGING:
            return ph.USER_MSG_URL_UNVERIFIED
        return None
    if cls == URL_CLEARED:
        return ph.USER_MSG_URL_RECOGNIZED
    return None


def decide(*, majority_vote: int, extraction_ok: bool, url_cls: str, gate_fired: bool) -> Decision:
    """
    Apply the gate precedence, then the table. Total: every input has a row.

    `majority_vote` is the voters' vote before any override (1 = fraud). It is the
    text verdict when the extraction succeeded; when it failed (D2_1i-27) the text
    verdict is UNAVAILABLE, and on a DEFER row the record keeps that vote, exactly
    as before, for the service's extraction_failure_policy to act on (D2_1i-06).
    """
    text = text_verdict(majority_vote, extraction_ok)
    if url_cls not in URL_CLASSES:
        raise ValueError(f"url class {url_cls!r} not in {URL_CLASSES}")
    if gate_fired:
        return Decision(RULE_GATE, FLAG, True, "fraud", text, url_cls, user_message("fraud", url_cls))
    outcome, rule = RULE_TABLE[(text, url_cls)]
    if outcome == FLAG:
        return Decision(rule, outcome, True, "fraud", text, url_cls, user_message("fraud", url_cls))
    verdict = "fraud" if majority_vote else "benign"
    # A DEFER verdict rests on a vote that had no input: nothing is said to the user.
    msg = None if outcome == DEFER else user_message(verdict, url_cls)
    return Decision(rule, outcome, False, verdict, text, url_cls, msg)
