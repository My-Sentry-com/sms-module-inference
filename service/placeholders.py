"""
PROVISIONAL SERVICE VALUES — every invented, not-yet-owned value of the service lives here.

Same rule as design 1's placeholders.py (D-18): nothing here is a decision. Each
value is a default applied while the design 2 review fixes were made, listed in
§7 of the decisions document as awaiting confirmation. Edit them HERE ONLY.
"""

from __future__ import annotations

# ── Size limits (D2-03) ──────────────────────────────────────────────────────
# Raw request body, checked before JSON parsing -> 413.
MAX_BODY_BYTES = 16 * 1024
# The `message` field, in characters, checked after parsing -> 200 NOT_CHECKED + OVER_CAP.
# Corpus: max 946, p99 434, median 74.
MAX_MESSAGE_CHARS = 2_000

# ── Threadpool (D2-06) ───────────────────────────────────────────────────────
# Set explicitly rather than inherited; anyio's default is also 40.
THREADPOOL_SIZE = 40

# ── Reason code (D2-17, L-9) ─────────────────────────────────────────────────
# Awaiting ratification by the reason-code register owner, as design 1's provisional codes are.
CODE_OVER_CAP = "OVER_CAP"
PROVISIONAL_REASON_CODES = (CODE_OVER_CAP,)

# ── Response enums (D2-16) ───────────────────────────────────────────────────
COVERAGE_FULL = "full"
COVERAGE_DEGRADED = "degraded"
COVERAGE_NOT_CHECKED = "not_checked"

# `sender_verdict` collapse of design 1's 12 sender fields: suspicious when senderid_r3_score > 0,
# the value the sender override decides on. Needs product sign-off.
SENDER_SUSPICIOUS = "suspicious"
SENDER_NO_MATCH = "no-match"

# ── Sentences (D2-16, D2-17; product-level per D-21) ─────────────────────────
SENTENCE_OVER_CAP = "Not checked: the message is longer than this service accepts."
SENTENCE_NO_EVENT_ID = "Not checked: the request carried no event identifier."
SENTENCE_DETERMINISTIC_ONLY = ("No verdict: no deterministic check fired, and the language-model "
                               "assessment was unavailable, so the models were not consulted.")
# Appended to design 1's override sentence when the vote is not reported (degraded policy).
TAIL_VOTE_NOT_REPORTED = " The language-model assessment was unavailable, so the models were not consulted."

# ── Policy for a missing event_id (D2-02) ────────────────────────────────────
# A verdict that cannot be joined to its event is not usable: answered as NOT_CHECKED + INPUT_MISSING.
MISSING_EVENT_ID_IS_NOT_CHECKED = True
