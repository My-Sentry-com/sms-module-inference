"""
PROVISIONAL VALUES — every invented, not-yet-owned value lives here (D-18).

Nothing in this file is a decision. Each value was approved as a placeholder
so the output contract can be exercised end to end; the owners named in the
spec have not set them. Edit them HERE ONLY, so a placeholder can never be
inherited elsewhere as if it were settled.
"""

from __future__ import annotations

from typing import Optional, Sequence

# ── Risk band (D-17, D-18) ───────────────────────────────────────────────────
# PLACEHOLDER cut points on `combined_score` (threshold-normalised, 0.5 = the
# point at which a voter flips). Internal only — `risk_band` is never rendered.
# (upper bound exclusive, band name); the last entry catches everything else.
RISK_BAND_CUTS: tuple[tuple[float, str], ...] = (
    (0.40, "low"),
    (0.60, "medium"),
    (float("inf"), "high"),
)

# ── Calibrated risk band (D1_1-05) ───────────────────────────────────────────
# PLACEHOLDER cut points on `calibrated_combined_score`, which IS a probability
# estimate (0.5 = as likely fraud as not), so these are on a different scale
# from RISK_BAND_CUTS above and must not be compared with them. `risk_band`
# itself stays on combined_score (user decision, 2026-12-02); this is a second,
# separately named band. Internal only — never rendered. Same (upper bound
# exclusive, band name) form as RISK_BAND_CUTS.
CALIBRATED_RISK_BAND_CUTS: tuple[tuple[float, str], ...] = (
    (0.20, "low"),
    (0.50, "medium"),
    (float("inf"), "high"),
)

# ── Vote-code selection (D-20) ───────────────────────────────────────────────
# PLACEHOLDER: include rules in descending contribution order until their
# combined share of the total reaches this fraction.
VOTE_CODE_CUMULATIVE_SHARE = 0.50

# Contributions are OW's per-rule `w_i * x_i` (PROVISIONAL choice of voter:
# OW is the only voter whose score is a plain linear sum of rule terms).
VOTE_CODE_CONTRIBUTION_SOURCE = "OW"

# ── Provisional reason codes (D-22, L-9) ─────────────────────────────────────
# Added so that every clear carries a reason and a failed extraction is
# self-describing. Awaiting ratification by the reason-code register owner.
CODE_URL_DOMAIN_WHITELISTED = "URL_DOMAIN_WHITELISTED"   # CLEARED
CODE_NO_URL = "NO_URL"                                   # NO_URL
CODE_EXTRACTION_NOT_EVALUABLE = "EXTRACTION_NOT_EVALUABLE"  # extractor failed / null mode

PROVISIONAL_REASON_CODES = (
    CODE_URL_DOMAIN_WHITELISTED,
    CODE_NO_URL,
    CODE_EXTRACTION_NOT_EVALUABLE,
)

# ── User-facing link sentences (combination rules, D2_1i-23, D2_1i-26) ────────
# PROVISIONAL wording, awaiting product sign-off. The first and third are the
# strings in the Notion definition of done for "Combination rules (merge text
# verdict and URL verdict)"; the second is new (D2_1i-26: a curated blacklist
# hit is a confirmed report, a learned one is not). design2_1/combination.py
# decides which one, if any, a message gets.
USER_MSG_URL_RECOGNIZED = "This link is from a company we recognize."
USER_MSG_URL_REPORTED = "This link has been reported as a scam. Do not tap it."
USER_MSG_URL_UNVERIFIED = "We cannot verify this link. Do not tap it."


def _band(value: Optional[float], cuts) -> Optional[str]:
    if value is None:
        return None
    for upper, name in cuts:
        if value < upper:
            return name
    return cuts[-1][1]


def risk_band(combined_score: Optional[float]) -> Optional[str]:
    """PLACEHOLDER band for a combined score; None when there is no score."""
    return _band(combined_score, RISK_BAND_CUTS)


def calibrated_risk_band(calibrated_combined_score: Optional[float]) -> Optional[str]:
    """PLACEHOLDER band for the calibrated combined probability; None without calibrators (D1_1-05)."""
    return _band(calibrated_combined_score, CALIBRATED_RISK_BAND_CUTS)


def confidence(votes: Sequence[int], majority_vote: int) -> float:
    """
    PLACEHOLDER: share of the voters that agree with the majority vote
    (1.0 unanimous, 2/3 for a 2-1 split). Internal (D-17). Measured against
    the vote, not the final verdict, so an override does not make the
    voters look like they disagreed with themselves.
    """
    if not votes:
        return 0.0
    return sum(1 for v in votes if v == majority_vote) / len(votes)
