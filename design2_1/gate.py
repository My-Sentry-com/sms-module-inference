"""
Override gate (§5, §B.7) — the logic of notebook cell 67.

    OVR#1  url_hard_override       branch on the FLAG, not url_verdict_code
    OVR#2  entity_domain_mismatch
    OVR#3  ovr_contact_denylist
    OVR#4  senderid_r3_score > 0   THE DECIDING VALUE; arms 4a/4b/4c are counters

No arm reads an LLM-derived field. When any arm fires the verdict is fraud,
`score` is null (the voters did not decide) and the ensemble's value is kept
as `shadow_score` (D-16). `override_reason` reproduces cell 67's strings so
records stay comparable with output_1b.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from . import _paths  # noqa: F401

import senderid_verdict

DETERMINISTIC_OVERRIDE = "deterministic_override"
ENSEMBLE_VOTE = "ensemble_vote"
NOT_CHECKED = "not_checked"


@dataclass(frozen=True)
class GateResult:
    fired: bool
    arms: dict
    override_reason: list

    @property
    def decision_path(self) -> str:
        return DETERMINISTIC_OVERRIDE if self.fired else ENSEMBLE_VOTE


def evaluate(url_result: Mapping[str, Any], sid_result: Mapping[str, Any]) -> GateResult:
    sid_arms = senderid_verdict.overrides_fired(sid_result)
    ovr1 = bool(url_result.get("url_hard_override", False))
    ovr2 = bool(url_result.get("entity_domain_mismatch", False))
    ovr3 = bool(sid_result.get("ovr_contact_denylist", False))
    ovr4 = float(sid_result.get("senderid_r3_score", 0.0) or 0.0) > 0.0

    arms = {
        "OVR1_url_hard_override": ovr1,
        "OVR2_entity_domain_mismatch": ovr2,
        "OVR3_body_contact_denylist": ovr3,
        "OVR4_senderid": ovr4,
        "OVR4a_brand_domain_mismatch": sid_arms["OVR4a_brand_domain_mismatch"],
        "OVR4b_sender_brand_multiplicity": sid_arms["OVR4b_sender_brand_multiplicity"],
        "OVR4c_sender_denylist_hit": sid_arms["OVR4c_sender_denylist_hit"],
        "OVR4_suppressed_by_placeholder": sid_arms["OVR4_suppressed_by_placeholder"],
    }
    fired = ovr1 or ovr2 or ovr3 or ovr4

    reasons: list[str] = []
    if fired:
        if ovr1:
            reasons.append("url_hard_override")
        if ovr2:
            reasons.append("entity_domain_mismatch")
        if ovr3:
            reasons.append("ovr_contact_denylist")
        if ovr4:
            paths = []
            if arms["OVR4a_brand_domain_mismatch"]:
                paths.append("ovr_senderid_brand_domain_mismatch")
            if arms["OVR4b_sender_brand_multiplicity"]:
                paths.append("ovr_senderid_brand_multiplicity")
            if arms["OVR4c_sender_denylist_hit"]:
                paths.append("ovr_senderid_denylist_hit")
            reasons.extend(paths or ["ovr_senderid_unattributed"])
    return GateResult(fired=fired, arms=arms, override_reason=reasons)
