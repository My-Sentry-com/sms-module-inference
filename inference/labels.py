"""
LabelMapping — how a dataset's ground-truth labels meet the classifier's verdicts (D2_1i-13).

THE PROBLEM. The dataset and the classifier use different words for the same thing:

    source                         fraud                         not fraud
    ─────────────────────────────  ────────────────────────────  ─────────────────────────
    hybrid_sms_dataset.csv label   SPAM                          HAM
    classifier `verdict`           fraud                         benign
    other datasets might use       1, fraud, smishing, scam      0, ham, legit

THE RULE. Every raw label is mapped to one of three outcomes:

    FRAUD  (1)  the value is in FRAUD_LABELS   — default {"SPAM", "fraud", "1"}
    BENIGN (0)  the value is in BENIGN_LABELS  — default {"HAM", "benign", "0"}
    None        empty, missing, or in neither set -> the row is UNLABELLED

  * Matching ignores case and surrounding spaces: " spam ", "Spam" and "SPAM" are all fraud.
  * The two sets must not overlap (checked at construction): a value cannot mean both.
  * An UNLABELLED row is still classified, but it is left out of every classification
    metric and counted in metrics.coverage, with its distinct raw values listed, so nothing
    disappears silently. Add a value to one of the sets to include such rows.

WHY FRAUD IS THE POSITIVE CLASS. Precision, recall and F1 are defined around a positive
class. With fraud positive they answer the questions that matter: "of the messages flagged,
how many were fraud?" (precision) and "of the fraud, how much was caught?" (recall).

The classifier's side is fixed by the response contract: `verdict` is "fraud", "benign" or
null (not checked, or no verdict). verdict_to_int() maps it the same way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

FRAUD = 1
BENIGN = 0


def _norm(value: Any) -> str:
    """The comparison form of a label: text, surrounding spaces removed, case-folded."""
    return str(value).strip().casefold()


@dataclass(frozen=True)
class LabelMapping:
    fraud_labels: tuple = ("SPAM", "fraud", "1")
    benign_labels: tuple = ("HAM", "benign", "0")

    def __post_init__(self) -> None:
        fraud = {_norm(v) for v in self.fraud_labels}
        benign = {_norm(v) for v in self.benign_labels}
        if not fraud or not benign:
            raise ValueError("FRAUD_LABELS and BENIGN_LABELS must each hold at least one value")
        if "" in fraud or "" in benign:
            raise ValueError("an empty string cannot be a label value: empty means unlabelled")
        overlap = fraud & benign
        if overlap:
            raise ValueError(f"FRAUD_LABELS and BENIGN_LABELS overlap on {sorted(overlap)}: "
                             f"a label value cannot mean both fraud and benign")
        # Pre-normalised lookups, stored on the frozen instance.
        object.__setattr__(self, "_fraud", frozenset(fraud))
        object.__setattr__(self, "_benign", frozenset(benign))

    def map(self, raw: Any) -> Optional[int]:
        """FRAUD (1), BENIGN (0), or None for empty / missing / unknown (the row is unlabelled)."""
        if raw is None:
            return None
        key = _norm(raw)
        if not key:
            return None
        if key in self._fraud:
            return FRAUD
        if key in self._benign:
            return BENIGN
        return None

    def describe(self) -> dict:
        """For run_config.json and metrics.json: the mapping exactly as applied."""
        return {"fraud_labels": list(self.fraud_labels), "benign_labels": list(self.benign_labels),
                "positive_class": "fraud", "matching": "case-insensitive, surrounding spaces ignored",
                "unmapped": "unlabelled: classified, excluded from metrics, counted in coverage"}


def verdict_to_int(verdict: Any) -> Optional[int]:
    """The classifier's verdict on the same scale: 'fraud' -> 1, 'benign' -> 0, anything else -> None."""
    if verdict == "fraud":
        return FRAUD
    if verdict == "benign":
        return BENIGN
    return None


def label_name(value: Optional[int]) -> Optional[str]:
    """1 -> 'fraud', 0 -> 'benign', None -> None (for predictions.csv)."""
    return None if value is None else ("fraud" if value == FRAUD else "benign")
