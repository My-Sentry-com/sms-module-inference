"""
Rule binarisation — ported VERBATIM from notebook cells 12 and 34 (§4).

Two feature paths exist in the notebook and both are kept, because they are
not identical and every recorded figure came from them as they are:

* `get_rule_outputs(row)` — feeds GO and DT (cell 35 builds X from it).
* `FraudRules` static rules via `rule_contributions(row)` — feeds OW only
  (cell 34's `extract_rule_contributions`, which OW calls in cell 45).

KNOWN DIVERGENCE, PORTED AS-IS: for R1 and R7-R10 the OW path tests
`str(v).strip().lower() in NULL_VALUES`, while `get_rule_outputs` tests the
case-sensitive `_clean(v) in EMPTY`. An extraction value such as "NONE" or
"Null" therefore scores 1.0 for GO/DT and 0.0 for OW. R2, R5 and R6 lowercase
on both paths; R3 and R4 use `_clean` on both. Fixing this would change
verdicts relative to the notebook, so it is recorded, not fixed.

The substring matching is also verbatim: "now" matches "know", "won" matches
"wonderful". Port the code, not the docstrings (cell 34's still describe 11
rules).

Columns resolve by NAME through `RULE_FIELD_MAP` (D-04) — never by zipping the
bundle manifest's `column_ordering` and `feature_columns`, which are permuted
at indices 0-3.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

# ── Cell 12 constants ────────────────────────────────────────────────────────
FEATURE_COLS = [
    "phishing_keywords",
    "urgent_or_threatening_language",
    "suspicious_sender_ids",
    "suspicious_links_or_urls",
    "suspicious_financial_language",
    "emotional_or_manipulative_language",
    "spammy_phrases_and_punctuation",
    "unverifiable_contact_information",
    "unusual_sender_behavior",
    "red_flags_in_timestamp_and_location_data",
]

RULE_NAMES = [
    "keywordrule",      # R1  — LLM: phishing_keywords
    "urgencyrule",      # R2  — LLM: urgent_or_threatening_language
    "senderrule",       # R3  — LLM: suspicious_sender_ids
    "linksrule",        # R4  — LLM: suspicious_links_or_urls
    "financialrule",    # R5  — LLM: suspicious_financial_language
    "emotionalrule",    # R6  — LLM: emotional_or_manipulative_language
    "spammyrule",       # R7  — LLM: spammy_phrases_and_punctuation
    "contactrule",      # R8  — LLM: unverifiable_contact_information
    "behaviourrule",    # R9  — LLM: unusual_sender_behavior
    "timestamprule",    # R10 — LLM: red_flags_in_timestamp_and_location_data
]

# Explicit rule -> source field map (D-04). Correct by construction; the
# manifest's parallel arrays are not.
RULE_FIELD_MAP = {
    "keywordrule":   "phishing_keywords",
    "urgencyrule":   "urgent_or_threatening_language",
    "senderrule":    "suspicious_sender_ids",
    "linksrule":     "suspicious_links_or_urls",
    "financialrule": "suspicious_financial_language",
    "emotionalrule": "emotional_or_manipulative_language",
    "spammyrule":    "spammy_phrases_and_punctuation",
    "contactrule":   "unverifiable_contact_information",
    "behaviourrule": "unusual_sender_behavior",
    "timestamprule": "red_flags_in_timestamp_and_location_data",
}

NULL_VALUES = {"", "0", "null", "N/A", "none", "nan", "None", "NULL", "n/a"}
EMPTY = NULL_VALUES


def _clean(val) -> str:
    """Coerce to string and strip whitespace."""
    return "" if val is None else str(val).strip()


def row_from_extraction(extraction: Mapping) -> dict:
    """
    The `<field>_raw` columns cell 32 writes: the raw LLM value per feature,
    "0" when the field is absent. The rule functions read these.
    """
    return {f"{col}_raw": extraction.get(col, "0") for col in FEATURE_COLS}


# ── Cell 34: get_rule_outputs (GO and DT path) ───────────────────────────────

def get_rule_outputs(row) -> list:
    """Apply all 10 symbolic rules to one row. Order matches RULE_NAMES exactly."""
    # R1 keywordrule — presence of phishing keywords
    kw_val = 0.0 if _clean(row.get("phishing_keywords_raw", row.get("phishing_keywords", "0"))) in EMPTY else 1.0

    # R2 urgencyrule — graduated urgency scoring
    urgent_words = [
        "urgent", "hurry", "quick", "fast", "now", "immediately",
        "last", "respond", "final", "final warning", "emergency",
        "crazy", "limited", "limited time", "act now", "expires",
    ]
    urg_text = _clean(row.get("urgent_or_threatening_language_raw", row.get("urgent_or_threatening_language", "0"))).lower()
    if urg_text in EMPTY:
        urgency_val = 0.0
    else:
        cnt = sum(1 for w in urgent_words if w in urg_text)
        urgency_val = 1.0 if cnt >= 3 else (0.8 if cnt >= 2 else (0.5 if cnt >= 1 else 0.0))

    # R3 senderrule — LLM-extracted suspicious_sender_ids (Path B)
    sender_val = 0.0 if _clean(row.get("suspicious_sender_ids_raw",
                                       row.get("suspicious_sender_ids", "0"))) in EMPTY else 1.0

    # R4 linksrule — LLM-extracted suspicious_links_or_urls (Path B)
    links_val = 0.0 if _clean(row.get("suspicious_links_or_urls_raw",
                                      row.get("suspicious_links_or_urls", "0"))) in EMPTY else 1.0

    # R5 financialrule — suspicious financial language
    fin_kw   = ["prize", "jackpot", "winner", "won", "cash", "pounds", "$", "£", "reward", "claim"]
    fin_text = _clean(row.get("suspicious_financial_language_raw", row.get("suspicious_financial_language", "0"))).lower()
    if fin_text in EMPTY:
        financial_val = 0.0
    else:
        financial_val = 1.0 if any(k in fin_text for k in fin_kw) else 0.0

    # R6 emotionalrule — emotional / manipulative language
    emo_kw   = ["congratulations", "won", "lucky", "selected", "exclusive", "special"]
    emo_text = _clean(row.get("emotional_or_manipulative_language_raw", row.get("emotional_or_manipulative_language", "0"))).lower()
    if emo_text in EMPTY:
        emotional_val = 0.0
    else:
        emotional_val = 1.0 if any(k in emo_text for k in emo_kw) else 0.0

    # R7 spammyrule — spammy phrases and punctuation
    spammy_val = 0.0 if _clean(row.get("spammy_phrases_and_punctuation_raw", row.get("spammy_phrases_and_punctuation", "0"))) in EMPTY else 1.0

    # R8 contactrule — unverifiable contact information
    contact_val = 0.0 if _clean(row.get("unverifiable_contact_information_raw", row.get("unverifiable_contact_information", "0"))) in EMPTY else 1.0

    # R9 behaviourrule — unusual sender behaviour
    behaviour_val = 0.0 if _clean(row.get("unusual_sender_behavior_raw", row.get("unusual_sender_behavior", "0"))) in EMPTY else 1.0

    # R10 timestamprule — red flags in timestamp / location data
    timestamp_val = 0.0 if _clean(row.get("red_flags_in_timestamp_and_location_data_raw", row.get("red_flags_in_timestamp_and_location_data", "0"))) in EMPTY else 1.0

    return [kw_val, urgency_val, sender_val, links_val, financial_val,
            emotional_val, spammy_val, contact_val, behaviour_val, timestamp_val]


# ── Cell 34: FraudRules (OW path) ────────────────────────────────────────────

class FraudRules:
    """
    OW scoring engine, ported from cell 34. Weights are accepted as a named
    dict (D-04) and laid out in RULE_NAMES order as float32, exactly as the
    notebook's constructor does.
    """

    RULE_NAMES = RULE_NAMES

    def __init__(self, weights_input, threshold: float):
        if isinstance(weights_input, dict):
            self.weights_dict  = weights_input
            self.weights_array = np.array(
                [weights_input[k] for k in RULE_NAMES], dtype=np.float32
            )
        elif isinstance(weights_input, np.ndarray):
            assert len(weights_input) == len(RULE_NAMES), \
                f"weights array must have {len(RULE_NAMES)} elements (Path B)"
            self.weights_array = weights_input.astype(np.float32)
            self.weights_dict  = dict(zip(RULE_NAMES, weights_input.tolist()))
        else:
            raise TypeError("weights_input must be a dict or np.ndarray")
        self.threshold = float(threshold)

    @staticmethod
    def rule_presence_of_keywords(value: str) -> float:
        return 0.0 if str(value).strip().lower() in NULL_VALUES else 1.0

    @staticmethod
    def rule_urgent_language(value: str) -> float:
        """Graduated urgency scoring (0.0 / 0.5 / 0.8 / 1.0)."""
        text = str(value).strip().lower()
        if text in NULL_VALUES:
            return 0.0
        urgent_words = [
            "urgent", "hurry", "quick", "fast", "now", "immediately",
            "last", "respond", "final", "final warning", "emergency",
            "crazy", "limited", "limited time", "act now", "expires",
        ]
        count = sum(1 for w in urgent_words if w in text)
        if count >= 3: return 1.0
        if count >= 2: return 0.8
        if count >= 1: return 0.5
        return 0.0

    @staticmethod
    def rule_suspicious_sender(sender_text) -> float:
        return 0.0 if _clean(sender_text) in EMPTY else 1.0

    @staticmethod
    def rule_links(links_text) -> float:
        return 0.0 if _clean(links_text) in EMPTY else 1.0

    @staticmethod
    def rule_suspicious_financial(value: str) -> float:
        text = str(value).strip().lower()
        if text in NULL_VALUES:
            return 0.0
        keywords = ["prize", "jackpot", "winner", "won", "cash", "pounds", "$", "£", "reward", "claim"]
        return 1.0 if any(k in text for k in keywords) else 0.0

    @staticmethod
    def rule_emotional_manipulative(value: str) -> float:
        text = str(value).strip().lower()
        if text in NULL_VALUES:
            return 0.0
        keywords = ["congratulations", "won", "lucky", "selected", "exclusive", "special"]
        return 1.0 if any(k in text for k in keywords) else 0.0

    @staticmethod
    def rule_spammy_phrases(value: str) -> float:
        return 0.0 if str(value).strip().lower() in NULL_VALUES else 1.0

    @staticmethod
    def rule_unverifiable_contact(value: str) -> float:
        return 0.0 if str(value).strip().lower() in NULL_VALUES else 1.0

    @staticmethod
    def rule_unusual_behaviour(value: str) -> float:
        return 0.0 if str(value).strip().lower() in NULL_VALUES else 1.0

    @staticmethod
    def rule_timestamp_location(value: str) -> float:
        return 0.0 if str(value).strip().lower() in NULL_VALUES else 1.0

    def score(self, rule_contributions: np.ndarray) -> np.ndarray:
        """Fraud scores for a batch: rule_contributions @ weights_array."""
        return rule_contributions @ self.weights_array

    def predict(self, rule_contributions: np.ndarray) -> np.ndarray:
        """Binary predictions (1=SPAM, 0=HAM) using strict > threshold."""
        return (self.score(rule_contributions) > self.threshold).astype(int)


def rule_contributions(row) -> np.ndarray:
    """One-row form of cell 34's `extract_rule_contributions` loop body (OW path)."""
    out = np.zeros(len(RULE_NAMES), dtype=np.float32)
    out[0] = FraudRules.rule_presence_of_keywords(
        row.get("phishing_keywords_raw", row.get("phishing_keywords", "0")))
    out[1] = FraudRules.rule_urgent_language(
        row.get("urgent_or_threatening_language_raw", row.get("urgent_or_threatening_language", "0")))
    out[2] = FraudRules.rule_suspicious_sender(
        row.get("suspicious_sender_ids_raw", row.get("suspicious_sender_ids", "0")))
    out[3] = FraudRules.rule_links(
        row.get("suspicious_links_or_urls_raw", row.get("suspicious_links_or_urls", "0")))
    out[4] = FraudRules.rule_suspicious_financial(
        row.get("suspicious_financial_language_raw", row.get("suspicious_financial_language", "0")))
    out[5] = FraudRules.rule_emotional_manipulative(
        row.get("emotional_or_manipulative_language_raw", row.get("emotional_or_manipulative_language", "0")))
    out[6] = FraudRules.rule_spammy_phrases(
        row.get("spammy_phrases_and_punctuation_raw", row.get("spammy_phrases_and_punctuation", "0")))
    out[7] = FraudRules.rule_unverifiable_contact(
        row.get("unverifiable_contact_information_raw", row.get("unverifiable_contact_information", "0")))
    out[8] = FraudRules.rule_unusual_behaviour(
        row.get("unusual_sender_behavior_raw", row.get("unusual_sender_behavior", "0")))
    out[9] = FraudRules.rule_timestamp_location(
        row.get("red_flags_in_timestamp_and_location_data_raw", row.get("red_flags_in_timestamp_and_location_data", "0")))
    return out


def assemble(values_by_rule: Mapping[str, float], rule_names: Sequence[str],
             expected_width: int) -> np.ndarray:
    """
    Lay rule values out in the bundle's rule order, by name. Fails closed if
    the width disagrees with the loaded weight vector — necessary but not
    sufficient (D-03), which is why assembly is by name in the first place.
    """
    vec = np.array([values_by_rule[name] for name in rule_names], dtype=np.float32)
    if vec.shape[0] != expected_width:
        raise ValueError(f"assembled matrix width {vec.shape[0]} != loaded weight width {expected_width}")
    return vec


def build_feature_vectors(extraction: Mapping, rule_names: Sequence[str],
                          expected_width: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (x for GO/DT, rc for OW), each float32 in bundle rule order."""
    row = row_from_extraction(extraction)
    x_by_rule = dict(zip(RULE_NAMES, get_rule_outputs(row)))
    rc_by_rule = dict(zip(RULE_NAMES, rule_contributions(row).tolist()))
    return (assemble(x_by_rule, rule_names, expected_width),
            assemble(rc_by_rule, rule_names, expected_width))
