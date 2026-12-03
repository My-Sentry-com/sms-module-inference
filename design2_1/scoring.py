"""
The three voters, the majority vote, and the scores (§B.6, cells 38/43/50/67).

GO   s = x · softmax(w)              (float32, as the torch forward pass)
     g = sigmoid(10 · (s − t_go))    the notebook's `aggregate_fraud_score`
     vote = g > t_go                 NOTEBOOK PARITY — see below
OW   s = rc @ w                      (float32 weights, as FraudRules builds them)
     vote = s > t_ow                 strict, as FraudRules.predict
DT   vote = predict(x), p = predict_proba(x)[:, 1]

KNOWN DEFECT, KEPT FOR PARITY: cell 43 thresholds GO twice — the forward pass
already returns a sigmoid centred on t, and that output is then compared to t
again. The effective cut is s > t + logit(t)/10 (≈ 0.216 for t = 0.3003), not
the s > t the class docstring describes. Every recorded GO and ensemble figure
came from this behaviour, so the runtime reproduces it and flags it.

Scores carried on every record:

* `average_fraud_score` = mean(g, s_ow) — cell 67's figure, kept for parity.
  It averages a sigmoid output with a linear sum and excludes DT.
* `dt_fraud_probability` = p — a leaf frequency, poorly calibrated at depth 3.
* `combined_score` = mean(n(g, t_go), n(s_ow, t_ow), n(p, 0.5)), where n()
  rescales each voter so its own cut sits at 0.5. n(x, t) > 0.5 exactly when
  that voter votes fraud. THRESHOLD-NORMALISED, UNCALIBRATED: a comparable
  margin, not a probability, built only from parameters in the bundle.
  It can disagree with the majority vote (one strong fraud voter, two weak
  benign ones); the verdict is always the vote, and `score_vote_agree`
  records whether they agree.
* `calibrated_*` — Design 1_1 (D1_1-04): only when the bundle carries fitted
  calibrators (Calibration Architecture C-02…C-04). Each voter's RAW output
  (g, s_ow, p — not its vote) goes through its own map; the combined value
  is a fourth map applied to the mean of the three calibrated values,
  because a mean of correlated calibrated probabilities is not itself
  calibrated. These are probability estimates fitted on the validation
  partition, valid only for the models and extractor they were fitted with.
  They are reported beside the vote and `combined_score`, never instead of
  them: the verdict is still the vote or the override.
  `calibrated_vote_agree` records whether the calibrated combined value
  (> 0.5) points the same way as the majority vote; unlike `combined_score`
  it is not anchored to the voters' thresholds, so it can disagree more often.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from . import calibration

SCORE_LABEL = "threshold-normalised, uncalibrated"
DT_CUT = 0.5


def _sigmoid32(z: np.float32) -> np.float32:
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-z, dtype=np.float32))


def go_score(x: np.ndarray, weights_raw: np.ndarray, threshold: float) -> float:
    """DifferentiableFraudDetector.forward for one row, in float32."""
    w = weights_raw.astype(np.float32)
    e = np.exp(w - w.max(), dtype=np.float32)
    norm_weights = e / e.sum(dtype=np.float32)
    s = (x.astype(np.float32) * norm_weights).sum(dtype=np.float32)
    g = _sigmoid32(np.float32(10.0) * (s - np.float32(threshold)))
    return float(g)


def go_vote(g: float, threshold: float) -> int:
    """Cell 43: `go_scores > learned_threshold_go` — the double threshold (parity)."""
    return int(g > threshold)


def ow_score(rc: np.ndarray, weights_array: np.ndarray) -> float:
    """FraudRules.score for one row."""
    return float(rc.astype(np.float32) @ weights_array.astype(np.float32))


def ow_vote(s: float, threshold: float) -> int:
    """Cell 50: `int(score > LEARNED_THRESHOLD)`."""
    return int(s > threshold)


def dt_decision_path(model, x_row: np.ndarray, feature_names: list) -> list:
    """
    Cell 67's `_dt_decision_path`, verbatim. 'right' = value > threshold
    (fraud-leaning branch); 'left' = value <= threshold.
    """
    tree     = model.tree_
    node     = 0
    path     = []
    depth    = 0
    while tree.children_left[node] != tree.children_right[node]:
        feat_idx  = tree.feature[node]
        threshold = float(tree.threshold[node])
        value     = float(x_row[feat_idx])
        direction = "right" if value > threshold else "left"
        path.append({
            "depth":     depth,
            "feature":   feature_names[feat_idx],
            "threshold": round(threshold, 4),
            "direction": direction,
        })
        node  = tree.children_right[node] if direction == "right" else tree.children_left[node]
        depth += 1
    return path


def majority(votes: list[int]) -> int:
    """Cell 67: `spam_votes > len(votes) / 2` — strict, so a 1-1 tie is HAM."""
    return int(sum(votes) > len(votes) / 2)


def identify_dissenter(go_pred: str, ow_pred: str, dt_pred: str, majority_lbl: str) -> Optional[str]:
    """Cell 67's `_identify_dissenter`: the single dissenting voter, or None if unanimous."""
    if go_pred != majority_lbl: return "GO"
    if ow_pred != majority_lbl: return "OW"
    if dt_pred != majority_lbl: return "DT"
    return None


def to_output_label(vote: Optional[int]) -> Optional[str]:
    """Cell 67's `_to_output_label`: SPAM -> 'fraud', HAM -> 'benign'."""
    if vote is None:
        return None
    return "fraud" if vote == 1 else "benign"


def normalise(x: float, t: float) -> float:
    """
    Rescale a voter's raw output so its own cut sits at 0.5:
        x <= t : 0.5 * x / t
        x >  t : 0.5 + 0.5 * (x - t) / (1 - t)
    clamped to [0, 1] (only reachable if a future bundle's OW weights do not
    sum to <= 1). Because every vote is a strict `>`, n(x, t) > 0.5 iff vote.
    Just above t the arithmetic can round back to exactly 0.5, so the upper
    branch is floored at the next float above 0.5 to keep that guarantee.
    """
    if not 0.0 < t < 1.0:
        raise ValueError(f"threshold {t} outside (0, 1); cannot normalise")
    if x <= t:
        return max(0.0, 0.5 * x / t)
    return min(1.0, max(float(np.nextafter(0.5, 1.0)), 0.5 + 0.5 * (x - t) / (1.0 - t)))


# Kept under design 1's name so the parity tests read the same in both designs.
_apply_calibrator = calibration.apply


@dataclass(frozen=True)
class Scores:
    go_g: float
    go_vote: int
    ow_s: float
    ow_vote: int
    dt_p: float
    dt_vote: int
    dt_path: list
    majority_vote: int
    average_fraud_score: float
    combined_score: float
    calibrated: Optional[dict]

    @property
    def votes(self) -> list[int]:
        return [self.go_vote, self.ow_vote, self.dt_vote]

    @property
    def score_vote_agree(self) -> bool:
        return (self.combined_score > 0.5) == bool(self.majority_vote)

    @property
    def calibrated_combined(self) -> Optional[float]:
        return (self.calibrated or {}).get("combined")

    @property
    def calibrated_vote_agree(self) -> Optional[bool]:
        """D1_1-04: None without calibrators, else (calibrated combined > 0.5) == majority vote."""
        c = self.calibrated_combined
        return None if c is None else (c > 0.5) == bool(self.majority_vote)

    def as_record(self, override_fired: bool) -> dict[str, Any]:
        unanimous = len(set(self.votes)) == 1
        # Cell 67: dissenting_voter is always None when an override fires.
        dissenting = None if (override_fired or unanimous) else identify_dissenter(
            *(to_output_label(v) for v in self.votes), to_output_label(self.majority_vote))
        cal = self.calibrated or {}
        return {
            "go":  {"score": self.go_g, "vote": to_output_label(self.go_vote),
                    "calibrated": cal.get("go")},
            "ow":  {"score": self.ow_s, "vote": to_output_label(self.ow_vote),
                    "calibrated": cal.get("ow")},
            "dt":  {"probability": self.dt_p, "vote": to_output_label(self.dt_vote),
                    "calibrated": cal.get("dt"),
                    "decision_path": self.dt_path, "leaf_depth": len(self.dt_path)},
            "majority": to_output_label(self.majority_vote),
            "unanimous": unanimous,
            "dissenting_voter": dissenting,
        }


def score_all(x: np.ndarray, rc: np.ndarray, bundle) -> Scores:
    g = go_score(x, bundle.go_weights_raw, bundle.go_threshold)
    gv = go_vote(g, bundle.go_threshold)
    s = ow_score(rc, bundle.ow_weights_array)
    ov = ow_vote(s, bundle.ow_threshold)
    xr = x.reshape(1, -1)
    dv = int(bundle.dt.predict(xr)[0])
    p = float(bundle.dt.predict_proba(xr)[0, 1])
    path = dt_decision_path(bundle.dt, x, list(bundle.rule_names))
    mv = majority([gv, ov, dv])
    combined = float(np.mean([normalise(g, bundle.go_threshold),
                              normalise(s, bundle.ow_threshold),
                              normalise(p, DT_CUT)]))
    # Validated at load (calibration.validate), so all four maps are present here.
    calibrated = calibration.apply_all(bundle.calibrators, g, s, p) if bundle.calibrators else None
    return Scores(
        go_g=g, go_vote=gv, ow_s=s, ow_vote=ov, dt_p=p, dt_vote=dv, dt_path=path,
        majority_vote=mv,
        # Cell 67 averages the 6-dp values go_results/ow_results stored, then rounds.
        average_fraud_score=round(float(np.mean([round(g, 6), round(s, 6)])), 6),
        combined_score=combined,
        calibrated=calibrated,
    )
