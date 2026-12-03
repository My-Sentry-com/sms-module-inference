"""
Calibrators: validation at load, version id, and application (D1_1-02, D1_1-03).

The training notebook (`mode1_2_production_notebook_hybridA_v3.ipynb`,
Section 13b) fits one calibrator per voter and one for their combination,
on the validation partition, and writes them into the bundle under
`calibrators` (Calibration Architecture C-08):

    {
      "go":       {"method": "platt", "coef": float, "intercept": float},
      "ow":       {"method": "platt", "coef": float, "intercept": float},
      "dt":       {"method": "platt", "coef": float, "intercept": float},
      "combined": {"method": "platt", "coef": float, "intercept": float},
      "fit_partition": "idx_val", "n": int, "n_positive": int,
      "voters_used": ["go", "ow", "dt"], "sklearn_version": str
    }

The isotonic form replaces `coef` / `intercept` with `x_thresholds` /
`y_thresholds`, applied with `np.interp`.

The runtime only applies these maps; it never fits anything (C-03 of the
calibration spec: no runtime training). This module checks the maps before
the first message is classified and fails closed on anything it cannot apply
correctly, because a wrong calibrator produces plausible-looking numbers that
nobody would notice:

* all four maps present (go, ow, dt, combined);
* `method` is "platt" or "isotonic";
* Platt: `coef` and `intercept` finite, and `coef > 0`. A negative or zero
  coefficient inverts or flattens the map, so a higher raw score would mean a
  lower probability (calibration spec §4 step 5);
* isotonic: equal-length threshold lists of at least 2 points, x
  non-decreasing, y non-decreasing and within [0, 1];
* `voters_used` is ["go", "ow", "dt"]. This runtime always scores three
  voters, so a combined map fitted on a two-voter mean (training ran without
  GO) would be applied to the wrong input.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Optional

import numpy as np

VOTERS = ("go", "ow", "dt")
MAPS = VOTERS + ("combined",)
METHODS = ("platt", "isotonic")
EXPECTED_VOTERS_USED = list(VOTERS)


class CalibratorError(ValueError):
    """The bundle's calibrators cannot be applied correctly by this runtime."""


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _check_map(name: str, spec: Any) -> None:
    if not isinstance(spec, Mapping):
        raise CalibratorError(f"calibrator {name!r} is {type(spec).__name__}, expected a dict")
    method = spec.get("method", "platt")
    if method not in METHODS:
        raise CalibratorError(f"calibrator {name!r}: unknown method {method!r}; expected one of {METHODS}")
    if method == "platt":
        coef, intercept = spec.get("coef"), spec.get("intercept")
        if not (_finite(coef) and _finite(intercept)):
            raise CalibratorError(f"calibrator {name!r}: Platt coef/intercept must be finite numbers, "
                                  f"got coef={coef!r}, intercept={intercept!r}")
        if float(coef) <= 0.0:
            raise CalibratorError(
                f"calibrator {name!r}: Platt coef {coef} <= 0. The map would rank a higher raw score "
                f"as LESS likely fraud. Investigate the fit (calibration spec §4 step 5); it is not applied.")
        return
    xs, ys = spec.get("x_thresholds"), spec.get("y_thresholds")
    if not (isinstance(xs, (list, tuple)) and isinstance(ys, (list, tuple))):
        raise CalibratorError(f"calibrator {name!r}: isotonic needs x_thresholds and y_thresholds lists")
    if len(xs) != len(ys) or len(xs) < 2:
        raise CalibratorError(f"calibrator {name!r}: isotonic thresholds must be equal-length lists of "
                              f">= 2 points, got {len(xs)} and {len(ys)}")
    if not all(_finite(v) for v in list(xs) + list(ys)):
        raise CalibratorError(f"calibrator {name!r}: isotonic thresholds must be finite numbers")
    if any(b < a for a, b in zip(xs, xs[1:])):
        raise CalibratorError(f"calibrator {name!r}: isotonic x_thresholds must be non-decreasing")
    if any(b < a for a, b in zip(ys, ys[1:])):
        raise CalibratorError(f"calibrator {name!r}: isotonic y_thresholds must be non-decreasing")
    if min(ys) < 0.0 or max(ys) > 1.0:
        raise CalibratorError(f"calibrator {name!r}: isotonic y_thresholds must lie in [0, 1]")


def validate(calibrators: Mapping[str, Any]) -> None:
    """Raise CalibratorError unless every map can be applied correctly (D1_1-02)."""
    if not isinstance(calibrators, Mapping):
        raise CalibratorError(f"calibrators is {type(calibrators).__name__}, expected a dict")
    missing = [m for m in MAPS if m not in calibrators]
    if missing:
        raise CalibratorError(f"calibrators missing map(s) {missing}; present: {sorted(calibrators)}")
    for m in MAPS:
        _check_map(m, calibrators[m])
    used = calibrators.get("voters_used", EXPECTED_VOTERS_USED)
    if list(used) != EXPECTED_VOTERS_USED:
        raise CalibratorError(
            f"calibrators were fitted with voters_used={list(used)}; this runtime always scores "
            f"{EXPECTED_VOTERS_USED}, so the combined map would be applied to a different mean.")


def version(calibrators: Mapping[str, Any]) -> str:
    """
    D1_1-03: first 16 hex digits of sha256 over the canonical JSON of the whole
    `calibrators` dict (sorted keys, no whitespace). Key order does not change it;
    any change to a coefficient, threshold or fit metadata does.
    """
    canonical = json.dumps(calibrators, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def describe(calibrators: Optional[Mapping[str, Any]]) -> dict:
    """Manifest block: version plus the fit metadata the notebook recorded, never re-derived."""
    if not calibrators:
        return {"present": False, "calibration_version": None}
    meta_keys = ("fit_partition", "n", "n_positive", "voters_used", "sklearn_version",
                 "method", "monotone", "created_at", "extractor")
    return {
        "present": True,
        "calibration_version": version(calibrators),
        "methods": {m: calibrators[m].get("method", "platt") for m in MAPS},
        **{k: calibrators[k] for k in meta_keys if k in calibrators},
    }


def label(calibrators: Optional[Mapping[str, Any]]) -> Optional[str]:
    """`calibration_label` on every record (D1_1-04); None when the bundle has no calibrators."""
    if not calibrators:
        return None
    method = calibrators["combined"].get("method", "platt")
    partition = calibrators.get("fit_partition", "unknown partition")
    return f"calibrated probability of fraud ({method}, fitted on {partition})"


def apply(spec: Mapping[str, Any], x: float) -> float:
    """
    One map applied to one raw value. Identical arithmetic to the v3 training
    notebook's `_cal_apply` (Section 13b); tests/test_calibration.py holds them equal.
    """
    method = spec.get("method", "platt")
    if method == "platt":
        z = float(spec["coef"]) * float(x) + float(spec["intercept"])
        return float(1.0 / (1.0 + np.exp(-z)))
    if method == "isotonic":
        return float(np.interp(float(x), spec["x_thresholds"], spec["y_thresholds"]))
    raise CalibratorError(f"unknown calibrator method {method!r}")


def apply_all(calibrators: Mapping[str, Any], g: float, s: float, p: float) -> dict:
    """Per-voter calibrated values and the combined map over their mean (C-04)."""
    per_voter = {"go": apply(calibrators["go"], g),
                 "ow": apply(calibrators["ow"], s),
                 "dt": apply(calibrators["dt"], p)}
    mean_cal = float(np.mean([per_voter[v] for v in VOTERS]))
    return {**per_voter, "combined": apply(calibrators["combined"], mean_cal)}
