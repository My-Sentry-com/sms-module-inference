"""
Design 1_1 calibration: load-time validation, version id, notebook parity, and the record.

Uses synthetic calibrators, so every calibrated value can be checked against a known map, on top of
the real GO/OW/DT of the calibrated bundle (conftest.BUNDLE); the "plain" side of each comparison is
that bundle with its calibrators removed. The parity test reads the v3 notebook's own Section 13b
helpers, so the runtime and the notebook cannot drift apart unnoticed.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
from pathlib import Path

import numpy as np
import pytest

from design2_1 import calibration, placeholders, scoring
from design2_1.bundle import UnsupportedBundle, load_bundle
from design2_1.classifier import RECORD_KEYS, Classifier
from notebook_src import CALIBRATION_CELL, load

PLATT = {"method": "platt", "coef": 6.0, "intercept": -3.0}
ISO = {"method": "isotonic", "x_thresholds": [0.0, 0.5, 1.0], "y_thresholds": [0.05, 0.4, 0.9]}
GOOD = {"go": dict(PLATT), "ow": {"method": "platt", "coef": 9.0, "intercept": -1.5},
        "dt": dict(ISO), "combined": {"method": "platt", "coef": 5.0, "intercept": -2.5},
        "fit_partition": "idx_val", "n": 995, "n_positive": 271,
        "voters_used": ["go", "ow", "dt"], "sklearn_version": "1.5.1"}

NEW_KEYS = ("calibrated_score", "calibrated_shadow_score", "calibration_label",
            "calibrated_vote_agree", "calibrated_risk_band", "calibration_version")


# ── validation (D1_1-02) ─────────────────────────────────────────────────────

def test_valid_calibrators_pass():
    calibration.validate(GOOD)


@pytest.mark.parametrize("mutate, match", [
    (lambda c: c.pop("combined"), "missing map"),
    (lambda c: c["go"].update(method="beta"), "unknown method"),
    (lambda c: c["ow"].update(coef=-2.0), "coef"),
    (lambda c: c["ow"].update(coef=0.0), "coef"),
    (lambda c: c["go"].update(intercept=float("nan")), "finite"),
    (lambda c: c["dt"].update(x_thresholds=[0.0, 1.0]), "equal-length"),
    (lambda c: c["dt"].update(x_thresholds=[0.0, 0.7, 0.5]), "x_thresholds must be non-decreasing"),
    (lambda c: c["dt"].update(y_thresholds=[0.5, 0.4, 0.9]), "y_thresholds must be non-decreasing"),
    (lambda c: c["dt"].update(y_thresholds=[0.0, 0.4, 1.2]), r"\[0, 1\]"),
    (lambda c: c.update(voters_used=["ow", "dt"]), "voters_used"),
])
def test_invalid_calibrators_fail_closed(mutate, match):
    bad = copy.deepcopy(GOOD)
    mutate(bad)
    with pytest.raises(calibration.CalibratorError, match=match):
        calibration.validate(bad)


# ── version id (D1_1-03) ─────────────────────────────────────────────────────

def test_version_ignores_key_order_and_tracks_any_change():
    reordered = dict(reversed(list(copy.deepcopy(GOOD).items())))
    assert calibration.version(reordered) == calibration.version(GOOD)
    assert len(calibration.version(GOOD)) == 16
    changed = copy.deepcopy(GOOD)
    changed["go"]["coef"] = 6.0000001
    assert calibration.version(changed) != calibration.version(GOOD)
    meta = copy.deepcopy(GOOD)
    meta["n"] = 996
    assert calibration.version(meta) != calibration.version(GOOD)


# ── parity with the v3 training notebook's Section 13b (D1_1-09) ─────────────

@pytest.fixture(scope="module")
def nb13b():
    return load(CALIBRATION_CELL, ["_cal_normalise", "_cal_apply"], namespace={"np": np})


def test_apply_matches_notebook(nb13b):
    xs = np.concatenate([np.linspace(-0.2, 1.2, 141), [0.1617323089815476, 0.3003450930118561]])
    for spec, x in itertools.product([PLATT, GOOD["ow"], GOOD["combined"], ISO], xs):
        assert calibration.apply(spec, float(x)) == pytest.approx(nb13b["_cal_apply"](spec, float(x)), abs=1e-12)


def test_normalise_matches_notebook(nb13b):
    for t in (0.1617323089815476, 0.3003450930118561, 0.5):
        for x in np.linspace(0.0, 1.0, 201):
            assert scoring.normalise(float(x), t) == pytest.approx(nb13b["_cal_normalise"](float(x), t), abs=1e-12)


# ── load (D1_1-01) — the real bundle without its calibrators (the v2 shape) ──

@pytest.fixture(scope="module")
def v2_bundle(uncalibrated_bundle):
    b, _ = load_bundle(uncalibrated_bundle)
    return b


def test_v2_bundle_loads_without_calibrators(v2_bundle):
    assert v2_bundle.calibrators is None and v2_bundle.calibration_version is None
    assert v2_bundle.provenance["calibration"] == {"present": False, "calibration_version": None}


def test_require_calibrators_rejects_v2_bundle(uncalibrated_bundle):
    with pytest.raises(UnsupportedBundle, match="require_calibrators"):
        load_bundle(uncalibrated_bundle, require_calibrators=True)


# ── scoring and record (D1_1-04, D1_1-05) ────────────────────────────────────

def _with(bundle, cal):
    return dataclasses.replace(bundle, calibrators=cal,
                               calibration_version=None if cal is None else calibration.version(cal))


def test_scores_per_voter_and_combined(v2_bundle):
    b = _with(v2_bundle, GOOD)
    x = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0], dtype=np.float32)
    sc = scoring.score_all(x, x, b)
    assert sc.calibrated["go"] == pytest.approx(calibration.apply(GOOD["go"], sc.go_g), abs=1e-12)
    assert sc.calibrated["ow"] == pytest.approx(calibration.apply(GOOD["ow"], sc.ow_s), abs=1e-12)
    assert sc.calibrated["dt"] == pytest.approx(np.interp(sc.dt_p, ISO["x_thresholds"], ISO["y_thresholds"]), abs=1e-12)
    mean = np.mean([sc.calibrated[v] for v in ("go", "ow", "dt")])
    assert sc.calibrated_combined == pytest.approx(calibration.apply(GOOD["combined"], mean), abs=1e-12)
    assert sc.calibrated_vote_agree == ((sc.calibrated_combined > 0.5) == bool(sc.majority_vote))
    voters = sc.as_record(override_fired=False)
    assert {voters[v]["calibrated"] for v in ("go", "ow", "dt")} == {sc.calibrated[v] for v in ("go", "ow", "dt")}
    plain = scoring.score_all(x, x, v2_bundle)
    assert plain.calibrated is None and plain.calibrated_vote_agree is None
    assert plain.as_record(False)["go"]["calibrated"] is None


def test_calibrated_risk_band_is_a_separate_placeholder():
    assert placeholders.calibrated_risk_band(None) is None
    assert placeholders.calibrated_risk_band(0.19) == "low"
    assert placeholders.calibrated_risk_band(0.20) == "medium"
    assert placeholders.calibrated_risk_band(0.50) == "high"
    assert placeholders.risk_band(0.45) == "medium"              # combined_score bands unchanged


def test_record_has_45_keys():
    # 43 (D1_1-04) - gate_scope (D2_1i-24) + fired_rule, rule_evidence, user_message (D2_1i-23)
    assert len(RECORD_KEYS) == 45 and len(set(RECORD_KEYS)) == 45
    assert "gate_scope" not in RECORD_KEYS
    assert set(NEW_KEYS) <= set(RECORD_KEYS)


@pytest.fixture(scope="module")
def calibrated_classifier(classifier):
    """The session's null-extraction classifier with synthetic calibrators swapped into its bundle."""
    return Classifier(classifier.config, classifier.refdata, _with(classifier.bundle, GOOD),
                      classifier.extractor, classifier.load_timings_ns)


@pytest.fixture(scope="module")
def plain_classifier(classifier):
    """The session's classifier with its bundle's calibrators removed (the design 1 record)."""
    return Classifier(classifier.config, classifier.refdata, _with(classifier.bundle, None),
                      classifier.extractor, classifier.load_timings_ns)


def test_calibration_changes_no_design1_field(plain_classifier, calibrated_classifier, corpus_rows):
    classifier = plain_classifier
    """Every key design 1 had keeps its value; only the calibrated keys differ (D1_1-04)."""
    url_row = next(r for r in corpus_rows if "http" in r["message"])
    inputs = [(corpus_rows[0]["sender"], corpus_rows[0]["message"]), (url_row["sender"], url_row["message"]),
              ("+15555550100", "win a prize now"), ("123", "")]
    volatile = {"checked_at", "timing_ns", "trace", "model_version", "calibrated_combined_score",
                "calibrated_scores", "voters", *NEW_KEYS}
    for i, (sender, message) in enumerate(inputs):
        plain = classifier.classify(sender, message, "US", event_id=i)
        classifier.refdata.blacklist.reset()
        cal = calibrated_classifier.classify(sender, message, "US", event_id=i)
        classifier.refdata.blacklist.reset()
        assert tuple(cal) == RECORD_KEYS
        for k in set(RECORD_KEYS) - volatile:
            assert cal[k] == plain[k], k
        if plain["voters"] is not None:
            for v in ("go", "ow", "dt"):
                stripped = {k: val for k, val in cal["voters"][v].items() if k != "calibrated"}
                assert stripped == {k: val for k, val in plain["voters"][v].items() if k != "calibrated"}
        assert plain["calibration_version"] is None
        assert cal["calibration_version"] == calibration.version(GOOD)


def test_calibrated_score_mirrors_score_and_shadow(calibrated_classifier, corpus_rows):
    seen = set()
    for i, r in enumerate(corpus_rows[:400]):
        rec = calibrated_classifier.classify(r["sender"], r["message"], r["receiverISOCountryCode"], event_id=i)
        if rec["decision_path"] == "not_checked":
            continue
        c = rec["calibrated_combined_score"]
        assert c is not None and 0.0 <= c <= 1.0
        assert rec["calibration_label"] == "calibrated probability of fraud (platt, fitted on idx_val)"
        assert rec["calibrated_risk_band"] == placeholders.calibrated_risk_band(c)
        if rec["override_fired"]:
            assert rec["calibrated_score"] is None and rec["calibrated_shadow_score"] == c
            assert rec["score"] is None and rec["shadow_score"] is not None
        else:
            assert rec["calibrated_score"] == c and rec["calibrated_shadow_score"] is None
            assert rec["score"] is not None and rec["shadow_score"] is None
        seen.add(rec["override_fired"])
    calibrated_classifier.refdata.blacklist.reset()
    assert seen == {True, False}, "both the vote path and the override path were exercised"


def test_not_checked_record_carries_calibration_version(calibrated_classifier):
    rec = calibrated_classifier.classify("123", "", event_id="n")
    assert tuple(rec) == RECORD_KEYS
    assert rec["calibration_version"] == calibration.version(GOOD)
    assert rec["calibrated_combined_score"] is None and rec["calibrated_score"] is None


def test_manifest_reports_calibration(calibrated_classifier, plain_classifier, classifier):
    m = calibrated_classifier.manifest()["calibration"]
    assert m["present"] and m["calibration_version"] == calibration.version(GOOD)
    assert m["fit_partition"] == "idx_val" and m["voters_used"] == ["go", "ow", "dt"]
    assert plain_classifier.manifest()["calibration"]["present"] is False
    real = classifier.manifest()["calibration"]                  # the bundle's own calibrators
    assert real["present"] and real["extractor"]["model_name"] == "claude-opus-4-6"
