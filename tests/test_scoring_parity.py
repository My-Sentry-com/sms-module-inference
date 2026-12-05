"""GO / OW / DT against the notebook's own definitions and the bundle on disk."""

from __future__ import annotations

import io
import itertools
from pathlib import Path

import joblib
import numpy as np
import pytest

from design2_1 import scoring
from design2_1.bundle import _storage_to_cpu, load_bundle
from notebook_src import ENSEMBLE_CELL, load

from conftest import BUNDLE

LEVELS = [0.0, 0.5, 0.8, 1.0]


@pytest.fixture(scope="module")
def bundle():
    b, _ = load_bundle(BUNDLE)
    return b


@pytest.fixture(scope="module")
def go_model():
    import torch
    import torch.nn as nn
    ns = load(38, ["DifferentiableFraudDetector"],
              namespace={"torch": torch, "nn": nn,
                         "INITIAL_WEIGHTS_GO": np.full(10, 0.1, dtype=np.float32),
                         "INITIAL_THRESHOLD_GO": 0.40})
    calls: list = []
    with _storage_to_cpu(calls):
        raw = joblib.load(io.BytesIO(BUNDLE.read_bytes()))
    model = ns["DifferentiableFraudDetector"]()
    model.load_state_dict(raw["GO_state_dict"])
    model.eval()
    return model


def _grid(n=3000, seed=11):
    rng = np.random.default_rng(seed)
    full = np.array(list(itertools.product([0.0, 1.0], repeat=10)), dtype=np.float32)
    rand = rng.choice(LEVELS, size=(n, 10)).astype(np.float32)
    return np.vstack([full, rand])


def test_bundle_facts(bundle):
    # Values of the calibrated bundle hybrid_claude-opus-4-6_02DEC2026 (as loaded from its pickle).
    assert bundle.dt_params["max_depth"] == 4
    assert bundle.dt_params["class_weight"] is None
    assert abs(bundle.go_threshold - 0.4014887511730194) < 1e-7
    assert abs(bundle.ow_threshold - 0.08898124466919764) < 1e-12
    assert bundle.torch_redirect_calls == 2


def test_go_numpy_matches_torch_forward(bundle, go_model):
    import torch
    X = _grid()
    with torch.no_grad():
        ref = go_model(torch.tensor(X)).numpy()
    ours = np.array([scoring.go_score(x, bundle.go_weights_raw, bundle.go_threshold) for x in X])
    np.testing.assert_allclose(ours, ref, atol=1e-6)
    t = float(go_model.threshold.item())
    # Cell 43's vote: the sigmoid output compared to the threshold again (parity).
    assert [scoring.go_vote(g, bundle.go_threshold) for g in ours] == [int(v) for v in (ref > t)]


def test_ow_matches_fraudrules(bundle):
    ns = load(12, ["_clean"], ["NULL_VALUES", "RULE_NAMES"])
    ns = load(34, ["FraudRules"], ["EMPTY"], namespace={**ns, "np": np})
    fr = ns["FraudRules"](bundle.ow_weights, bundle.ow_threshold)
    X = _grid()
    ref_s, ref_p = fr.score(X), fr.predict(X)
    ours = np.array([scoring.ow_score(x, bundle.ow_weights_array) for x in X])
    # FraudRules.score multiplies the whole grid at once; ow_score multiplies one row. In float32
    # the sums can be added in a different order and round one step apart (about 1e-7), depending
    # on the CPU. The score is therefore compared to 1e-6, as the GO check above is; the vote,
    # which is what the ensemble uses, must match on every row.
    np.testing.assert_allclose(ours, ref_s.astype(np.float64), rtol=0, atol=1e-6)
    assert [scoring.ow_vote(s, bundle.ow_threshold) for s in ours] == [int(p) for p in ref_p]


def test_dt_path_and_dissenter_match_cell67(bundle):
    ns = load(ENSEMBLE_CELL, ["_dt_decision_path", "_identify_dissenter"], namespace={"np": np})
    for x in _grid(200):
        assert scoring.dt_decision_path(bundle.dt, x, list(bundle.rule_names)) == \
            ns["_dt_decision_path"](bundle.dt, x, list(bundle.rule_names))
    for go, ow, dt in itertools.product(["SPAM", "HAM"], repeat=3):
        maj = "SPAM" if [go, ow, dt].count("SPAM") >= 2 else "HAM"
        assert scoring.identify_dissenter(go, ow, dt, maj) == ns["_identify_dissenter"](go, ow, dt, maj)


def test_majority_is_strict():
    assert scoring.majority([1, 1, 0]) == 1
    assert scoring.majority([1, 0, 0]) == 0
    assert scoring.majority([1, 0]) == 0          # cell 67: a 1-1 tie resolves to HAM


@pytest.mark.parametrize("t", [0.3003450930118561, 0.1617323089815476, 0.5])
def test_normalise_is_half_exactly_at_the_vote_boundary(t):
    for x in [0.0, t / 2, t, np.nextafter(t, 1), (t + 1) / 2, 1.0]:
        assert (scoring.normalise(x, t) > 0.5) == (x > t), (x, t)
    assert scoring.normalise(t, t) == 0.5


def test_normalised_votes_agree_with_voters(bundle):
    for x in _grid(500):
        sc = scoring.score_all(x, x, bundle)
        assert (scoring.normalise(sc.go_g, bundle.go_threshold) > 0.5) == bool(sc.go_vote)
        assert (scoring.normalise(sc.ow_s, bundle.ow_threshold) > 0.5) == bool(sc.ow_vote)
        assert (scoring.normalise(sc.dt_p, 0.5) > 0.5) == bool(sc.dt_vote)


def test_combined_score_can_disagree_with_the_vote():
    """One strong fraud voter and two weak benign voters: score > 0.5, verdict benign."""
    s = scoring.Scores(go_g=0.999, go_vote=1, ow_s=0.15, ow_vote=0, dt_p=0.45, dt_vote=0, dt_path=[],
                       majority_vote=0, average_fraud_score=0.0,
                       combined_score=float(np.mean([scoring.normalise(0.999, 0.3003),
                                                     scoring.normalise(0.15, 0.1617),
                                                     scoring.normalise(0.45, 0.5)])),
                       calibrated=None)
    assert s.combined_score > 0.5 and s.majority_vote == 0 and not s.score_vote_agree


def test_calibrators_schema_from_calibration_docs(bundle):
    """The `calibrators` key specified in Calibration Architecture C-08 is read as written."""
    import dataclasses
    platt = {"method": "platt", "coef": 4.0, "intercept": -2.0}
    iso = {"method": "isotonic", "x_thresholds": [0.0, 0.5, 1.0], "y_thresholds": [0.05, 0.4, 0.9]}
    cal = dataclasses.replace(bundle, calibrators={"go": platt, "ow": platt, "dt": iso,
                                                   "combined": platt, "fit_partition": "idx_val"})
    x = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0], dtype=np.float32)
    sc = scoring.score_all(x, x, cal)
    expect_go = 1 / (1 + np.exp(-(4.0 * sc.go_g - 2.0)))
    assert abs(sc.calibrated["go"] - expect_go) < 1e-12
    assert abs(sc.calibrated["dt"] - np.interp(sc.dt_p, [0.0, 0.5, 1.0], [0.05, 0.4, 0.9])) < 1e-12
    mean = np.mean([sc.calibrated["go"], sc.calibrated["ow"], sc.calibrated["dt"]])
    assert abs(sc.calibrated["combined"] - 1 / (1 + np.exp(-(4.0 * mean - 2.0)))) < 1e-12
    # The bundle's own (real) calibrators are read the same way.
    from design2_1 import calibration
    real = scoring.score_all(x, x, bundle)
    for v, raw in (("go", real.go_g), ("ow", real.ow_s), ("dt", real.dt_p)):
        assert abs(real.calibrated[v] - calibration.apply(bundle.calibrators[v], float(raw))) < 1e-12
    # Without the key, every calibrated value is None.
    assert scoring.score_all(x, x, dataclasses.replace(bundle, calibrators=None)).calibrated is None
