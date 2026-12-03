"""Matrix builder vs notebook cells 12 + 34, both feature paths."""

from __future__ import annotations

import itertools
import random

import numpy as np
import pandas as pd
import pytest

from design2_1 import matrix
from notebook_src import load

FIELDS = matrix.FEATURE_COLS

EDGE_VALUES = [
    "0", "", None, 0, "NONE", "Null", "nan", "N/A", "n/a", "none", "  0  ",
    "know the answer", "wonderful day", "$500 reward", "£ prize", "URGENT act now, final warning",
    "hurry", "limited time offer expires", "congratulations you were selected", "special",
    "click http://x.co", "+1 555 0100", "spoofed sender", "3am Lagos",
]


@pytest.fixture(scope="module")
def nb():
    ns = load(12, ["_clean"], ["NULL_VALUES", "RULE_NAMES", "FEATURE_COLS"])
    return load(34, ["get_rule_outputs", "FraudRules", "extract_rule_contributions"],
                ["EMPTY"], namespace={**ns, "np": np, "pd": pd})


def _rows(n=400, seed=7):
    rng = random.Random(seed)
    rows = [{f: v for f in FIELDS} for v in EDGE_VALUES]           # each edge value everywhere
    rows += [{f: rng.choice(EDGE_VALUES) for f in FIELDS} for _ in range(n)]
    return rows


def test_constants_match_notebook(nb):
    assert matrix.NULL_VALUES == nb["NULL_VALUES"]
    assert matrix.RULE_NAMES == nb["RULE_NAMES"]
    assert matrix.FEATURE_COLS == nb["FEATURE_COLS"]


def test_rule_field_map_is_by_name():
    assert [matrix.RULE_FIELD_MAP[r] for r in matrix.RULE_NAMES] == matrix.FEATURE_COLS


def test_get_rule_outputs_parity(nb):
    for ext in _rows():
        row = matrix.row_from_extraction(ext)
        assert matrix.get_rule_outputs(row) == nb["get_rule_outputs"](row), ext


def test_ow_contributions_parity(nb):
    exts = _rows()
    df = pd.DataFrame([matrix.row_from_extraction(e) for e in exts])
    expected = nb["extract_rule_contributions"](df)
    got = np.vstack([matrix.rule_contributions(matrix.row_from_extraction(e)) for e in exts])
    np.testing.assert_array_equal(got, expected)


def test_known_divergence_is_preserved():
    """R1/R7-R10: 'NONE' is a value to GO/DT but null to OW — ported, not fixed."""
    row = matrix.row_from_extraction({f: "NONE" for f in FIELDS})
    go_dt = dict(zip(matrix.RULE_NAMES, matrix.get_rule_outputs(row)))
    ow = dict(zip(matrix.RULE_NAMES, matrix.rule_contributions(row).tolist()))
    for r in ("keywordrule", "spammyrule", "contactrule", "behaviourrule", "timestamprule"):
        assert go_dt[r] == 1.0 and ow[r] == 0.0
    for r in ("urgencyrule", "financialrule", "emotionalrule"):
        assert go_dt[r] == ow[r] == 0.0


def test_substring_matching_verbatim():
    row = matrix.row_from_extraction({"urgent_or_threatening_language": "I know",
                                      "emotional_or_manipulative_language": "wonderful"})
    out = dict(zip(matrix.RULE_NAMES, matrix.get_rule_outputs(row)))
    assert out["urgencyrule"] == 0.5          # "now" in "know"
    assert out["emotionalrule"] == 1.0        # "won" in "wonderful"


def test_fraudrules_parity(nb):
    w = {r: float(i + 1) / 55 for i, r in enumerate(matrix.RULE_NAMES)}
    ours, theirs = matrix.FraudRules(w, 0.16), nb["FraudRules"](w, 0.16)
    np.testing.assert_array_equal(ours.weights_array, theirs.weights_array)
    rc = np.array(list(itertools.product([0.0, 1.0], repeat=10))[:256], dtype=np.float32)
    np.testing.assert_array_equal(ours.score(rc), theirs.score(rc))
    np.testing.assert_array_equal(ours.predict(rc), theirs.predict(rc))


def test_width_assertion_fails_closed():
    with pytest.raises(ValueError):
        matrix.assemble({r: 0.0 for r in matrix.RULE_NAMES}, matrix.RULE_NAMES, expected_width=11)
