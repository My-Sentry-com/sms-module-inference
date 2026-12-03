"""
Model-bundle loader (D-02, D-03, D-15).

`output_5_direct_inference_bundle.pkl` holds three keys (cell 85):

    DT             sklearn DecisionTreeClassifier, pickled under sklearn 1.5.1
    OW_params      {"learned_weights": {rule: w}, "learned_threshold": t}
    GO_state_dict  torch OrderedDict {"weights": pre-softmax, "threshold": t}

Facts checked against the bundle on disk (the spec's §3.2 differs — see the
changelog): DT max_depth=3, class_weight=None, 15 nodes; OW threshold 0.1617;
GO threshold 0.3003.

Calibrators (Design 1_1, D1_1-02/03): a bundle from
`mode1_2_production_notebook_hybridA_v3.ipynb` also carries a `calibrators`
key (Calibration Architecture C-08). It stays optional — the v2 bundle has
none and loads exactly as in design 1, with every calibrated field null —
but when it is present it is validated before anything is classified
(calibration.validate, fail closed) and identified by `calibration_version`.
`require_calibrators=True` makes a bundle without the key a load error.

Design 2_1 (D2_1i-05) adds one more check: given `expected_extractor_model`,
the calibrators' recorded extractor (`calibrators["extractor"]["model_name"]`,
written by the v3 notebook) must be present and equal to it. Calibrated
values describe the voters as they behaved with one extractor; with another,
they would be wrong without any visible sign.

The GO tensors are pinned to `mps` storage. They are pickled through
`torch.storage._load_from_bytes`, which calls `torch.load` without a
`map_location`, so on a host without MPS the load fails. The loader routes
that one function to `torch.load(..., map_location="cpu")` for the duration
of the load, on every host, so the redirect is always exercised and recorded.
Torch is imported here and nowhere else; after load GO is plain numpy.
Removing torch from load entirely is D-15's open item.

Rule schema is read from `OW_params["learned_weights"]` keys (D-03). Only
the 10-rule Path B shape can be served: the 11-rule shape needs
`url_verdictrule` / `brand_namedrule` code that the v2 notebook no longer
contains, so it fails closed rather than guessing.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import calibration
from .matrix import RULE_NAMES

ELEVEN_RULE_MARKERS = ("url_verdictrule", "brand_namedrule")
EXPECTED_SKLEARN_VERSION = "1.5.1"


class UnsupportedBundle(RuntimeError):
    """The bundle's shape is not one this runtime can serve correctly."""


@dataclass(frozen=True)
class LoadedBundle:
    path: str
    sha256: str
    rule_names: tuple
    go_weights_raw: np.ndarray        # pre-softmax, float32, RULE_NAMES order
    go_threshold: float
    ow_weights: dict                  # by rule name (D-04: a dict, never zipped)
    ow_weights_array: np.ndarray      # float32, RULE_NAMES order, as FraudRules builds it
    ow_threshold: float
    dt: Any
    dt_params: dict
    calibrators: Optional[dict]
    calibration_version: Optional[str]
    torch_redirect_calls: int
    torch_version: str
    sklearn_version: str
    provenance: dict = field(default_factory=dict)


@contextlib.contextmanager
def _storage_to_cpu(counter: list):
    import torch
    import torch.storage

    original = torch.storage._load_from_bytes

    def _load_to_cpu(b):
        counter.append(1)
        return torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)

    torch.storage._load_from_bytes = _load_to_cpu
    try:
        yield
    finally:
        torch.storage._load_from_bytes = original


def detect_rule_schema(learned_weights: dict) -> tuple:
    names = tuple(learned_weights.keys())
    if any(m in names for m in ELEVEN_RULE_MARKERS):
        raise UnsupportedBundle(
            f"Bundle carries the 11-rule Mode 1.1 shape ({names}). This runtime ports "
            f"the v2 notebook, which has no url_verdictrule / brand_namedrule code to "
            f"port. Failing closed rather than assembling an unverified matrix (D-03 deviation)."
        )
    if names != tuple(RULE_NAMES):
        raise UnsupportedBundle(
            f"Bundle rule vocabulary {names} does not match the Path B RULE_NAMES "
            f"{tuple(RULE_NAMES)}. GO and DT are positional, so a different order or "
            f"set cannot be served by name alone."
        )
    return names


def load_bundle(path: Path, require_calibrators: bool = False,
                expected_extractor_model: Optional[str] = None) -> tuple[LoadedBundle, dict]:
    """
    Returns (bundle, timings_ns). Timings: torch_import, read, unpickle, go_to_numpy,
    schema, calibrators.
    """
    timings: dict[str, int] = {}

    t0 = time.perf_counter_ns()
    import torch  # noqa: F401  — imported only for deserialisation (D-15)
    timings["torch_import"] = time.perf_counter_ns() - t0

    t0 = time.perf_counter_ns()
    raw = Path(path).read_bytes()
    timings["read"] = time.perf_counter_ns() - t0
    sha256 = hashlib.sha256(raw).hexdigest()

    import joblib
    import sklearn
    from sklearn.exceptions import InconsistentVersionWarning

    calls: list = []
    t0 = time.perf_counter_ns()
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        with _storage_to_cpu(calls):
            bundle = joblib.load(io.BytesIO(raw))
    timings["unpickle"] = time.perf_counter_ns() - t0
    del raw

    missing = [k for k in ("DT", "OW_params", "GO_state_dict") if k not in bundle]
    if missing:
        raise UnsupportedBundle(f"Bundle missing key(s) {missing}; found {list(bundle)}")

    t0 = time.perf_counter_ns()
    sd = bundle["GO_state_dict"]
    go_weights_raw = sd["weights"].detach().cpu().numpy().astype(np.float32)
    go_threshold = float(sd["threshold"].item())
    timings["go_to_numpy"] = time.perf_counter_ns() - t0

    t0 = time.perf_counter_ns()
    ow_params = bundle["OW_params"]
    learned_weights = dict(ow_params["learned_weights"])
    rule_names = detect_rule_schema(learned_weights)
    ow_weights_array = np.array([learned_weights[k] for k in rule_names], dtype=np.float32)
    dt = bundle["DT"]
    if getattr(dt, "n_features_in_", None) != len(rule_names):
        raise UnsupportedBundle(f"DT expects {dt.n_features_in_} features, rule vocabulary has {len(rule_names)}")
    if go_weights_raw.shape != (len(rule_names),):
        raise UnsupportedBundle(f"GO weights shape {go_weights_raw.shape} != ({len(rule_names)},)")
    if list(dt.classes_) != [0, 1]:
        raise UnsupportedBundle(f"DT classes {list(dt.classes_)} != [0, 1] (1 = SPAM)")
    timings["schema"] = time.perf_counter_ns() - t0

    t0 = time.perf_counter_ns()
    calibrators = bundle.get("calibrators")
    if calibrators is None and require_calibrators:
        raise UnsupportedBundle(
            f"require_calibrators=True but {path} has no 'calibrators' key. Use a bundle from "
            f"mode1_2_production_notebook_hybridA_v3.ipynb (outputs_hybridA_v3/), or drop the requirement "
            f"to run with every calibrated field null (D1_1-01).")
    calibration_version = None
    if calibrators is not None:
        try:
            calibration.validate(calibrators)
        except calibration.CalibratorError as e:
            raise UnsupportedBundle(f"bundle calibrators rejected (D1_1-02): {e}") from None
        calibration_version = calibration.version(calibrators)
        if expected_extractor_model is not None:
            fitted_with = (calibrators.get("extractor") or {}).get("model_name")
            if fitted_with != expected_extractor_model:
                raise UnsupportedBundle(
                    f"bundle calibrators were fitted with extractor model {fitted_with!r}; this runtime "
                    f"calls {expected_extractor_model!r}. Calibrated values would be wrong (D2_1i-05). "
                    f"Use a bundle trained with this extractor, or switch require_extractor_match off.")
    # No calibrators and not required (the v2 bundle in tests): there is nothing to match.
    timings["calibrators"] = time.perf_counter_ns() - t0

    dt_params = dt.get_params()
    loaded = LoadedBundle(
        path=str(path),
        sha256=sha256,
        rule_names=rule_names,
        go_weights_raw=go_weights_raw,
        go_threshold=go_threshold,
        ow_weights=learned_weights,
        ow_weights_array=ow_weights_array,
        ow_threshold=float(ow_params["learned_threshold"]),
        dt=dt,
        dt_params={k: dt_params[k] for k in ("max_depth", "class_weight", "criterion", "random_state")},
        calibrators=calibrators,
        calibration_version=calibration_version,
        torch_redirect_calls=len(calls),
        torch_version=torch.__version__,
        sklearn_version=sklearn.__version__,
        provenance={
            "dt_node_count": int(dt.tree_.node_count),
            "dt_leaf_count": int(dt.get_n_leaves()),
            "map_location_redirect": "torch.storage._load_from_bytes -> map_location='cpu'",
            "calibrators_present": calibrators is not None,
            "calibration": calibration.describe(calibrators),
        },
    )
    if sklearn.__version__ != EXPECTED_SKLEARN_VERSION:
        raise UnsupportedBundle(f"sklearn {sklearn.__version__} loaded; the bundle's load "
                                f"contract pins {EXPECTED_SKLEARN_VERSION} (§3.2)")
    return loaded, timings
