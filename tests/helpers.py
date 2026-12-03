"""
Shared test helpers: synthetic calibrated bundles, written the way the v3 training notebook writes them.

These helpers take a real bundle (real GO/OW/DT, normally conftest.BUNDLE), REPLACE its calibrators with
SYNTHETIC ones (or remove them, calibrated=False), and write it with a v3-style name and manifest:

    <root>/<stamp>/output_5_direct_inference_bundle_<stamp>.pkl
    <root>/<stamp>/output_5_direct_inference_bundle_manifest_<stamp>.json

so the bundle search and the load-time checks can be exercised with any extractor model, and the
calibrated values can be checked against known maps. The synthetic numbers are invented; only their
SHAPE matches Calibration Architecture C-08. The real calibrators are tested on conftest.BUNDLE itself.
"""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path
from typing import Optional

import joblib

SYNTHETIC_CALIBRATORS = {
    "go": {"method": "platt", "coef": 6.0, "intercept": -3.0},
    "ow": {"method": "platt", "coef": 9.0, "intercept": -1.5},
    "dt": {"method": "isotonic", "x_thresholds": [0.0, 0.5, 1.0], "y_thresholds": [0.05, 0.4, 0.9]},
    "combined": {"method": "platt", "coef": 5.0, "intercept": -2.5},
    "fit_partition": "idx_val", "n": 995, "n_positive": 271, "voters_used": ["go", "ow", "dt"],
    "sklearn_version": "1.5.1", "method": "platt",
    "monotone": {"go": True, "ow": True, "dt": True, "combined": True},
    "created_at": "03DEC2026",
    "extractor": {"llm_method": "CLAUDE", "model_name": "claude-opus-4-6"},
}


def calibrators(extractor_model: Optional[str] = "claude-opus-4-6") -> dict:
    c = copy.deepcopy(SYNTHETIC_CALIBRATORS)
    if extractor_model is None:
        c.pop("extractor")
    else:
        c["extractor"]["model_name"] = extractor_model
    return c


def _load(source_bundle: Path) -> dict:
    from design2_1.bundle import _storage_to_cpu
    calls: list = []
    with _storage_to_cpu(calls):
        return joblib.load(io.BytesIO(Path(source_bundle).read_bytes()))


def write_bundle(root: Path, stamp: Optional[str], source_bundle: Path, *, calibrated: bool = True,
                 extractor_model: Optional[str] = "claude-opus-4-6", write_pickle: bool = True) -> Path:
    """Write a v3-style bundle + manifest under root/<stamp>/ (unstamped names when stamp is None)."""
    folder = Path(root) / (stamp or "unstamped")
    folder.mkdir(parents=True, exist_ok=True)
    suffix = f"_{stamp}" if stamp else ""
    pkl = folder / f"output_5_direct_inference_bundle{suffix}.pkl"
    manifest = folder / f"output_5_direct_inference_bundle_manifest{suffix}.json"
    cal = calibrators(extractor_model) if calibrated else None
    if write_pickle:
        bundle = _load(source_bundle)
        bundle.pop("calibrators", None)        # the source's own calibrators never leak through
        if cal is not None:
            bundle["calibrators"] = cal
        joblib.dump(bundle, pkl)
    else:
        pkl.write_bytes(b"not a real bundle - the search never opens it")
    art = ({"object_key": "calibrators", "maps": {k: cal[k] for k in ("go", "ow", "dt", "combined")},
            "extractor": cal.get("extractor"), "method": "platt"} if cal is not None
           else {"note": "calibration disabled (CALIBRATION_ENABLED = False) — no calibrators key"})
    manifest.write_text(json.dumps({"description": "synthetic test manifest", "calibration_artefacts": art}),
                        encoding="utf-8")
    return pkl
