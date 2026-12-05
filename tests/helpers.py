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


# ── Built-in messages for the live smoke test (D2_1i-18, amended 2026-12-03) ──────────────────────
#
# Five made-up messages, so the live test needs no corpus file and sends no training data
# (D2_1i-14). They exercise both decision paths with live extraction:
#   * live-5 links to example.net: reserved for documentation (RFC 2606) and not on the whitelist,
#     so the combination table's unrecognised-link rule (R2C) alone decides it (D2_1i-23).
#   * live-4 links to example.com, which IS on the whitelist, so it reaches the vote with a URL.
#   * live-1..3 carry no URL; they normally reach the vote (an override from the SenderID check
#     depends on the live extraction, so the test does not assert their path).
# Phone numbers use the 555-01xx range reserved for fiction. Labels are what a person would say;
# the test checks the plumbing, not accuracy, so it never asserts a verdict.
LIVE_MESSAGES = (
    {"dataset_row_id": "live-1", "sender": "+15555550123", "receiverISOCountryCode": "US", "label": "SPAM",
     "message": "URGENT: Your bank account has been suspended. Verify your identity now to avoid permanent "
                "closure. Reply with your card number and PIN."},
    {"dataset_row_id": "live-2", "sender": "55501", "receiverISOCountryCode": "US", "label": "SPAM",
     "message": "Congratulations! You have won a $1,000 gift card. Call 1-555-0199 today to claim it before "
                "it expires!"},
    {"dataset_row_id": "live-3", "sender": "+15555550142", "receiverISOCountryCode": "US", "label": "HAM",
     "message": "Hi Sam, running 10 minutes late. See you at the cafe."},
    {"dataset_row_id": "live-4", "sender": "+15555550177", "receiverISOCountryCode": "US", "label": "HAM",
     "message": "Thanks for your order. Your receipt is at https://example.com/orders/1234"},
    {"dataset_row_id": "live-5", "sender": "+15555550188", "receiverISOCountryCode": "US", "label": "SPAM",
     "message": "Your parcel is held at the depot. Pay the redelivery fee at "
                "http://parcel-redelivery.example.net/track to release it."},
)
LIVE_OVERRIDE_ID = "live-5"           # the URL gate decides it, whatever the extraction says
LIVE_WHITELISTED_URL_ID = "live-4"    # a whitelisted URL: no URL override


def write_live_dataset(path: Path) -> Path:
    """Write LIVE_MESSAGES as a labelled CSV in the pipeline's default columns."""
    import csv
    path = Path(path)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset_row_id", "sender", "message", "receiverISOCountryCode", "label"])
        w.writeheader()
        w.writerows(LIVE_MESSAGES)
    return path
