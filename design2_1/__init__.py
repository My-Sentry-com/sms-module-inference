"""
design2_1 — the runtime served by design2_1_inference (D2_1i-03).

A copy of Design 1_1's runtime (Design 1's in-process classifier plus calibrated
scores: calibrators validated at load, calibration_version, the 43-key record)
with Design 2's blacklist lock (D2-08), so several service threads can classify
at once. Changes of its own:
    _paths.py       the shared data and module folders are settings (D2_1i-01)
    bundle.py       calibrators fitted with another extractor are refused (D2_1i-05)
    combination.py  one rule table merges the text and URL verdicts; URL Hard
                    Override #1 moves out of the gate into it, gate_scope is
                    retired, and the record grows to 45 keys (D2_1i-23 to -27)

Specification: `design2_1_inference/docs/design2_1_inference_*.md`.

Entry points (the service uses these; the inference pipeline never imports them):
    from design2_1.config import RuntimeConfig
    from design2_1.classifier import Classifier

    clf = Classifier.load(RuntimeConfig(llm_method="CLAUDE",
                                        bundle_path=..., require_calibrators=True,
                                        require_extractor_match=True),
                          blacklist_lock=threading.Lock())
    record = clf.classify(sender, message, receiverISOCountryCode, event_id=0)
"""

from . import _paths  # noqa: F401  (side effect: sys.path for the shared as-built modules)

__version__ = "2.1"
