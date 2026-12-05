"""
Design 2_1 runtime classifier (§6) — Design 1_1's classifier (Design 1 plus
calibrated scores) with Design 2's blacklist lock, as served by this folder's
HTTP service (design2_1_inference D2_1i-03).

Two things differ from design1_1/classifier.py, and nothing else:

1. The optional blacklist lock (Design 2 D2-08). Several requests run
   `classify()` at once in the service's thread pool, and the blacklist working
   copy is read in `url_verdict.process_one` and written in `blacklist.apply` —
   two calls, so two threads could lose an increment. Only this method can hold
   a lock across exactly those two stages: a caller wrapping all of `classify()`
   would also hold it through the vendor wait. With a lock, its wait is timed
   as `blacklist_lock_wait`; without one, the method behaves exactly as
   design1_1's, timing keys included.
2. `load()` passes `require_extractor_match` and the configured extractor model
   to the bundle loader (D2_1i-05), so calibrators fitted with another extractor
   are refused at load.

Phase A — `Classifier.load(config)`, once, in a fresh process:
    reference data (per-set read/parse/index/compile) -> load-time guards
    -> bundle (torch import, read, unpickle with map_location redirect,
    GO to numpy, rule-schema detection) -> extractor. Every sub-stage timed;
    the whole is the cold-start figure.

Phase B — `classify(sender, message, receiverISOCountryCode, event_id)`:
    guard -> URL verdict -> blacklist working-copy apply -> SenderID verdict
    -> LLM extraction -> matrix assembly -> GO/OW/DT scoring -> override gate
    -> combination table -> reason codes -> explanation -> record assembly.
    Every stage timed.

Combination rules (D2_1i-23 to D2_1i-27): the verdict is decided by one
explicit table (combination.py) over the text verdict (the vote) and the URL
class, after the override gate (OVR2 to OVR4). The table replaces URL Hard
Override #1 and `gate_scope` (retired, D2_1i-24). `url_verdict.process_one`
is called with its own default scope; its `url_hard_override` flag is not
read, because the table decides what every URL class does. The record says
which rule decided (`fired_rule`), on what evidence (`rule_evidence`), and
what the user may be told (`user_message`, provisional wording).

Instrumentation is an output, not a mode (D-13): stage timings are always on
the record; nothing turns them off, so no production path can diverge from
the measured one. Extraction runs even when an override has already fired,
because shadow scoring depends on it (D-16) — an overridden message is the
expensive path, not the cheap one.

The record has an identical key set for every outcome (D-22), including the
not-checked and missing-sender cases.

Combination rules (D2_1i-23, D2_1i-24) add `fired_rule`, `rule_evidence` and
`user_message` and remove `gate_scope`: 45 keys in all.

Design 1_1 (D1_1-04) adds six keys, 43 in all, and a `calibrated` entry per
voter in `voters`. Every design 1 field keeps its value: the verdict, score,
shadow_score, combined_score, risk_band, reason codes and explanation do not
depend on the calibrators. The calibrated values mirror the existing split:
`calibrated_score` is filled when the vote decided the verdict, and
`calibrated_shadow_score` when an override did — the same rule `score` and
`shadow_score` follow. `calibration_version` names the calibrators that
produced the values, so a record can be reproduced after a re-fit.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Optional

from . import _paths  # noqa: F401
from . import calibration
from . import combination as comb
from . import explanation as expl
from . import gate as gate_mod
from . import placeholders as ph
from . import reasons
from .bundle import LoadedBundle, load_bundle
from .config import RuntimeConfig, is_missing
from .extraction import Extractor
from .matrix import FEATURE_COLS, build_feature_vectors
from .provider import ReferenceData, load_reference_data
from .scoring import SCORE_LABEL, score_all

import senderid_verdict
import url_verdict_v2_1 as url_verdict

PHASE_B_STAGES = (
    "guard", "url_verdict", "blacklist_apply", "senderid_verdict", "extraction",
    "matrix_assembly", "scoring", "override_gate", "combination", "reason_codes", "explanation",
    "record_assembly", "total",
)

# Present in `timing_ns` only when a blacklist lock was supplied (D2-08). Kept out of
# PHASE_B_STAGES so a lock-free record has exactly design 1's timing keys.
LOCK_WAIT_STAGE = "blacklist_lock_wait"

RECORD_KEYS = (
    "event_id", "checked_at", "decision_path", "fired_rule", "verdict", "score", "shadow_score",
    "score_label", "combined_score", "calibrated_combined_score",
    "calibrated_score", "calibrated_shadow_score", "calibration_label",
    "calibrated_vote_agree", "calibrated_risk_band", "score_vote_agree",
    "confidence", "risk_band", "reason_codes", "primary_reason", "explanation",
    "rule_evidence", "user_message",
    "primary_domain", "url_verdict", "url_verdict_reason", "origin_at_hit",
    "sender_verdict", "override_fired", "override_arms", "override_reason",
    "voters", "average_fraud_score", "dt_fraud_probability", "calibrated_scores",
    "rule_outputs", "rule_contributions", "extraction",
    "model_version", "calibration_version", "blocklist_version", "null_extraction",
    "receiverISOCountryCode", "trace", "timing_ns",
)

_SENDER_VERDICT_FIELDS = tuple(f for f in senderid_verdict.VERDICT_FIELDS if f != "senderid_trace")


class Classifier:
    def __init__(self, config: RuntimeConfig, refdata: ReferenceData, bundle: LoadedBundle,
                 extractor: Extractor, load_timings_ns: dict,
                 blacklist_lock: Optional[Any] = None):
        self.config = config
        self.refdata = refdata
        self.bundle = bundle
        self.extractor = extractor
        self.load_timings_ns = load_timings_ns
        self.blacklist_lock = blacklist_lock

    # ── Phase A ──────────────────────────────────────────────────────────────
    @classmethod
    def load(cls, config: RuntimeConfig,
             blacklist_lock: Optional[Any] = None) -> "Classifier":
        t_start = time.perf_counter_ns()
        refdata = load_reference_data(config)
        bundle, bundle_timings = load_bundle(
            config.bundle_path,
            require_calibrators=config.require_calibrators,
            # D2_1i-05: the calibrators must have been fitted with the extractor this runtime calls.
            expected_extractor_model=config.extractor_model if config.require_extractor_match else None)
        t0 = time.perf_counter_ns()
        extractor = Extractor(config)
        extractor_ns = time.perf_counter_ns() - t0
        timings = {
            "reference_data": refdata.load_timings_ns,
            "bundle": bundle_timings,
            "extractor_init": extractor_ns,
            "total": time.perf_counter_ns() - t_start,
        }
        return cls(config, refdata, bundle, extractor, timings, blacklist_lock)

    def manifest(self) -> dict[str, Any]:
        b = self.bundle
        return {
            "config": self.config.to_manifest(),
            "reference_data": self.refdata.provenance,
            "load_time_guards": self.refdata.guards,
            "bundle": {
                "path": b.path, "sha256": b.sha256, "rule_names": list(b.rule_names),
                "go_threshold": b.go_threshold, "ow_threshold": b.ow_threshold,
                "ow_learned_weights": b.ow_weights, "dt_params": b.dt_params,
                "torch_redirect_calls": b.torch_redirect_calls,
                "torch_version": b.torch_version, "sklearn_version": b.sklearn_version,
                **b.provenance,
            },
            "extractor": self.extractor.describe(),
            "score_label": SCORE_LABEL,
            "calibration": {
                **calibration.describe(b.calibrators),
                "calibration_label": calibration.label(b.calibrators),
                "applied_to": "raw voter outputs g, s_ow, p; combined map on the mean of the three (C-03, C-04)",
                "verdict_dependency": "none — the verdict is the vote or the override (D1_1-04)",
            },
            "go_vote_rule": "g > t_go on g = sigmoid(10(s - t_go)) — notebook parity, known defect",
            "placeholders": {
                "risk_band_cuts": [list(c) for c in ph.RISK_BAND_CUTS],
                "calibrated_risk_band_cuts": [list(c) for c in ph.CALIBRATED_RISK_BAND_CUTS],
                "vote_code_cumulative_share": ph.VOTE_CODE_CUMULATIVE_SHARE,
                "vote_code_contribution_source": ph.VOTE_CODE_CONTRIBUTION_SOURCE,
                "provisional_reason_codes": list(ph.PROVISIONAL_REASON_CODES),
                "confidence": "share of voters agreeing with the majority vote",
            },
        }

    # ── Phase B ──────────────────────────────────────────────────────────────
    def classify(self, sender: Any, message: Any, receiverISOCountryCode: Any = None,
                 event_id: Any = None) -> dict:
        T: dict[str, int] = {}
        t_start = time.perf_counter_ns()

        t0 = time.perf_counter_ns()
        not_checked_reason: Optional[str] = None
        if message is None or (isinstance(message, float) and message != message):
            not_checked_reason = reasons.INPUT_MISSING
        elif not str(message).strip():
            not_checked_reason = reasons.NO_TEXT
        sender_missing = is_missing(sender)
        T["guard"] = time.perf_counter_ns() - t0

        if not_checked_reason is not None:
            return self._not_checked(event_id, receiverISOCountryCode, not_checked_reason, T, t_start)

        message = str(message)
        rd, b = self.refdata, self.bundle

        # D2-08: with a lock (anything with acquire/release, e.g. threading.Lock) the read
        # (process_one) and the write (apply) run as one unit. Without one, this is design 1's code path.
        lock = self.blacklist_lock
        if lock is not None:
            t0 = time.perf_counter_ns()
            lock.acquire()
            T[LOCK_WAIT_STAGE] = time.perf_counter_ns() - t0
        try:
            t0 = time.perf_counter_ns()
            # No gate_scope (D2_1i-24): the module's default only sets its url_hard_override
            # flag and the wording of a SUSPICIOUS reason; the table reads neither.
            url = url_verdict.process_one(message, rd.whitelist, rd.blacklist.records,
                                          rd.compiled_matchers, rd.domain_map)
            T["url_verdict"] = time.perf_counter_ns() - t0

            t0 = time.perf_counter_ns()
            rd.blacklist.apply(url.get("blacklist_mutation"))
            T["blacklist_apply"] = time.perf_counter_ns() - t0
        finally:
            if lock is not None:
                lock.release()

        t0 = time.perf_counter_ns()
        if sender_missing:
            sid = senderid_verdict.stub_result("sender missing — SenderID layer stubbed")
        else:
            sid = senderid_verdict.process_one(str(sender), message, rd.senderid_ctx)
        T["senderid_verdict"] = time.perf_counter_ns() - t0

        t0 = time.perf_counter_ns()
        ext = self.extractor.extract(event_id, message)
        T["extraction"] = time.perf_counter_ns() - t0

        t0 = time.perf_counter_ns()
        x, rc = build_feature_vectors(ext, b.rule_names, len(b.ow_weights_array))
        T["matrix_assembly"] = time.perf_counter_ns() - t0

        t0 = time.perf_counter_ns()
        sc = score_all(x, rc, b)
        T["scoring"] = time.perf_counter_ns() - t0

        t0 = time.perf_counter_ns()
        g = gate_mod.evaluate(url, sid)
        T["override_gate"] = time.perf_counter_ns() - t0

        t0 = time.perf_counter_ns()
        extraction_ok = ext.get("_error") is None
        url_cls = comb.url_class(url)
        d = comb.decide(majority_vote=sc.majority_vote, extraction_ok=extraction_ok,
                        url_cls=url_cls, gate_fired=g.fired)
        decided = d.deterministic           # the gate or a flagging URL row, not the vote
        decision_path = gate_mod.DETERMINISTIC_OVERRIDE if decided else gate_mod.ENSEMBLE_VOTE
        override_reason = list(g.override_reason)
        if url_cls in comb.URL_FLAGGING:
            override_reason.append(f"url_rule:{comb.URL_RULES[url_cls]}")
        T["combination"] = time.perf_counter_ns() - t0

        t0 = time.perf_counter_ns()
        contributions = {r: float(rc[i]) * float(b.ow_weights_array[i]) for i, r in enumerate(b.rule_names)}
        codes = reasons.assemble(url, sid, contributions, extraction_ok)
        T["reason_codes"] = time.perf_counter_ns() - t0

        t0 = time.perf_counter_ns()
        text = expl.build(decision_path=decision_path, codes=codes,
                          fraud_votes=sum(sc.votes), combined_score=sc.combined_score,
                          url_trace=url.get("url_trace") or {})
        T["explanation"] = time.perf_counter_ns() - t0

        t0 = time.perf_counter_ns()
        # The URL module records the scope it ran with; gate_scope is retired (D2_1i-24),
        # so the record does not repeat a setting that decides nothing.
        url_trace = {k: v for k, v in (url.get("url_trace") or {}).items() if k != "gate_scope"}
        rec = {
            "event_id": event_id,
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "decision_path": decision_path,
            "fired_rule": d.rule,
            "verdict": d.verdict,
            "score": None if decided else sc.combined_score,
            "shadow_score": sc.combined_score if decided else None,
            "score_label": SCORE_LABEL,
            "combined_score": sc.combined_score,
            "calibrated_combined_score": sc.calibrated_combined,
            "calibrated_score": None if decided else sc.calibrated_combined,
            "calibrated_shadow_score": sc.calibrated_combined if decided else None,
            "calibration_label": calibration.label(b.calibrators),
            "calibrated_vote_agree": sc.calibrated_vote_agree,
            "calibrated_risk_band": ph.calibrated_risk_band(sc.calibrated_combined),
            "score_vote_agree": sc.score_vote_agree,
            "confidence": ph.confidence(sc.votes, sc.majority_vote),
            "risk_band": ph.risk_band(sc.combined_score),
            "reason_codes": codes,
            "primary_reason": reasons.primary(codes),
            "explanation": text,
            "rule_evidence": d.evidence(url, g.arms),
            "user_message": d.user_message,
            "primary_domain": url.get("url_owner_domain"),
            "url_verdict": url.get("url_verdict"),
            "url_verdict_reason": url.get("url_verdict_reason"),
            "origin_at_hit": url_trace.get("origin_at_hit"),
            "sender_verdict": {k: sid.get(k) for k in _SENDER_VERDICT_FIELDS},
            "override_fired": decided,
            "override_arms": g.arms,
            "override_reason": override_reason or None,
            "voters": sc.as_record(decided),
            "average_fraud_score": sc.average_fraud_score,
            "dt_fraud_probability": round(sc.dt_p, 6),
            "calibrated_scores": sc.calibrated,
            "rule_outputs": dict(zip(b.rule_names, x.tolist())),
            "rule_contributions": contributions,
            "extraction": {
                "fields": {c: ext.get(c, "0") for c in FEATURE_COLS},
                "llm_score": ext.get("llm_score"),
                "llm_class": ext.get("llm_class"),
                "error": ext.get("_error"),
                "attempts": ext.get("_attempts"),
                "sleep_s": ext.get("_sleep_s"),
                "vendor_timing_ms": ext.get("_timing"),
                "tokens": ext.get("_tokens"),
            },
            "model_version": b.sha256,
            "calibration_version": b.calibration_version,
            "blocklist_version": rd.blacklist.source_name,
            "null_extraction": self.config.null_extraction,
            "receiverISOCountryCode": receiverISOCountryCode,
            "trace": {
                "url_trace": url_trace,
                "brand_named": url.get("brand_named"),
                "matched_brands": url.get("matched_brands"),
                "entity_domain_mismatch": url.get("entity_domain_mismatch"),
                "blacklist_mutation": url.get("blacklist_mutation"),
                "senderid_trace": sid.get("senderid_trace"),
                "senderid_timing_ns": sid.get("senderid_timing_ns"),
                "sender_missing": sender_missing,
            },
            "timing_ns": T,
        }
        T["record_assembly"] = time.perf_counter_ns() - t0
        T["total"] = time.perf_counter_ns() - t_start
        return rec

    def _not_checked(self, event_id, receiver, reason: str, T: dict, t_start: int) -> dict:
        t0 = time.perf_counter_ns()
        codes = reasons.not_checked(reason)
        rec = dict.fromkeys(RECORD_KEYS)
        rec.update({
            "event_id": event_id,
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "decision_path": gate_mod.NOT_CHECKED,
            "score_label": SCORE_LABEL,
            "reason_codes": codes,
            "primary_reason": reasons.primary(codes),
            "explanation": expl.build(decision_path=gate_mod.NOT_CHECKED, codes=codes,
                                      fraud_votes=None, combined_score=None, url_trace={}),
            "override_fired": False,
            "model_version": self.bundle.sha256,
            "calibration_version": self.bundle.calibration_version,
            "blocklist_version": self.refdata.blacklist.source_name,
            "null_extraction": self.config.null_extraction,
            "receiverISOCountryCode": receiver,
            "timing_ns": T,
        })
        T["record_assembly"] = time.perf_counter_ns() - t0
        T["total"] = time.perf_counter_ns() - t_start
        return rec
