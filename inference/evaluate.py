"""
Evaluation: labels + client results + the service's records -> the metrics dict (D2_1i-14, D2_1i-15).

Stage 9 of the process flow. Pure functions: nothing here talks to the service or writes files
(report.py writes). Every figure in metrics.json is computed in exactly one function below, so
the notebook and the command line cannot compute different numbers (D2_1i-17).

THE THREE INPUTS, joined on event_id:
    labels    dataset.labels[event_id] = {"raw": …, "mapped": 1 | 0 | None}       (labels.py)
    results   the LATEST client result per event_id (client.latest_by_event)    (client.py)
    records   the LATEST full 43-key record per event_id, from the service logs (D2_1i-08)

WHO IS EVALUATED (D2_1i-14). A row counts in the classification metrics when it has a mapped label
AND a "fraud"/"benign" verdict. Every other row is counted under `coverage`, by one reason, checked
in this order (the first that applies wins):
    not_sent                            no result at all (an interrupted run that was not resumed)
    transport_error                     no HTTP answer (connection failure, timeout)
    no_verdict_extraction_unavailable   503 under fail_closed_vote (D2_1i-06)
    other_http_error                    any other non-200
    not_checked                         200, but the service did not classify (empty message, over cap …)
    no_verdict                          200 with verdict null (only under the `degraded` policy)
    dataset_has_no_labels               the dataset has no label column
    unlabelled                          the label is empty or in neither label set (D2_1i-13)

POSITIVE CLASS: fraud (1). TP = verdict fraud and label fraud; FP = verdict fraud, label benign;
TN = verdict benign, label benign; FN = verdict benign, label fraud.

UNDEFINED METRICS are null, never 0, with the reason beside them (`undefined`): e.g. precision when
nothing was flagged, ROC-AUC when only one class is present, calibration without calibrators.
No metric re-thresholds a score: verdicts are the classifier's own (the vote or the override).
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Optional

import numpy as np

from inference.labels import FRAUD, BENIGN, verdict_to_int

ROUND = 6
EXCLUSION_REASONS = ("not_sent", "transport_error", "no_verdict_extraction_unavailable",
                     "other_http_error", "not_checked", "no_verdict", "dataset_has_no_labels", "unlabelled")
N_BINS = 10
LIST_CAP = 50          # ids shown per error list in metrics.md (metrics.json and predictions.csv have all)


# ── Small building blocks ────────────────────────────────────────────────────

def _r(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(float(x), ROUND)


def _div(a: float, b: float) -> Optional[float]:
    return None if b == 0 else a / b


def latency_stats(values) -> dict:
    """n, mean, p50, p95, p99, min, max of a list of numbers (milliseconds), or nulls when empty."""
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if v.size == 0:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "min": None, "max": None}
    return {"n": int(v.size), "mean": _r(v.mean()), "p50": _r(np.percentile(v, 50)),
            "p95": _r(np.percentile(v, 95)), "p99": _r(np.percentile(v, 99)),
            "min": _r(v.min()), "max": _r(v.max())}


# ── Classification metrics from a confusion matrix ───────────────────────────

def confusion(pairs) -> dict:
    """pairs = [(label, prediction), …] with 1 = fraud, 0 = benign."""
    c = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for y, p in pairs:
        if p == FRAUD:
            c["tp" if y == FRAUD else "fp"] += 1
        else:
            c["tn" if y == BENIGN else "fn"] += 1
    c["n"] = sum(c.values())
    return c


def classification_metrics(pairs) -> dict:
    """
    Everything derivable from the confusion matrix:
        accuracy           (TP+TN)/N
        precision          TP/(TP+FP)       of the messages flagged fraud, the share that were fraud
        recall             TP/(TP+FN)       of the fraud, the share caught (sensitivity, TPR)
        specificity        TN/(TN+FP)       of the benign, the share passed (TNR)
        npv                TN/(TN+FN)       of the messages passed, the share that were benign
        f1                 2PR/(P+R)
        false_positive_rate FP/(FP+TN) ; false_negative_rate FN/(FN+TP)
        balanced_accuracy  (recall + specificity)/2   — fair under class imbalance
        mcc                Matthews correlation coefficient, −1…1 — one number for the whole matrix
    """
    c = confusion(pairs)
    tp, fp, tn, fn, n = c["tp"], c["fp"], c["tn"], c["fn"], c["n"]
    out = {"confusion_matrix": c, "support": {"fraud": tp + fn, "benign": tn + fp},
           "predicted": {"fraud": tp + fp, "benign": tn + fn}}
    if n == 0:
        names = ("accuracy", "precision", "recall", "specificity", "npv", "f1", "false_positive_rate",
                 "false_negative_rate", "balanced_accuracy", "mcc")
        return {**out, **dict.fromkeys(names), "undefined": {k: "no evaluated rows" for k in names}}
    undefined = {}

    def ratio(name, a, b, why):
        v = _div(a, b)
        if v is None:
            undefined[name] = why
        return v

    precision = ratio("precision", tp, tp + fp, "nothing was predicted fraud")
    recall = ratio("recall", tp, tp + fn, "no fraud rows")
    specificity = ratio("specificity", tn, tn + fp, "no benign rows")
    npv = ratio("npv", tn, tn + fn, "nothing was predicted benign")
    fpr = ratio("false_positive_rate", fp, fp + tn, "no benign rows")
    fnr = ratio("false_negative_rate", fn, fn + tp, "no fraud rows")
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = None
        undefined["f1"] = "precision or recall undefined, or both zero"
    if recall is not None and specificity is not None:
        balanced = (recall + specificity) / 2
    else:
        balanced = None
        undefined["balanced_accuracy"] = "needs both classes"
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else None
    if mcc is None:
        undefined["mcc"] = "a row or column of the confusion matrix is empty"
    return {**out, "accuracy": _r((tp + tn) / n), "precision": _r(precision), "recall": _r(recall),
            "specificity": _r(specificity), "npv": _r(npv), "f1": _r(f1),
            "false_positive_rate": _r(fpr), "false_negative_rate": _r(fnr),
            "balanced_accuracy": _r(balanced), "mcc": _r(mcc), "undefined": undefined}


# ── Score-based metrics ──────────────────────────────────────────────────────

def ranking_metrics(labels, scores) -> dict:
    """
    How well a continuous score ranks fraud above benign, threshold-free:
        roc_auc            probability a random fraud row scores above a random benign row (0.5 = chance)
        average_precision  area under the precision–recall curve (PR-AUC); its chance level is the fraud share
    """
    pairs = [(y, s) for y, s in zip(labels, scores) if y is not None and s is not None]
    n = len(pairs)
    base = {"n": n, "fraud_share": _r(_div(sum(1 for y, _ in pairs if y == FRAUD), n)) if n else None}
    if n < 2 or len({y for y, _ in pairs}) < 2:
        return {**base, "roc_auc": None, "average_precision": None,
                "undefined": "needs at least one fraud and one benign row with a score"}
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.array([p[0] for p in pairs])
    s = np.array([p[1] for p in pairs], dtype=np.float64)
    return {**base, "roc_auc": _r(roc_auc_score(y, s)), "average_precision": _r(average_precision_score(y, s))}


def calibration_metrics(labels, probs, n_bins: int = N_BINS) -> dict:
    """
    How far a probability is from the observed fraud frequency:
        brier      mean squared error of the probability against 0/1 (lower is better; 0.25 = always 0.5)
        log_loss   punishes confident mistakes hardest; probabilities clipped to [1e-6, 1 − 1e-6]
        ece        expected calibration error: Σ (bin share) × |mean predicted − observed| over the bins
        bins       n_bins equal-width bins over [0, 1]: count, mean predicted, observed fraud fraction
    """
    pairs = [(y, p) for y, p in zip(labels, probs) if y is not None and p is not None]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "brier": None, "log_loss": None, "ece": None, "bins": [],
                "undefined": "no rows with both a label and a probability"}
    y = np.array([q[0] for q in pairs], dtype=np.float64)
    p = np.clip(np.array([q[1] for q in pairs], dtype=np.float64), 0.0, 1.0)
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)        # [lower, upper); 1.0 in the last bin
    bins, ece = [], 0.0
    for b in range(n_bins):
        m = idx == b
        cnt = int(m.sum())
        mean_p = float(p[m].mean()) if cnt else None
        obs = float(y[m].mean()) if cnt else None
        if cnt:
            ece += (cnt / n) * abs(mean_p - obs)
        bins.append({"bin": b, "lower": _r(edges[b]), "upper": _r(edges[b + 1]), "count": cnt,
                     "mean_predicted": _r(mean_p), "observed_fraud_fraction": _r(obs)})
    return {"n": n, "brier": _r(np.mean((p - y) ** 2)),
            "log_loss": _r(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
            "ece": _r(ece), "bins": bins}


# ── Row outcomes (D2_1i-14) ───────────────────────────────────────────────────

def row_outcome(label: Optional[int], result: Optional[dict], has_labels: bool) -> tuple[str, Optional[int]]:
    """('TP'|'FP'|'TN'|'FN', prediction) for an evaluated row, else ('excluded:<reason>', prediction|None)."""
    if result is None:
        return "excluded:not_sent", None
    status = result.get("status")
    body = result.get("response") or {}
    if status is None:
        return "excluded:transport_error", None
    if status == 503 and body.get("error") == "extraction_unavailable":
        return "excluded:no_verdict_extraction_unavailable", None
    if status != 200:
        return "excluded:other_http_error", None
    if body.get("decision_path") == "not_checked":
        return "excluded:not_checked", None
    pred = verdict_to_int(body.get("verdict"))
    if pred is None:
        return "excluded:no_verdict", None
    if not has_labels:
        return "excluded:dataset_has_no_labels", pred
    if label is None:
        return "excluded:unlabelled", pred
    return ("TP" if pred == FRAUD else "FN") if label == FRAUD else ("FP" if pred == FRAUD else "TN"), pred


def _vote_population(records: dict, labels: dict) -> list:
    """Records whose vote is meaningful: classified, extraction succeeded, label mapped."""
    out = []
    for eid, rec in records.items():
        lab = (labels.get(eid) or {}).get("mapped")
        if lab is None or rec.get("decision_path") == "not_checked":
            continue
        if (rec.get("extraction") or {}).get("error") is not None:
            continue
        out.append((eid, lab, rec))
    return out


# ── The whole evaluation ─────────────────────────────────────────────────────

def evaluate(*, dataset, latest: dict, records: dict, starts: list, provenance: dict) -> tuple[dict, list]:
    """
    dataset     inference.dataset.Dataset
    latest      event_id -> latest client result
    records     event_id -> latest full record from the service logs
    starts      one dict per service start (pipeline.collect_starts): ready/shutdown events, dump,
                batch summary, readyz, prometheus totals
    provenance  run, dataset, bundle, settings, label mapping (filled by the pipeline)
    Returns (metrics, predictions).
    """
    labels = dataset.labels
    has_labels = dataset.has_labels
    predictions, pairs, reasons = [], [], Counter()
    by_path, by_cov = {}, {}
    rank_y, rank_s, rank_c = [], [], []
    fp_ids, fn_ids = [], []
    fp_reasons, fn_reasons = Counter(), Counter()
    fp_rules, fn_rules = Counter(), Counter()          # D2_1i-23: which combination rule decided
    status_counts = Counter()

    for payload in dataset.payloads:
        eid = str(payload["event_id"])
        lab = labels[eid]["mapped"]
        res = latest.get(eid)
        rec = records.get(eid) or {}
        body = (res or {}).get("response") or {}
        status_counts[str(res.get("status")) if res and res.get("status") is not None
                      else ("transport_error" if res else "not_sent")] += 1
        outcome, pred = row_outcome(lab, res, has_labels)
        if outcome.startswith("excluded:"):
            reasons[outcome.split(":", 1)[1]] += 1
        else:
            pairs.append((lab, pred))
            by_path.setdefault(body.get("decision_path"), []).append((lab, pred))
            by_cov.setdefault(body.get("coverage"), []).append((lab, pred))
            score = body.get("score") if body.get("score") is not None else body.get("shadow_score")
            cal = (body.get("calibrated_score") if body.get("calibrated_score") is not None
                   else body.get("calibrated_shadow_score"))
            rank_y.append(lab)
            rank_s.append(score)
            rank_c.append(cal)
            primary = rec.get("primary_reason") or ((body.get("reason_codes") or [None])[0])
            if outcome == "FP":
                fp_ids.append(eid)
                fp_reasons[str(primary)] += 1
                fp_rules[str(body.get("fired_rule"))] += 1
            elif outcome == "FN":
                fn_ids.append(eid)
                fn_reasons[str(primary)] += 1
                fn_rules[str(body.get("fired_rule"))] += 1
        predictions.append({
            "event_id": eid, "label_raw": labels[eid]["raw"],
            "label": None if lab is None else ("fraud" if lab == FRAUD else "benign"),
            "status": (res or {}).get("status"), "verdict": body.get("verdict"),
            "decision_path": body.get("decision_path"), "fired_rule": body.get("fired_rule"),
            "coverage": body.get("coverage"),
            "score": body.get("score"), "shadow_score": body.get("shadow_score"),
            "calibrated_score": body.get("calibrated_score"),
            "calibrated_shadow_score": body.get("calibrated_shadow_score"),
            "risk_band": body.get("risk_band"), "override_fired": body.get("override_fired"),
            "reason_codes": "|".join(body.get("reason_codes") or []),
            "primary_reason": rec.get("primary_reason"),
            "outcome": outcome, "client_ms": (res or {}).get("client_ms"),
            "server_internal_ms": body.get("server_internal_ms"),
            "error": (res or {}).get("error") or body.get("error"),
        })

    # Coverage (D2_1i-14)
    mapped = [labels[str(p["event_id"])]["mapped"] for p in dataset.payloads]
    unknown = Counter(str(labels[str(p["event_id"])]["raw"]).strip()
                      for p in dataset.payloads
                      if has_labels and labels[str(p["event_id"])]["mapped"] is None
                      and (labels[str(p["event_id"])]["raw"] or "").strip())
    coverage = {
        "rows": len(dataset.payloads),
        "answered_by_status": dict(sorted(status_counts.items())),
        "evaluated": len(pairs),
        "excluded": sum(reasons.values()),
        "excluded_by_reason": {k: reasons.get(k, 0) for k in EXCLUSION_REASONS},
        "label_distribution": {"fraud": mapped.count(FRAUD), "benign": mapped.count(BENIGN),
                               "unlabelled": mapped.count(None)} if has_labels else None,
        "unknown_label_values": dict(unknown.most_common(20)),
        "evaluated_share": _r(_div(len(pairs), len(dataset.payloads))),
    }

    # Classification (D2_1i-15)
    vote_pop = _vote_population(records, labels)
    voters = {}
    for v in ("go", "ow", "dt"):
        voters[v] = classification_metrics(
            [(lab, verdict_to_int(((rec.get("voters") or {}).get(v) or {}).get("vote"))) for _, lab, rec in vote_pop])
    classification = {
        "has_labels": has_labels,
        "final_verdict": classification_metrics(pairs),
        "by_decision_path": {str(k): classification_metrics(v) for k, v in sorted(by_path.items(), key=lambda x: str(x[0]))},
        "by_coverage": {str(k): classification_metrics(v) for k, v in sorted(by_cov.items(), key=lambda x: str(x[0]))},
        "vote_only": {**classification_metrics(
            [(lab, verdict_to_int((rec.get("voters") or {}).get("majority"))) for _, lab, rec in vote_pop]),
            "population": "records with a successful extraction and a mapped label; the 2-of-3 majority alone, "
                          "overrides ignored — compare with final_verdict to see what the override gate adds"},
        "per_voter": voters,
    }

    # Ranking and calibration
    ranking = {"combined_score": {**ranking_metrics(rank_y, rank_s),
                                  "score": "score, or shadow_score when an override decided (threshold-normalised, "
                                           "uncalibrated)"},
               "calibrated_combined_score": {**ranking_metrics(rank_y, rank_c),
                                             "score": "calibrated_score, or calibrated_shadow_score"}}
    calibrated_present = any(c is not None for c in rank_c)
    if calibrated_present:
        per_voter_cal = {v: calibration_metrics([lab for _, lab, _ in vote_pop],
                                                [((rec.get("calibrated_scores") or {}).get(v)) for _, _, rec in vote_pop])
                         for v in ("go", "ow", "dt")}
        cal_rows = [(y, c, s) for y, c, s in zip(rank_y, rank_c, rank_s) if c is not None]
        calibration = {
            "present": True,
            "calibrated_combined_score": calibration_metrics([r[0] for r in cal_rows], [r[1] for r in cal_rows]),
            "per_voter": per_voter_cal,
            "uncalibrated_reference": {
                **{k: v for k, v in calibration_metrics([r[0] for r in cal_rows], [r[2] for r in cal_rows]).items()
                   if k in ("n", "brier")},
                "note": "Brier score of the threshold-normalised combined score on the same rows. It is not a "
                        "probability; shown only as the 'before' reference."},
        }
    else:
        calibration = {"present": False,
                       "reason": "no calibrated values: the bundle carries no calibrators, or no row reported a vote"}

    # Agreement (records)
    agree = {"score_vote_agree": Counter(), "calibrated_vote_agree": Counter()}
    for _, _, rec in vote_pop:
        for k in agree:
            agree[k][str(rec.get(k))] += 1
    agreement = {k: {"counts": dict(c), "agree_rate": _r(_div(c.get("True", 0), c.get("True", 0) + c.get("False", 0)))}
                 for k, c in agree.items()}

    # Reasons
    answered = [((latest.get(str(p["event_id"])) or {}).get("response") or {}) for p in dataset.payloads
                if (latest.get(str(p["event_id"])) or {}).get("status") == 200]
    reason_info = {
        "reason_codes": dict(Counter(c for b in answered for c in (b.get("reason_codes") or [])).most_common()),
        "override_fired": dict(Counter(str(b.get("override_fired")) for b in answered
                                       if b.get("decision_path") != "not_checked").most_common()),
        "decision_path": dict(Counter(str(b.get("decision_path")) for b in answered).most_common()),
        "fired_rule": dict(Counter(str(b.get("fired_rule")) for b in answered
                                   if b.get("decision_path") != "not_checked").most_common()),
        "coverage": dict(Counter(str(b.get("coverage")) for b in answered).most_common()),
        "risk_band": dict(Counter(str(b.get("risk_band")) for b in answered).most_common()),
        "calibrated_risk_band": dict(Counter(str(r.get("calibrated_risk_band")) for r in records.values()
                                             if r.get("decision_path") != "not_checked").most_common()),
        "false_positive_primary_reasons": dict(fp_reasons.most_common()),
        "false_negative_primary_reasons": dict(fn_reasons.most_common()),
        "false_positive_fired_rules": dict(fp_rules.most_common()),
        "false_negative_fired_rules": dict(fn_rules.most_common()),
    }

    # Errors
    def ids(reason):
        return [p["event_id"] for p in predictions if p["outcome"] == f"excluded:{reason}"]
    errors = {
        "false_positive_ids": fp_ids, "false_negative_ids": fn_ids,
        "extraction_unavailable_ids": ids("no_verdict_extraction_unavailable"),
        "transport_error_ids": ids("transport_error"), "other_http_error_ids": ids("other_http_error"),
        "not_checked_ids": ids("not_checked"), "not_sent_ids": ids("not_sent"),
        "extraction_errors": dict(Counter(str((r.get("extraction") or {}).get("error"))
                                          for r in records.values()
                                          if (r.get("extraction") or {}).get("error") is not None).most_common()),
    }

    metrics = {
        "schema_version": 1,
        "provenance": provenance,
        "coverage": coverage,
        "classification": classification,
        "ranking": ranking,
        "calibration": calibration,
        "agreement": agreement,
        "reasons": reason_info,
        "errors": errors,
        "performance": performance(latest, records, starts),
        "blacklist": blacklist(starts),
        "prometheus": [{"start_n": s.get("start_n"), **(s.get("prometheus") or {})} for s in starts],
    }
    return metrics, predictions


# ── Performance and blacklist (D2_1i-15, D2_1i-19) ─────────────────────────────

def _ns_to_ms(ns) -> Optional[float]:
    return None if ns is None else round(ns / 1e6, 3)


def _load_ms(load_timings_ns: Optional[dict]) -> Optional[dict]:
    """The ready event's load decomposition (D-14), in milliseconds."""
    if not load_timings_ns:
        return None
    ref = {name: {stage: _ns_to_ms(v) for stage, v in (stages or {}).items()}
           for name, stages in (load_timings_ns.get("reference_data") or {}).items()}
    bundle = {stage: _ns_to_ms(v) for stage, v in (load_timings_ns.get("bundle") or {}).items()}
    return {"reference_data_ms": ref, "bundle_ms": bundle,
            "extractor_init_ms": _ns_to_ms(load_timings_ns.get("extractor_init")),
            "total_ms": _ns_to_ms(load_timings_ns.get("total"))}


def _mb(b) -> Optional[float]:
    return None if b is None else round(b / 1e6, 1)


def performance(latest: dict, records: dict, starts: list) -> dict:
    ok = [r for r in latest.values() if r.get("status") == 200]
    client = [r.get("client_ms") for r in ok]
    server = [(r.get("response") or {}).get("server_internal_ms") for r in ok]
    transport = [c - s for c, s in zip(client, server) if c is not None and s is not None]
    stage_values = {}
    for rec in records.values():
        for stage, ns in (rec.get("timing_ns") or {}).items():
            if ns is not None:
                stage_values.setdefault(stage, []).append(ns / 1e6)
    attempts = Counter(str((r.get("extraction") or {}).get("attempts")) for r in records.values()
                       if r.get("decision_path") != "not_checked")
    sleep = [(r.get("extraction") or {}).get("sleep_s") or 0.0 for r in records.values()]
    tokens = Counter()
    for r in records.values():
        for k, v in ((r.get("extraction") or {}).get("tokens") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                tokens[k] += v
    start_rows, total_answered, total_wall = [], 0, 0.0
    for s in starts:
        ready = s.get("ready_event") or {}
        mem_ready = ready.get("memory") or {}
        mem_shut = (s.get("dump") or {}).get("memory_at_shutdown") or {}
        batch = s.get("batch") or {}
        total_answered += batch.get("answered") or 0
        total_wall += batch.get("wall_s") or 0.0
        start_rows.append({
            "start_n": s.get("start_n"),
            "startup_to_ready_s_inside": _r(ready.get("startup_to_ready_s")),
            "startup_to_ready_s_outside": s.get("startup_to_ready_s_outside"),
            "load": _load_ms(ready.get("load_timings_ns")),
            "memory_mb": {"rss_at_ready": _mb(mem_ready.get("rss_bytes")), "uss_at_ready": _mb(mem_ready.get("uss_bytes")),
                          "rss_at_shutdown": _mb(mem_shut.get("rss_bytes")), "uss_at_shutdown": _mb(mem_shut.get("uss_bytes"))},
            "batch": batch,
        })
    return {
        "client_latency_ms": latency_stats(client),
        "server_internal_ms": latency_stats(server),
        "transport_overhead_ms": latency_stats(transport),
        "throughput": {"answered": total_answered, "wall_s": _r(total_wall),
                       "per_s": _r(_div(total_answered, total_wall))},
        "per_stage_ms": {k: latency_stats(v) for k, v in sorted(stage_values.items())},
        "extraction": {"attempts_distribution": dict(sorted(attempts.items())),
                       "messages_retried": sum(n for a, n in attempts.items() if a not in ("None", "0", "1")),
                       "backoff_sleep_s_total": _r(sum(sleep)), "tokens": dict(tokens)},
        "service_starts": start_rows,
    }


def blacklist(starts: list) -> dict:
    """The working copy's build-up during the run (D2_1i-10), per service start."""
    per = []
    for s in starts:
        d = s.get("dump") or {}
        domains = sorted({m.get("domain") for m in (d.get("mutations") or []) if m.get("domain")})
        per.append({"start_n": s.get("start_n"), "source": d.get("source"),
                    "mutations": d.get("mutation_count"), "domains_affected": len(domains),
                    "domains": domains[:LIST_CAP]})
    return {"per_start": per, "total_mutations": sum((p["mutations"] or 0) for p in per),
            "note": "In memory only, never written to the blacklist files (D-09). With CONCURRENCY > 1 the "
                    "order in which messages update a domain is not fixed between runs."}
