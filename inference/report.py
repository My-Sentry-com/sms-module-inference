"""
Write the outputs: metrics.json, metrics.md, predictions.csv (D2_1i-16). Stage 10.

metrics.json  the metrics dict exactly as evaluate.evaluate() returned it — sorted keys, plain JSON.
metrics.md    the same figures as readable tables, in the order a reviewer needs them:
              summary · coverage · final verdict · by decision path · by coverage · vote-only and
              per voter · ranking · calibration (with the reliability table) · agreement · reasons ·
              errors · performance · blacklist · provenance.
              Nothing is computed here: every number is read from the metrics dict, so the two
              files can never disagree.
predictions.csv  one row per dataset row (evaluate's predictions list).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Optional

LIST_CAP = 50
METRIC_ROWS = (("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"), ("precision", "Precision"),
               ("recall", "Recall (sensitivity)"), ("specificity", "Specificity"), ("f1", "F1"),
               ("npv", "Negative predictive value"), ("false_positive_rate", "False-positive rate"),
               ("false_negative_rate", "False-negative rate"), ("mcc", "Matthews correlation"))
PREDICTION_COLUMNS = ("event_id", "label_raw", "label", "status", "verdict", "decision_path", "fired_rule", "coverage",
                      "score", "shadow_score", "calibrated_score", "calibrated_shadow_score", "risk_band",
                      "override_fired", "reason_codes", "primary_reason", "outcome", "client_ms",
                      "server_internal_ms", "error")


def write_metrics_json(metrics: dict, path: Path) -> Path:
    Path(path).write_text(json.dumps(metrics, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return Path(path)


def write_predictions_csv(predictions: list, path: Path) -> Path:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PREDICTION_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for row in predictions:
            w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in PREDICTION_COLUMNS})
    return Path(path)


# ── Markdown helpers ─────────────────────────────────────────────────────────

def _f(v, pct: bool = False) -> str:
    """A number for a table: 4 decimals (or a percentage); '—' for null."""
    if v is None:
        return "—"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return f"{v * 100:.2f}%" if pct else f"{v:.4f}"
    return f"{v:,}" if isinstance(v, int) else str(v)


def _table(header: list, rows: list) -> list:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def _counts(d: Optional[dict]) -> str:
    """'key: value, …' — numbers formatted by _f (so null shows as '—'), anything else as text."""
    return "—" if not d else ", ".join(f"{k}: {_f(v)}" for k, v in d.items())


def _metric_block(m: dict) -> list:
    c = m["confusion_matrix"]
    out = _table(["", "Predicted fraud", "Predicted benign", "Total"],
                 [["**Actual fraud**", _f(c["tp"]) + " (TP)", _f(c["fn"]) + " (FN)", _f(c["tp"] + c["fn"])],
                  ["**Actual benign**", _f(c["fp"]) + " (FP)", _f(c["tn"]) + " (TN)", _f(c["fp"] + c["tn"])],
                  ["**Total**", _f(c["tp"] + c["fp"]), _f(c["fn"] + c["tn"]), _f(c["n"])]])
    out += _table(["Metric", "Value"], [[label, _f(m.get(key))] for key, label in METRIC_ROWS])
    if m.get("undefined"):
        out += ["Undefined: " + "; ".join(f"{k} ({v})" for k, v in m["undefined"].items()), ""]
    return out


def _compact(groups: dict) -> list:
    rows = []
    for name, m in groups.items():
        rows.append([f"`{name}`", _f(m["confusion_matrix"]["n"]), _f(m.get("accuracy")), _f(m.get("precision")),
                     _f(m.get("recall")), _f(m.get("specificity")), _f(m.get("f1")), _f(m.get("mcc"))])
    return _table(["Group", "n", "Accuracy", "Precision", "Recall", "Specificity", "F1", "MCC"], rows)


def _lat(name: str, s: dict) -> list:
    return [name, _f(s.get("n")), _f(s.get("mean")), _f(s.get("p50")), _f(s.get("p95")), _f(s.get("p99")), _f(s.get("max"))]


def _ids(ids: list) -> str:
    if not ids:
        return "none"
    shown = ", ".join(f"`{i}`" for i in ids[:LIST_CAP])
    return shown + (f" … and {len(ids) - LIST_CAP:,} more (all in predictions.csv)" if len(ids) > LIST_CAP else "")


# ── metrics.md ───────────────────────────────────────────────────────────────

def render_markdown(metrics: dict) -> str:
    p, cov, cls = metrics["provenance"], metrics["coverage"], metrics["classification"]
    fv = cls["final_verdict"]
    run, bundle, svc = p.get("run", {}), p.get("bundle", {}), p.get("service", {})
    out = [f"# Inference run `{run.get('run_id')}` — metrics", "",
           f"Design 2_1 inference pipeline. Dataset `{p.get('dataset', {}).get('path')}`; "
           f"bundle `{bundle.get('path')}`; extractor `{svc.get('extractor_model')}`; "
           f"policy `{svc.get('extraction_failure_policy')}`. Fraud is the positive class.", ""]

    out += ["## Summary", ""]
    if cls["has_labels"]:
        out += _table(["Figure", "Value"], [
            ["Rows / evaluated", f"{cov['rows']:,} / {cov['evaluated']:,} ({_f(cov['evaluated_share'], pct=True)})"],
            ["Accuracy", _f(fv.get("accuracy"))], ["Precision", _f(fv.get("precision"))],
            ["Recall", _f(fv.get("recall"))], ["F1", _f(fv.get("f1"))],
            ["ROC-AUC (combined score)", _f(metrics["ranking"]["combined_score"].get("roc_auc"))],
            ["ROC-AUC (calibrated)", _f(metrics["ranking"]["calibrated_combined_score"].get("roc_auc"))],
            ["Brier (calibrated)", _f((metrics["calibration"].get("calibrated_combined_score") or {}).get("brier"))],
            ["Client latency mean / p95 (ms)",
             f"{_f(metrics['performance']['client_latency_ms']['mean'])} / {_f(metrics['performance']['client_latency_ms']['p95'])}"],
            ["Throughput (answers/s)", _f(metrics["performance"]["throughput"]["per_s"])]])
    else:
        out += ["The dataset has **no label column**: predictions and performance only.", ""]

    out += ["## Coverage", "", "Who was evaluated, and why every other row was not (D2_1i-14).", ""]
    out += _table(["Figure", "Value"], [
        ["Rows in the dataset run", _f(cov["rows"])], ["Answers by HTTP status", _counts(cov["answered_by_status"])],
        ["Evaluated", _f(cov["evaluated"])], ["Excluded", _f(cov["excluded"])],
        ["Label distribution", _counts(cov.get("label_distribution"))],
        ["Unknown label values", _counts(cov.get("unknown_label_values")) or "none"]])
    out += _table(["Excluded because", "Rows"], [[f"`{k}`", _f(v)] for k, v in cov["excluded_by_reason"].items()])

    out += ["## Final verdict", "", "The classifier's verdict (the 2-of-3 vote, or an override) against the label.", ""]
    out += _metric_block(fv)
    out += ["### By decision path", ""] + _compact(cls["by_decision_path"])
    out += ["### By coverage", "", "`full`: the language model answered. `degraded`: it did not, and an override "
            "decided (vote fields withheld, D2_1i-06).", ""] + _compact(cls["by_coverage"])
    out += ["### Vote-only view and each voter", "", cls["vote_only"]["population"] + ".", ""]
    out += _compact({"vote_only (2-of-3)": cls["vote_only"], **{f"voter {k.upper()}": v for k, v in cls["per_voter"].items()}})

    out += ["## Ranking (threshold-free)", ""]
    out += _table(["Score", "n", "Fraud share", "ROC-AUC", "Average precision (PR-AUC)", "Note"],
                  [[f"`{k}`", _f(v.get("n")), _f(v.get("fraud_share")), _f(v.get("roc_auc")),
                    _f(v.get("average_precision")), v.get("undefined") or v.get("score")]
                   for k, v in metrics["ranking"].items()])

    cal = metrics["calibration"]
    out += ["## Calibration", ""]
    if cal["present"]:
        cc = cal["calibrated_combined_score"]
        out += _table(["Probability", "n", "Brier", "Log loss", "ECE"],
                      [["calibrated combined", _f(cc["n"]), _f(cc["brier"]), _f(cc["log_loss"]), _f(cc["ece"])]] +
                      [[f"calibrated {k.upper()}", _f(v["n"]), _f(v["brier"]), _f(v["log_loss"]), _f(v["ece"])]
                       for k, v in cal["per_voter"].items()] +
                      [["combined_score (reference, not a probability)", _f(cal["uncalibrated_reference"]["n"]),
                        _f(cal["uncalibrated_reference"]["brier"]), "—", "—"]])
        out += ["Reliability of the calibrated combined probability (well calibrated: the last two columns agree):", ""]
        out += _table(["Bin", "Count", "Mean predicted", "Observed fraud fraction"],
                      [[f"{_f(b['lower'])}–{_f(b['upper'])}", _f(b["count"]), _f(b["mean_predicted"]),
                        _f(b["observed_fraud_fraction"])] for b in cc["bins"]])
    else:
        out += [f"Not computed: {cal['reason']}.", ""]

    out += ["## Agreement between score and vote", ""]
    out += _table(["Flag", "Counts", "Agree rate"], [[f"`{k}`", _counts(v["counts"]), _f(v["agree_rate"])]
                                                     for k, v in metrics["agreement"].items()])

    r = metrics["reasons"]
    out += ["## Reasons", ""] + _table(["Breakdown", "Counts"], [
        ["Decision path", _counts(r["decision_path"])],
        ["Combination rule that decided", _counts(r["fired_rule"])], ["Coverage", _counts(r["coverage"])],
        ["Override fired", _counts(r["override_fired"])], ["Risk band (placeholder)", _counts(r["risk_band"])],
        ["Calibrated risk band (placeholder)", _counts(r["calibrated_risk_band"])],
        ["Reason codes", _counts(r["reason_codes"])],
        ["Primary reason of false positives", _counts(r["false_positive_primary_reasons"])],
        ["Primary reason of false negatives", _counts(r["false_negative_primary_reasons"])],
        ["Combination rule behind false positives", _counts(r["false_positive_fired_rules"])],
        ["Combination rule behind false negatives", _counts(r["false_negative_fired_rules"])]])

    e = metrics["errors"]
    out += ["## Errors", ""] + _table(["List", "Event ids"], [
        ["False positives", _ids(e["false_positive_ids"])], ["False negatives", _ids(e["false_negative_ids"])],
        ["No verdict (extraction unavailable, 503)", _ids(e["extraction_unavailable_ids"])],
        ["Transport errors", _ids(e["transport_error_ids"])], ["Other HTTP errors", _ids(e["other_http_error_ids"])],
        ["Not checked", _ids(e["not_checked_ids"])], ["Not sent", _ids(e["not_sent_ids"])],
        ["Extraction error types (records)", _counts(e["extraction_errors"]) or "none"]])

    perf = metrics["performance"]
    out += ["## Performance", "", "Latency in milliseconds.", ""]
    out += _table(["Measure", "n", "Mean", "p50", "p95", "p99", "Max"], [
        _lat("Client (whole HTTP call)", perf["client_latency_ms"]),
        _lat("Server (`server_internal_ms`)", perf["server_internal_ms"]),
        _lat("Transport overhead (client − server)", perf["transport_overhead_ms"])] +
        [_lat(f"stage `{k}`", v) for k, v in perf["per_stage_ms"].items()])
    t, x = perf["throughput"], perf["extraction"]
    out += _table(["Figure", "Value"], [
        ["Answers / wall time / throughput", f"{_f(t['answered'])} / {_f(t['wall_s'])} s / {_f(t['per_s'])} per s"],
        ["Extraction attempts (distribution)", _counts(x["attempts_distribution"])],
        ["Messages retried / backoff sleep", f"{_f(x['messages_retried'])} / {_f(x['backoff_sleep_s_total'])} s"],
        ["Tokens (as reported by the extractor)", _counts(x["tokens"]) or "—"]])
    for s in perf["service_starts"]:
        load, mem = s.get("load") or {}, s["memory_mb"]
        out += [f"### Service start {s['start_n']}", ""]
        out += _table(["Figure", "Value"], [
            ["Startup to ready (inside / outside), s", f"{_f(s['startup_to_ready_s_inside'])} / {_f(s['startup_to_ready_s_outside'])}"],
            ["Load total, ms", _f(load.get("total_ms"))], ["Bundle load stages, ms", _counts(load.get("bundle_ms"))],
            ["Memory at ready, RSS / USS (MB)", f"{_f(mem['rss_at_ready'])} / {_f(mem['uss_at_ready'])}"],
            ["Memory at shutdown, RSS / USS (MB)", f"{_f(mem['rss_at_shutdown'])} / {_f(mem['uss_at_shutdown'])}"],
            ["Batch", _counts({k: v for k, v in (s.get("batch") or {}).items() if not isinstance(v, dict)})]])
        ref = load.get("reference_data_ms") or {}
        if ref:
            out += _table(["Reference set", "Stages (ms)"], [[f"`{k}`", _counts(v)] for k, v in ref.items()])

    bl = metrics["blacklist"]
    out += ["## Blacklist working copy", "", bl["note"], ""]
    out += _table(["Start", "Source", "Mutations", "Domains affected"],
                  [[b["start_n"], b["source"], _f(b["mutations"]), _f(b["domains_affected"])] for b in bl["per_start"]])

    out += ["## Provenance", "", "```json", json.dumps(p, indent=2, sort_keys=True, default=str), "```", ""]
    return "\n".join(out)


def write_metrics_md(metrics: dict, path: Path) -> Path:
    Path(path).write_text(render_markdown(metrics), encoding="utf-8")
    return Path(path)
