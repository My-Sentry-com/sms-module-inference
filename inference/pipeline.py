"""
The pipeline's stages as functions — shared, line for line, by batch.py, single.py and the notebook.

Stage numbers follow docs/design2_1_inference_process_flow.md:

    1  prepare_settings        resolve + validate settings; make the extractor key available
    2  choose_bundle           explicit path, or the exactly-one search (bundle_search.py)
    3  load_inputs             read + check the dataset, map the labels (dataset.py, labels.py)
    4  spend_estimate /        worst-case language-model calls; stop unless confirmed
       require_confirmation
    5  new_run_folder /        outputs/<run_id>/, run_config.json (or reopen one to resume)
       open_run_folder
    6  start_service           the service subprocess, random key, wait for ready, save /readyz
    7  classify_payloads       concurrent POSTs -> results.jsonl (client.py)
    8  stop_service            /metrics scrape, SIGTERM, start_summary.json
    9  collect + evaluate      join labels, results, records -> metrics (evaluate.py)
    10 write_outputs           metrics.json, metrics.md, predictions.csv (report.py)

run_batch_pipeline() strings them together. A service is ALWAYS stopped, even when a stage
fails or the run is interrupted: a leftover service would hold a port and memory, and could
keep spending on the extractor.
"""

from __future__ import annotations

import json
import os
import platform
import secrets
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from inference.settings import EXTRACTION_ATTEMPTS_PER_MESSAGE, SERVICE_KEY_ENV, PipelineSettings, dumps
from inference.envfile import load_env_key
from inference.labels import LabelMapping
from inference.bundle_search import BundleChoice, find_bundle, sha256_file
from inference.dataset import Dataset, load_dataset
from inference.service_proc import ServiceProcess, free_port, metric_total, read_dumps, read_log_lines, service_settings_dict
from inference.client import ResultWriter, latest_by_event, pending_payloads, read_results, run_batch
from inference.evaluate import evaluate
from inference.report import write_metrics_json, write_metrics_md, write_predictions_csv


class SpendNotConfirmed(SystemExit):
    """Raised (exit code 2) when a real-extraction run would spend without CONFIRM_SPEND."""


def _utc() -> datetime:
    return datetime.now(timezone.utc)


# ── Stage 1 ──────────────────────────────────────────────────────────────────
def prepare_settings(settings: PipelineSettings, *, need_dataset: bool) -> PipelineSettings:
    """Resolve and validate; copy the extractor key from .env into the environment if needed."""
    s = settings.resolved()
    s.validate(need_dataset=need_dataset)
    if not s.null_extraction and not load_env_key(s.env_file, s.extractor_key_env):
        raise RuntimeError(f"{s.extractor_key_env} is not set in the environment and not found in {s.env_file}. "
                           f"The service needs it for live {s.llm_method} extraction.")
    return s


# ── Stage 2 ──────────────────────────────────────────────────────────────────
def choose_bundle(s: PipelineSettings) -> BundleChoice:
    return find_bundle(s)


# ── Stage 3 ──────────────────────────────────────────────────────────────────
def load_inputs(s: PipelineSettings) -> tuple[Dataset, LabelMapping]:
    mapping = LabelMapping(fraud_labels=tuple(s.fraud_labels), benign_labels=tuple(s.benign_labels))
    return load_dataset(s, mapping), mapping


# ── Stage 4 ──────────────────────────────────────────────────────────────────
def spend_estimate(n_to_send: int, s: PipelineSettings) -> dict:
    """Every message calls the extractor, overridden ones included (shadow scoring, D-16)."""
    calls = 0 if s.null_extraction else n_to_send * EXTRACTION_ATTEMPTS_PER_MESSAGE
    return {"messages_to_send": n_to_send, "worst_case_extractor_calls": calls,
            "extractor": "none (null extraction)" if s.null_extraction else f"{s.llm_method} {s.claude_model}",
            "basis": f"{EXTRACTION_ATTEMPTS_PER_MESSAGE} attempts per message at most; usually 1"}


def require_confirmation(estimate: dict, s: PipelineSettings, log: Callable = print) -> None:
    log(f"Spend: {estimate['messages_to_send']:,} messages -> at most "
        f"{estimate['worst_case_extractor_calls']:,} {estimate['extractor']} calls ({estimate['basis']}).")
    if estimate["worst_case_extractor_calls"] and not s.confirm_spend:
        raise SpendNotConfirmed(2)


# ── Stage 5 ──────────────────────────────────────────────────────────────────
@dataclass
class RunFolder:
    path: Path
    run_id: str

    @property
    def results_path(self) -> Path:
        return self.path / "results.jsonl"

    def start_dir(self, n: int) -> Path:
        return self.path / "service" / f"start_{n}"

    def next_start_n(self) -> int:
        existing = [int(p.name.split("_")[1]) for p in (self.path / "service").glob("start_*")
                    if p.name.split("_")[1].isdigit()]
        return max(existing, default=0) + 1


def new_run_folder(s: PipelineSettings, stem: str) -> RunFolder:
    run_id = _utc().strftime("%Y%m%dT%H%M%SZ") + "_" + "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem)
    path = Path(s.output_root) / run_id
    path.mkdir(parents=True, exist_ok=False)
    return RunFolder(path=path, run_id=run_id)


def write_run_config(run: RunFolder, s: PipelineSettings, dataset: Optional[Dataset], bundle: BundleChoice,
                     mapping: LabelMapping, estimate: dict) -> Path:
    """Everything needed to understand — or resume — the run. Names secret variables, never their values."""
    config = {"run_id": run.run_id, "created_utc": _utc().isoformat(), "settings": s.to_manifest(),
              "bundle": bundle.to_dict(), "dataset": None if dataset is None else dataset.describe(),
              "label_mapping": mapping.describe(), "spend_estimate": estimate,
              "secrets": {"extractor_key_env": s.extractor_key_env, "service_key_env": SERVICE_KEY_ENV,
                          "values": "never written"}}
    path = run.path / "run_config.json"
    path.write_text(dumps(config) + "\n", encoding="utf-8")
    return path


def open_run_folder(path: Path, *, confirm_spend: bool) -> tuple[RunFolder, PipelineSettings, BundleChoice]:
    """
    Reopen a run to resume it (D2_1i-09). The original settings and bundle are reused; the bundle file must
    still have the SHA-256 recorded at the start, so a resumed run can never mix two models.
    """
    path = Path(path).resolve()
    config = json.loads((path / "run_config.json").read_text(encoding="utf-8"))
    s = PipelineSettings.from_manifest(config["settings"])
    s.confirm_spend = confirm_spend
    b = config["bundle"]
    bundle = BundleChoice(**{k: b.get(k) for k in BundleChoice.__dataclass_fields__})
    if not Path(bundle.path).is_file() or sha256_file(Path(bundle.path)) != bundle.sha256:
        raise RuntimeError(f"cannot resume: the bundle {bundle.path} is missing or changed since the run started "
                           f"(SHA-256 recorded {bundle.sha256[:16]}…). A resumed run must use the same model.")
    s.bundle_path = Path(bundle.path)
    return RunFolder(path=path, run_id=config["run_id"]), s, bundle


# ── Stage 6 ──────────────────────────────────────────────────────────────────
def start_service(s: PipelineSettings, bundle: BundleChoice, run_dir: Path, start_n: int,
                  log: Callable = print) -> tuple[ServiceProcess, str, dict]:
    """Start one service process for this run; returns (process, its random key, start info)."""
    work = Path(run_dir)
    key = secrets.token_urlsafe(32)                          # D2_1i-02: random per start, env only
    svc = service_settings_dict(s, bundle.path, port=free_port(), log_dir=work / "logs", dump_dir=work / "dumps")
    proc = ServiceProcess(svc, work, env={**s.service_env(), SERVICE_KEY_ENV: key})
    log(f"Starting the service (start {start_n}): bundle {Path(bundle.path).name}, policy "
        f"{s.extraction_failure_policy}, extractor {'null' if s.null_extraction else s.claude_model} …")
    info = {"start_n": start_n, **proc.start(timeout_s=s.service_start_timeout_s)}
    try:
        info["readyz"] = proc.readyz(key)
        (work / "readyz.json").write_text(dumps(info["readyz"]) + "\n", encoding="utf-8")
    except BaseException:
        proc.stop()
        raise
    log(f"  ready in {info['startup_to_ready_s_outside']} s; model_version "
        f"{str(info['readyz'].get('model_version'))[:16]}…, calibration_version {info['readyz'].get('calibration_version')}")
    return proc, key, info


# ── Stage 7 ──────────────────────────────────────────────────────────────────
def classify_payloads(proc: ServiceProcess, key: str, payloads: list, s: PipelineSettings, run: RunFolder,
                      start_n: int, log: Callable = print) -> dict:
    writer = ResultWriter(run.results_path)
    try:
        log(f"Classifying {len(payloads):,} messages over {s.concurrency} connections …")
        return run_batch(proc.base_url, key, payloads, concurrency=s.concurrency, writer=writer, start_n=start_n,
                         timeout_s=s.request_timeout_s, progress_every=s.progress_every, on_progress=log)
    finally:
        writer.close()


# ── Stage 8 ──────────────────────────────────────────────────────────────────
def _prometheus_totals(text: str) -> dict:
    by_status = {}
    for line in text.splitlines():
        if line.startswith("sms_classify_responses_total{"):
            label = line.split('status="', 1)[1].split('"', 1)[0]
            by_status[label] = float(line.rsplit(" ", 1)[1])
    return {"invocations": metric_total(text, "sms_classify_invocations_total"), "responses_by_status": by_status}


def stop_service(proc: ServiceProcess, info: dict, batch: Optional[dict]) -> dict:
    """Scrape /metrics once, stop, and record what this start did in start_summary.json."""
    prom = None
    try:
        text = proc.metrics_text()
        (proc.work_dir / "prometheus.txt").write_text(text, encoding="utf-8")
        prom = _prometheus_totals(text)
    except Exception as e:                                       # a dead service still gets stopped
        prom = {"error": f"{type(e).__name__}: {e}"}
    finally:
        exit_code = proc.stop()
    summary = {**info, "batch": batch, "prometheus": prom, "exit_code": exit_code}
    (proc.work_dir / "start_summary.json").write_text(dumps(summary) + "\n", encoding="utf-8")
    return summary


# ── Stage 9 ──────────────────────────────────────────────────────────────────
def collect(run: RunFolder) -> tuple[dict, dict, list]:
    """(latest result per event, latest record per event, one dict per service start)."""
    latest = latest_by_event(read_results(run.results_path))
    records, starts = {}, []
    for d in sorted((run.path / "service").glob("start_*"), key=lambda p: int(p.name.split("_")[1])):
        lines = read_log_lines(d / "logs")
        for ln in lines:
            if "record" in ln and ln["record"] is not None:
                records[str(ln["record"].get("event_id"))] = ln["record"]
        summary_path = d / "start_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        dumps_ = read_dumps(d / "dumps")
        starts.append({**summary, "start_n": int(d.name.split("_")[1]),
                       "ready_event": next((ln for ln in lines if ln.get("event") == "ready"), None),
                       "shutdown_event": next((ln for ln in lines if ln.get("event") == "shutdown"), None),
                       "dump": dumps_[0] if dumps_ else None})
    return latest, records, starts


def build_provenance(run: RunFolder, s: PipelineSettings, dataset: Dataset, bundle: BundleChoice,
                     mapping: LabelMapping, starts: list) -> dict:
    first = next((st.get("readyz") for st in starts if st.get("readyz")), {}) or {}
    try:
        import psutil
        ram = psutil.virtual_memory().total
    except Exception:                                            # psutil is optional here
        ram = None
    return {
        "run": {"run_id": run.run_id, "evaluated_utc": _utc().isoformat(), "service_starts": len(starts),
                "resumed": len(starts) > 1, "folder": str(run.path)},
        "dataset": dataset.describe(),
        "bundle": bundle.to_dict(),
        "service": {"model_version": first.get("model_version"), "calibration_version": first.get("calibration_version"),
                    "calibration": first.get("calibration"), "calibration_label": first.get("calibration_label"),
                    "extractor": first.get("extractor"),
                    "extractor_model": None if s.null_extraction else s.claude_model,
                    "extraction_failure_policy": s.extraction_failure_policy,
                    "combination_rules_version": first.get("combination_rules_version"),
                    "concurrency": s.concurrency, "threadpool_size": s.threadpool_size,
                    "require_calibrators": s.require_calibrators, "require_extractor_match": s.require_extractor_match},
        "label_mapping": mapping.describe(),
        "settings": s.to_manifest(),
        "machine": {"platform": platform.platform(), "python": sys.version.split()[0],
                    "cpu_count": os.cpu_count(), "total_ram_bytes": ram},
    }


def evaluate_run(run: RunFolder, s: PipelineSettings, dataset: Dataset, bundle: BundleChoice,
                 mapping: LabelMapping) -> tuple[dict, list]:
    latest, records, starts = collect(run)
    provenance = build_provenance(run, s, dataset, bundle, mapping, starts)
    return evaluate(dataset=dataset, latest=latest, records=records, starts=starts, provenance=provenance)


def headline(metrics: dict) -> str:
    """One line for the console: coverage and the headline classification metrics."""
    fv, cov = metrics["classification"]["final_verdict"], metrics["coverage"]
    def f(v):
        return "—" if v is None else f"{v:.4f}"
    return (f"evaluated {cov['evaluated']:,}/{cov['rows']:,} rows · accuracy {f(fv.get('accuracy'))} · "
            f"precision {f(fv.get('precision'))} · recall {f(fv.get('recall'))} · F1 {f(fv.get('f1'))}")


# ── Stage 10 ─────────────────────────────────────────────────────────────────
def write_outputs(run: RunFolder, metrics: dict, predictions: list) -> dict:
    return {"metrics_json": str(write_metrics_json(metrics, run.path / "metrics.json")),
            "metrics_md": str(write_metrics_md(metrics, run.path / "metrics.md")),
            "predictions_csv": str(write_predictions_csv(predictions, run.path / "predictions.csv"))}


# ── All stages ───────────────────────────────────────────────────────────────
def run_batch_pipeline(settings: PipelineSettings, *, resume_dir: Optional[Path] = None,
                       log: Callable = print) -> tuple[dict, RunFolder, dict]:
    """Stages 1–10. Returns (metrics, run folder, output paths)."""
    if resume_dir is not None:                                   # resume: reuse settings + bundle
        run, s, bundle = open_run_folder(resume_dir, confirm_spend=settings.confirm_spend)
        s = prepare_settings(s, need_dataset=True)
        dataset, mapping = load_inputs(s)
        payloads = pending_payloads(dataset.payloads, latest_by_event(read_results(run.results_path)))
        log(f"Resuming {run.run_id}: {len(payloads):,} of {len(dataset.payloads):,} rows still need an answer.")
    else:
        s = prepare_settings(settings, need_dataset=True)        # 1
        bundle = choose_bundle(s)                                # 2
        log(f"Bundle ({bundle.source}): {bundle.path}")
        dataset, mapping = load_inputs(s)                        # 3
        payloads = dataset.payloads
        run = None
    estimate = spend_estimate(len(payloads), s)                  # 4
    require_confirmation(estimate, s, log)
    if run is None:                                              # 5
        run = new_run_folder(s, Path(s.dataset_path).stem)
        write_run_config(run, s, dataset, bundle, mapping, estimate)
        log(f"Run folder: {run.path}")
    if payloads:
        n = run.next_start_n()
        proc, key, info = start_service(s, bundle, run.start_dir(n), n, log)      # 6
        batch = None
        try:
            batch = classify_payloads(proc, key, payloads, s, run, n, log)       # 7
        finally:
            stop_service(proc, info, batch)                                       # 8 (always)
    metrics, predictions = evaluate_run(run, s, dataset, bundle, mapping)        # 9
    paths = write_outputs(run, metrics, predictions)                             # 10
    log(f"Done: {headline(metrics)}\n  {paths['metrics_md']}")
    return metrics, run, paths
