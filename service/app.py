"""
Design 2_1's HTTP service — Design 2's service (D2-01, D2-02) as used by the
design2_1_inference pipeline. Changes from Design 2 (all marked D2_1i-nn below):
the `fail_closed_vote` policy decides 503s through `contract.refuses()`
(D2_1i-06); a refused request still logs its full record when full_trace_log is
on (D2_1i-08); the ready event and /readyz report model_version,
calibration_version, the calibration description and the extractor (D2_1i-07),
so a client can record exactly what answered it.

Startup order is bind first, then load (D2-02). uvicorn does not listen until
the app's startup hook returns, so the hook only starts a background thread
and returns at once. From then on `/healthz` answers OK, `/readyz` answers 503
and `/classify` answers 503, until the thread has loaded the reference data,
passed the guards and loaded the bundle (torch is imported inside that load,
as in design 1). "Answers" is not "answers promptly": the loading thread holds
the GIL through each large JSON parse, so a probe can wait seconds for its
reply (measured 2.4–5.6 s at worst per start). A failed load exits the process
non-zero: a crash, not a pod that never becomes ready.

`/classify` is an `async def` that only reads, size-checks and parses the
request. Classification runs through `run_in_threadpool` — the same thread
pool and the same call FastAPI uses for a plain `def` handler — so the blocking
extraction call never blocks the event loop (D2-06). Doing the parsing here is
what lets the raw-body limit be enforced before JSON parsing (D2-03).

Order of checks on /classify, each answered before the next runs:
    heartbeat -> not ready / shutting down (503) -> API key (401)
    -> raw body size (413) -> JSON object (422) -> field types (422)
    -> missing event_id (200 NOT_CHECKED) -> message length (200 OVER_CAP)
    -> classify -> policy refuses a failed extraction (503) -> translate (200)
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import threading
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import anyio.to_thread
import psutil
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from design2_1 import _paths
from design2_1 import calibration
from design2_1 import combination as comb
from design2_1 import reasons
from design2_1.classifier import Classifier

from . import contract, logline, metrics
from . import placeholders as ph
from .settings import ServiceSettings

_FIELDS = ("event_id", "sender", "message", "receiverISOCountryCode")


class ServiceState:
    """Everything one worker process holds for its lifetime."""

    def __init__(self, settings: ServiceSettings, api_key: str):
        self.settings = settings
        self.api_key = api_key
        self.ready = threading.Event()
        self.shutting_down = False
        self.classifier: Optional[Classifier] = None
        self.startup_to_ready_s: Optional[float] = None
        self.ready_memory: Optional[dict] = None
        self.log = logline.LogWriter(settings.log_dir)
        self.pid = os.getpid()

    def ready_event(self) -> dict:
        clf = self.classifier
        b = None if clf is None else clf.bundle
        return {
            # D2_1i-07: what is answering — the client records these in metrics.json
            "model_version": None if b is None else b.sha256,
            "bundle_path": None if b is None else b.path,
            "calibration_version": None if b is None else b.calibration_version,
            "calibration": None if b is None else calibration.describe(b.calibrators),
            "calibration_label": None if b is None else calibration.label(b.calibrators),
            "extractor": None if clf is None else clf.extractor.describe(),
            "require_calibrators": self.settings.require_calibrators,
            "require_extractor_match": self.settings.require_extractor_match,
            "event": "ready", "pid": self.pid, "stub_data": self.settings.stub_data,
            "startup_to_ready_s": self.startup_to_ready_s,
            # D2_1i-24: replaces D2-13's gate_scope — which combination rules are answering
            "combination_rules_version": comb.RULE_TABLE_VERSION,
            "extraction_failure_policy": self.settings.extraction_failure_policy,
            "blacklist_lock": self.settings.blacklist_lock,
            "threadpool_size": self.settings.threadpool_size,
            "blocklist_version": None if clf is None else clf.refdata.blacklist.source_name,
            "blacklist_mutations": None if clf is None else len(clf.refdata.blacklist.mutation_log),
            "load_timings_ns": None if clf is None else clf.load_timings_ns,
            "memory": self.ready_memory,
        }


def self_memory() -> dict:
    """
    This process's RSS and USS (memory unique to it, D2-10). macOS refuses to read another
    process's USS without elevated privileges, but a process may read its own, so each worker
    reports it: at ready, and again at shutdown in the benchmark dump.
    """
    proc = psutil.Process()
    try:
        full = proc.memory_full_info()
        return {"rss_bytes": full.rss, "uss_bytes": full.uss}
    except (psutil.AccessDenied, AttributeError):
        return {"rss_bytes": proc.memory_info().rss, "uss_bytes": None}


def _hydrate(state: ServiceState) -> None:
    """Background load (D2-02 step 2). Exits the process if anything fails."""
    try:
        s = state.settings
        if s.stub_data:
            # D2-10 framework baseline: skip every data load, keep every import the real load performs.
            import joblib  # noqa: F401
            import sklearn.tree  # noqa: F401
            import torch  # noqa: F401
            import torch.storage  # noqa: F401
        else:
            lock = threading.Lock() if s.blacklist_lock else None
            state.classifier = Classifier.load(s.runtime_config(), blacklist_lock=lock)
            metrics.set_load_timings(state.classifier.load_timings_ns)
        state.startup_to_ready_s = time.time() - psutil.Process(state.pid).create_time()
        metrics.STARTUP_TO_READY.set(state.startup_to_ready_s)
        state.ready_memory = self_memory()
        state.ready.set()
        state.log.write(state.ready_event())
    except BaseException as e:  # reported, never swallowed: a failed load is a crash
        detail = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        state.log.write({"event": "load_failed", "pid": state.pid, "error": detail})
        print(detail, file=sys.stderr, flush=True)
        os._exit(3)


def _dump_benchmark_state(state: ServiceState) -> None:
    """Benchmark only: this worker's blacklist mutations (D2-09 divergence) and memory at shutdown."""
    s, clf = state.settings, state.classifier
    if s.mutation_dump_dir is None or clf is None:
        return
    bl = clf.refdata.blacklist
    final = {m["domain"]: bl.records[m["domain"]].get("counter") for m in bl.mutation_log}
    path = Path(s.mutation_dump_dir) / f"blacklist_mutations_{state.pid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "note": "Written outside the blacklist version chain (D-09). Never promoted.",
        "pid": state.pid, "source": bl.source_name, "mutation_count": len(bl.mutation_log),
        "memory_at_shutdown": self_memory(),
        "final_counters": final, "mutations": bl.mutation_log,
    }, indent=2, default=str), encoding="utf-8")


def create_app(settings: Optional[ServiceSettings] = None, *,
               classifier: Optional[Classifier] = None) -> FastAPI:
    """
    Build the app. With no arguments (how uvicorn workers call it) settings come from
    DESIGN2_1_SERVICE_SETTINGS. `classifier` is for tests: an already-loaded runtime, used
    instead of the background load.
    """
    settings = settings or ServiceSettings.from_env()
    api_key = os.environ.get(settings.api_key_env)
    if not api_key:
        raise RuntimeError(f"{settings.api_key_env} is not set; the service refuses to start "
                           f"without an API key (D2-15)")
    os.chdir(_paths.DEPLOYMENT_DIR)            # the data's Path(".") convention
    state = ServiceState(settings, api_key)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        anyio.to_thread.current_default_thread_limiter().total_tokens = settings.threadpool_size
        if classifier is not None:
            state.classifier = classifier
            state.startup_to_ready_s = 0.0
            state.ready.set()
        else:
            threading.Thread(target=_hydrate, args=(state,), name="hydrate", daemon=True).start()
        yield
        # uvicorn has stopped accepting connections and drained in-flight requests by now (D2-14).
        state.shutting_down = True
        _dump_benchmark_state(state)
        state.log.write({"event": "shutdown", "pid": state.pid})
        state.log.close()

    app = FastAPI(title="SMS fraud classifier — design 2_1", lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)
    app.state.service = state

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz():
        if not state.ready.is_set() or state.shutting_down:
            return JSONResponse({"ready": False}, status_code=503)
        return {"ready": True, **{k: v for k, v in state.ready_event().items()
                                  if k not in ("event", "load_timings_ns", "memory")}}

    @app.get("/metrics")
    def metrics_endpoint() -> Response:
        body, content_type = metrics.render()
        return Response(body, media_type=content_type)

    @app.post("/classify")
    async def classify(request: Request) -> JSONResponse:
        started = time.perf_counter_ns()
        metrics.HEARTBEAT.inc()                               # D2-12: every invocation
        status, body = await _classify(request, state, started)
        metrics.RESPONSES.labels(status=str(status)).inc()
        return JSONResponse(body, status_code=status)

    return app


def _error(state: ServiceState, status: int, error: str, detail: Any = None) -> tuple[int, dict]:
    body = {"error": error} if detail is None else {"error": error, "detail": detail}
    state.log.write({"status": status, "error": error, "pid": state.pid})
    return status, body


async def _classify(request: Request, state: ServiceState, started: int) -> tuple[int, dict]:
    s = state.settings
    if state.shutting_down:
        return _error(state, 503, "shutting_down")
    if not state.ready.is_set() or state.classifier is None:
        return _error(state, 503, "not_ready" if not s.stub_data else "stub_mode")

    key = request.headers.get("x-api-key") or ""
    if not secrets.compare_digest(key.encode(), state.api_key.encode()):
        return _error(state, 401, "unauthorized")

    # D2-03 limit 1: raw body, before parsing.
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > s.max_body_bytes:
        return _error(state, 413, "body_too_large")
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > s.max_body_bytes:
            return _error(state, 413, "body_too_large")
        chunks.append(chunk)

    try:
        data = json.loads(b"".join(chunks))
    except (ValueError, UnicodeDecodeError):
        return _error(state, 422, "malformed_request", "body is not valid JSON")
    if not isinstance(data, dict):
        return _error(state, 422, "malformed_request", "body is not a JSON object")
    # Every field is optional (missing fields are 200s, D2-02); a wrong JSON type is malformed.
    for name in _FIELDS:
        value = data.get(name)
        allowed = (str, int) if name == "event_id" else (str,)
        if value is not None and (isinstance(value, bool) or not isinstance(value, allowed)):
            return _error(state, 422, "malformed_request", f"{name} has the wrong JSON type")

    clf = state.classifier
    event_id, message = data.get("event_id"), data.get("message")
    service_reason = None
    if event_id is None and ph.MISSING_EVENT_ID_IS_NOT_CHECKED:
        service_reason, sentence = reasons.INPUT_MISSING, ph.SENTENCE_NO_EVENT_ID
    elif isinstance(message, str) and len(message) > s.max_message_chars:
        service_reason, sentence = ph.CODE_OVER_CAP, ph.SENTENCE_OVER_CAP
    if service_reason is not None:
        response = contract.not_checked_response(
            event_id=event_id, reason=service_reason, sentence=sentence,
            model_version=clf.bundle.sha256, blocklist_version=clf.refdata.blacklist.source_name,
            started_ns=started,
            calibration_version=clf.bundle.calibration_version)   # D2_1i-07: the bundle's id only
        _account(state, None, response, 200)
        return 200, response

    record = await run_in_threadpool(clf.classify, data.get("sender"), message,
                                     data.get("receiverISOCountryCode"), event_id)
    if contract.refuses(record, s.extraction_failure_policy):
        # D2-18 fail_closed / D2_1i-06 fail_closed_vote: no body. The record was computed, so its
        # timings are counted and — with full_trace_log — it is logged for troubleshooting (D2_1i-08).
        metrics.observe_record_timings(record["timing_ns"])
        detail = {"event_id": event_id}
        line = {"status": 503, "error": "extraction_unavailable", "pid": state.pid,
                "policy": s.extraction_failure_policy, "event_id": event_id,
                "extraction_failed": True, "override_fired": bool(record.get("override_fired"))}
        if s.full_trace_log:
            line["record"] = record
        state.log.write(line)
        return 503, {"error": "extraction_unavailable", "detail": detail}
    response = contract.translate(record, s.extraction_failure_policy)
    _account(state, record, response, 200)
    return 200, response


def _account(state: ServiceState, record: Optional[dict], response: dict, status: int) -> None:
    """Metrics and the log line for one answered request."""
    metrics.DECISION_PATH.labels(decision_path=str(response["decision_path"])).inc()
    metrics.COVERAGE.labels(coverage=str(response["coverage"])).inc()
    if record is not None:
        for arm, fired in (record.get("override_arms") or {}).items():
            if fired:
                metrics.OVERRIDE_ARM.labels(arm=arm).inc()
        if record.get("fired_rule"):
            metrics.FIRED_RULE.labels(rule=str(record["fired_rule"])).inc()
        metrics.observe_record_timings(record.get("timing_ns") or {})
    line = {"status": status, "pid": state.pid,
            "policy": state.settings.extraction_failure_policy,
            **logline.content_free(record, response)}
    if state.settings.full_trace_log and record is not None:
        line["record"] = record
    state.log.write(line)
